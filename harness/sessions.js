// Several agent sessions on one engine: the engine holds one conversation state at a time; the
// others wait in GPU slots (instant to switch back to) or, past `gpuSlots`, on disk in the OPFS
// state cache (a read plus an upload). Switching is exact: a session resumes bit for bit where it
// stopped (tests/e2e/sessions_synth.mjs).
//
// Planned for rooms (not wired yet; only the e2e tests use this today): every device runs the
// same manager with the same calls in the same order (the host drives it), so the devices' slots
// and files stay in step; see docs/long-context-and-sessions.md.
import { StateCache } from "./statecache.js";

const validId = (id) => typeof id === "string" || Number.isSafeInteger(id);

export class Sessions {
  // engine: Qwen35Engine (or anything with saveSlot / loadSlot / dropSlot / exportSlot /
  // importState / reset / pos). gpuSlots: sessions kept on the GPU besides the active one.
  constructor(engine, { gpuSlots = 2, cache = null, prefix = "tabby" } = {}) {
    if (!Number.isSafeInteger(gpuSlots) || gpuSlots < 0) throw new RangeError("gpuSlots must be a nonnegative integer");
    this.e = engine; this.gpuSlots = gpuSlots; this.prefix = prefix;
    this.cache = cache || new StateCache({ dirName: prefix + "-sessions" });
    this.active = null;
    this.where = new Map();   // id -> "gpu" | "disk" | "failed"
    this.used = new Map();    // id -> last use (for LRU)
    this.persisted = new Set();   // disk copies to remove on close
    this.clock = 0;
    this.tail = Promise.resolve();
    this.stats = { gpuHits: 0, diskHits: 0, fresh: 0, spills: 0 };
  }
  // Serialize all state transitions, including switches requested during GPU readback.
  _queue(run) {
    this.pending = null;
    const result = this.tail.then(run);
    this.tail = result.catch(() => {});
    return result;
  }
  // Calls in one turn share a pass. A second token for the same session starts
  // the next pass, as does exceeding the engine width or the GPU slot budget.
  decode(id, token) {
    if (!validId(id)) return Promise.reject(new Error("invalid session id"));
    if (!Number.isInteger(token) || token < 0 || token >= this.e.dims?.vocab)
      return Promise.reject(new Error("invalid session token"));
    const width = Math.min(this.e.sessionWidth || 1, this.gpuSlots + 1);
    if (!this.pending || this.pending.tokens.size >= width || this.pending.tokens.has(id)) {
      const tokens = new Map();
      const result = this._queue(() => {
        if (this.pending?.tokens === tokens) this.pending = null;
        return this._decode(tokens);
      });
      this.pending = { tokens, result };
    }
    this.pending.tokens.set(id, token);
    return this.pending.result.then((rows) => rows.get(id));
  }
  async _decode(tokens) {
    const ids = [...tokens.keys()];
    const first = ids[0];
    if (ids.some((id) => this.where.get(id) === "failed")) throw new Error("close failed session before reuse");
    if (ids.length === 1) {
      await this._switchTo(first, true);
      if (this.e.pos >= this.e.maxSeq) throw new Error("session context full");
      // A rejected forward may already have updated the recurrent state.
      try { return new Map([[first, await this.e.forwardToken(tokens.get(first))]]); }
      catch (error) { this._invalidate(ids); throw error; }
    }
    // Protect requested GPU slots from eviction while loading cold sessions.
    for (const id of ids) this.used.set(id, ++this.clock);
    for (const id of ids) if (id !== this.active && this.where.get(id) !== "gpu") await this._switchTo(id, true);
    if (!tokens.has(this.active)) await this._switchTo(first, true);
    const order = [this.active, ...ids.filter((id) => id !== this.active)];
    try {
      const logits = await this.e.forwardSessions(order.map((id) => tokens.get(id)),
        order.slice(1).map((id) => this._slot(id)));
      return new Map(order.map((id, i) => [id, logits[i]]));
    } catch (error) {
      if (error?.sessionsInvalid) this._invalidate(order);
      throw error;
    }
  }
  _invalidate(ids) {
    this.active = null;
    for (const id of ids) this.where.set(id, "failed");
    this.e.reset();
  }
  // Preserve ordinary string keys. Escape the marker itself so neither punctuation
  // nor numeric IDs can collide with a string when a session spills to OPFS.
  _id(id) {
    if (typeof id === "number") return "~n" + id;
    return String(id).replace(/[^A-Za-z0-9_-]/g, (c) => "~" + c.charCodeAt(0).toString(16).padStart(4, "0"));
  }
  _slot(id) { return `${this.prefix}:${this._id(id)}`; }
  _key(id) { return `${this.prefix}-${this._id(id)}`; }
  // Make `id` the engine's current conversation. A new id starts empty (engine.reset()).
  // Returns where it came from: "active" | "gpu" | "disk" | "new".
  switchTo(id) { return this._queue(() => this._switchTo(id)); }
  async _switchTo(id, resume = false) {
    if (!validId(id)) throw new Error("invalid session id");
    this.used.set(id, ++this.clock);
    if (this.active === id) return "active";
    const w = this.where.get(id);
    if (w === "failed") throw new Error("close failed session before reuse");
    const state = w === "disk" ? await this.cache.get(this._key(id)) : null;
    if (resume && w === "disk" && !state) throw new Error("session was evicted, switch explicitly to restart");
    if (this.active != null) {   // park the current session on the GPU
      this.e.saveSlot(this._slot(this.active));
      this.where.set(this.active, "gpu");
    }
    let from;
    if (w === "gpu") { this.e.loadSlot(this._slot(id)); this.e.dropSlot(this._slot(id)); from = "gpu"; this.stats.gpuHits++; }
    else if (state) { this.e.importState(state); from = "disk"; this.stats.diskHits++; }
    else { this.e.reset(); from = "new"; this.stats.fresh++; }
    this.where.delete(id);
    this.active = id;
    // A restored checkpoint may survive a failed delete. Keep tracking it
    // until close, even if the cache rejects instead of returning false.
    try {
      if (state) {
        this.persisted.add(id);
        if (await this._removeCheckpoint(id)) this.persisted.delete(id);
      }
    } finally { await this._spill(); }
    return from;
  }
  // keep at most gpuSlots parked sessions on the GPU; the least recently used go to disk
  async _spill() {
    const onGpu = [...this.where].filter(([, w]) => w === "gpu").map(([id]) => id)
      .sort((a, b) => this.used.get(a) - this.used.get(b));
    while (onGpu.length > this.gpuSlots) {
      const id = onGpu.shift();
      const st = await this.e.exportSlot(this._slot(id));
      await this.cache.put(this._key(id), st, { id });
      this.e.dropSlot(this._slot(id));
      this.where.set(id, "disk");
      this.stats.spills++;
    }
  }
  // Save the active session to disk too (e.g. before the tab may close); it stays active.
  persist() { return this._queue(() => this._persist()); }
  async _persist() {
    if (this.active == null) return;
    await this.cache.put(this._key(this.active), await this.e.exportState(), { id: this.active });
    this.persisted.add(this.active);
  }
  async _removeCheckpoint(id) {
    const key = this._key(id);
    // OPFS returns false for both missing files and unsuccessful deletions.
    return await this.cache.remove(key) !== false || !(await this.cache.has?.(key));
  }
  // Forget a session everywhere. Its file goes wherever the session is: persist() also writes one
  // for the active session.
  close(id) { return this._queue(() => this._close(id)); }
  async _close(id) {
    if ((this.where.get(id) === "disk" || this.persisted.has(id)) && !await this._removeCheckpoint(id))
      throw new Error("session checkpoint could not be removed");
    if (this.where.get(id) === "gpu") this.e.dropSlot(this._slot(id));
    this.persisted.delete(id);
    this.where.delete(id); this.used.delete(id);
    if (this.active === id) { this.active = null; this.e.reset(); }
  }
  list() {
    return [...new Set([...this.where.keys(), ...(this.active != null ? [this.active] : [])])]
      .map((id) => ({ id, where: id === this.active ? "active" : this.where.get(id) }));
  }
}
