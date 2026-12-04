import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { roomSettings, ensureRoom, keyOf, current, ensureOnline, admitted, bridgeFor, transport, PooledError } from "../src/pool.js";
import { download, pullState, pullLine } from "../src/download.js";

test("roomSettings: sanitizes invalid/negative/non-finite numeric values and preserves waitSeconds=0", () => {
  const s1 = roomSettings(
    { mode: "host", minDevices: 2, waitSeconds: 0, pledgeGB: 8, ctx: 16384 },
    { POOLED_MIN_DEVICES: "abc", POOLED_WAIT_S: "not-a-num", POOLED_PLEDGE_GB: "-5", POOLED_CTX: "Infinity" },
  );
  assert.equal(s1.minDevices, 2, "invalid env falls back to valid config minDevices");
  assert.equal(s1.waitSeconds, 0, "explicit waitSeconds=0 is preserved");
  assert.equal(s1.pledgeGB, 8, "negative env pledgeGB falls back to valid config");
  assert.equal(s1.ctx, 16384, "non-finite env ctx falls back to valid config");

  const s2 = roomSettings(
    { minDevices: 0, waitSeconds: -10, pledgeGB: -2, ctx: 12.5 },
    { POOLED_WAIT_S: "Infinity", POOLED_MIN_DEVICES: "-1" },
  );
  assert.equal(s2.minDevices, 1);
  assert.equal(s2.waitSeconds, 120);
  assert.equal(s2.pledgeGB, null);
  assert.equal(s2.ctx, null);

  const s3 = roomSettings({ waitSeconds: 60 }, { POOLED_WAIT_S: "0" });
  assert.equal(s3.waitSeconds, 0);
});

test("roomSettings: empty/whitespace env strings do not clobber false boolean config flags", () => {
  const s = roomSettings(
    { ask: false, pull: false, prewarm: false, allowApiClients: false },
    { POOLED_ASK: "", POOLED_PULL: "   ", POOLED_PREWARM: "", POOLED_ALLOW_API: " " },
  );
  assert.equal(s.ask, false);
  assert.equal(s.pull, false);
  assert.equal(s.prewarm, false);
  assert.equal(s.allowApiClients, false);

  const s2 = roomSettings({ ask: true }, { POOLED_ASK: " false " });
  assert.equal(s2.ask, false);
});

test("admitted, bridgeFor, and transport abort promptly when room is closed", async () => {
  const r1 = {
    s: { mode: "join", waitSeconds: 5 },
    code: "K7QXAB",
    closed: false,
    node: { admission: "lobby", hosting: () => false, log() {}, name: "pc" },
  };
  setTimeout(() => { r1.closed = true; }, 20);
  const t0 = Date.now();
  const e1 = await admitted(r1, { lobbyMs: 2000 }).catch((x) => x);
  assert.ok(e1 instanceof PooledError);
  assert.equal(e1.code, "abort");
  assert.ok(Date.now() - t0 < 500, `admitted took too long after close: ${Date.now() - t0}ms`);

  let created = 0;
  const FakeBridge = class {
    constructor() { created++; this.waiting = true; this.ready = false; }
    connect() { return new Promise(() => {}); }
  };
  const r2 = {
    s: { mode: "join", signal: null, waitSeconds: 5 },
    code: "K7QXAB",
    key: null,
    closed: true,
    node: { admission: "in", hosting: () => false, log() {}, name: "pc" },
    P: { Bridge: FakeBridge, setupNode: async () => ({ Peer: null }) },
    bridge: null,
    bridgeTry: null,
  };
  const e2 = await bridgeFor(r2, { lobbyMs: 2000 }).catch((x) => x);
  assert.ok(e2 instanceof PooledError);
  assert.equal(e2.code, "abort");
  assert.equal(created, 0, "closed room must not open a new bridge");

  const r3 = {
    s: { mode: "join", signal: null, waitSeconds: 5 },
    code: "K7QXAB",
    closed: false,
    node: { admission: "in", hosting: () => false, log() {}, name: "pc" },
    bridge: { ready: false, kicked: null },
  };
  setTimeout(() => { r3.closed = true; }, 20);
  const t1 = Date.now();
  const e3 = await transport(r3, { lobbyMs: 2000 }).catch((x) => x);
  assert.ok(e3 instanceof PooledError);
  assert.equal(e3.code, "abort");
  assert.ok(Date.now() - t1 < 1000, `transport took too long after close: ${Date.now() - t1}ms`);
});

test("ensureOnline(waitPull: true) aborts promptly when signal fires during pullP", async () => {
  const ac = new AbortController();
  const r = {
    s: { model: "qwen3-1.7b", waitSeconds: 5, minDevices: 1, ctx: null },
    code: "4TKG9P",
    node: { ai: { online: false } },
    pull: { key: "qwen3-1.7b", state: "running", done: 0, total: 1000, bps: 100, error: null },
    pullP: new Promise((res) => setTimeout(res, 600)),
  };
  setTimeout(() => ac.abort(), 20);
  const t0 = Date.now();
  const err = await ensureOnline(r, { waitPull: true, signal: ac.signal }).catch((x) => x);
  assert.ok(err instanceof PooledError);
  assert.equal(err.code, "abort");
  assert.ok(Date.now() - t0 < 250, `ensureOnline waited for pullP instead of aborting: ${Date.now() - t0}ms`);
});

test("download: normalizes standard AbortError to 'stopped' and pullLine clamps overflow & non-finite bps", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pooled-dl-test-"));
  try {
    const ac = new AbortController();
    const models = {
      MODELS: { tiny: { gguf: "https://x/tiny.gguf" } },
      FILES: { tiny: { bytes: 100, sha256: "0".repeat(64) } },
    };
    const st = await download(dir, "tiny", {
      models,
      signal: ac.signal,
      fetch: async () => {
        const err = new Error("The operation was aborted");
        err.name = "AbortError";
        throw err;
      },
    });
    assert.equal(st.state, "error");
    assert.equal(st.error, "stopped");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }

  const over = pullLine({ ...pullState("qwen3-1.7b"), state: "running", done: 1200, total: 1000, bps: 100 });
  assert.ok(over.startsWith("100% · "), `expected clamped 100%, got: ${over}`);
  assert.ok(over.endsWith(" · 0s left"), `expected non-negative ETA, got: ${over}`);

  const checkingOver = pullLine({ ...pullState("qwen3-1.7b"), state: "checking", done: 1500, total: 1000 });
  assert.equal(checkingOver, "checking the download (SHA-256 100%)");

  const nanRate = pullLine({ ...pullState("qwen3-1.7b"), state: "running", done: 500, total: 1000, bps: Number.NaN });
  assert.equal(nanRate, "50% · 500 B of 1000 B");

  const negRate = pullLine({ ...pullState("qwen3-1.7b"), state: "running", done: 500, total: 1000, bps: -50 });
  assert.equal(negRate, "50% · 500 B of 1000 B");
});

test("ensureRoom: does not reuse a closed singleton handle", async () => {
  const KEY = Symbol.for("pooled.openclaw.room");
  const prev = globalThis[KEY];
  try {
    const s = roomSettings({}, {});
    const closedRoom = { closed: true, close: async () => {} };
    globalThis[KEY] = { key: keyOf(s), s, r: closedRoom, ready: Promise.resolve(closedRoom) };
    const err = await ensureRoom(s).catch((x) => x);
    assert.ok(err instanceof PooledError);
    assert.equal(err.code, "setup");
    assert.equal(current(), null);
  } finally {
    globalThis[KEY] = prev;
  }
});
