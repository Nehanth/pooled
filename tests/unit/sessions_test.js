import { Sessions } from "../../harness/sessions.js";

function equal(actual, expected) {
  if (JSON.stringify(actual) !== JSON.stringify(expected))
    throw new Error(`${JSON.stringify(actual)} != ${JSON.stringify(expected)}`);
}

// The entire sequence state is a string. A wrong slot, stale reload or reordered
// token is visible directly in the next result.
function fixture(gpuSlots = 2) {
  const slots = new Map(), disk = new Map(), calls = [];
  const cache = {
    put: (key, state) => disk.set(key, state), get: (key) => disk.get(key), remove: (key) => disk.delete(key),
  };
  const engine = {
    sessionWidth: 3, dims: { vocab: 100 },
    reset() { this.state = ""; },
    saveSlot(name) { slots.set(name, this.state); },
    loadSlot(name) { this.state = slots.get(name); },
    dropSlot(name) { slots.delete(name); },
    exportSlot(name) { return slots.get(name); },
    importState(state) { this.state = state; },
    forwardToken(token) { calls.push(1); return this.state += token; },
    forwardSessions(tokens, names) {
      calls.push(tokens.length);
      if (tokens.includes(99)) throw new Error("bad token");
      const rows = [this.state += tokens[0]];
      names.forEach((name, i) => {
        if (!slots.has(name)) throw new Error("missing slot");
        slots.set(name, slots.get(name) + tokens[i + 1]);
        rows.push(slots.get(name));
      });
      return rows;
    },
  };
  return { s: new Sessions(engine, { gpuSlots, cache }), calls, engine, disk };
}

Deno.test("sessions batch distinct IDs, preserve order and serialize repeated IDs", async () => {
  const { s, calls } = fixture();
  equal(await Promise.all([s.decode("a", 1), s.decode("b", 2), s.decode("c", 3),
    s.decode("c", 4), s.decode("a", 5), s.decode("a", 6)]), ["1", "2", "3", "34", "15", "156"]);
  equal(calls, [3, 2, 1]);
});

Deno.test("sessions protect a requested LRU slot while bringing a cold session in", async () => {
  const { s, calls } = fixture(1);
  await Promise.all([s.decode("a", 1), s.decode("b", 2)]);
  equal(await Promise.all([s.decode("a", 3), s.decode("c", 4)]), ["13", "4"]);
  equal(await Promise.all([s.decode("b", 5), s.decode("a", 6)]), ["25", "136"]);
  equal(calls, [2, 2, 2]);
});

Deno.test("sessions reject the batch together and recover across close and serial fallback", async () => {
  const { s, calls, engine } = fixture();
  const failed = await Promise.allSettled([s.decode("a", 99), s.decode("b", 2)]);
  equal(failed.map((r) => r.reason.message), ["bad token", "bad token"]);
  engine.sessionWidth = 1;
  equal(await Promise.all([s.decode("a", 1), s.decode("b", 2)]), ["1", "2"]);
  await Promise.all([s.decode("a", 3), s.close("a")]);
  equal(await s.decode("a", 4), "4");
  equal(calls, [2, 1, 1, 1, 1]);
});

Deno.test("sessions refuse a full singleton context before writing another token", async () => {
  const { s, calls, engine } = fixture();
  await s.switchTo("a");
  engine.pos = engine.maxSeq = 4;
  const [result] = await Promise.allSettled([s.decode("a", 1)]);
  equal(result.reason.message, "session context full");
  equal(calls, []);
  equal(engine.state, "");
});

Deno.test("sessions isolate numeric IDs and punctuation through GPU and disk", async () => {
  const { s } = fixture(1);
  const pairs = [[1, "1"], ["a:b", "a_b"]];
  for (const [a, b] of pairs) equal(await Promise.all([s.decode(a, 1), s.decode(b, 2)]), ["1", "2"]);
  for (const [a, b] of pairs) equal(await Promise.all([s.decode(b, 3), s.decode(a, 4)]), ["23", "14"]);
});

Deno.test("sessions reject invalid inputs and missing disk state without advancing", async () => {
  const { s, calls, disk } = fixture(0);
  const bad = await Promise.allSettled([s.decode(null, 1), ...[-1, 0.5, 100].map((n) => s.decode("a", n))]);
  equal(bad.map((r) => r.status), Array(4).fill("rejected"));
  await s.decode("a", 1);
  await s.decode("b", 2);
  disk.clear();
  const [missing] = await Promise.allSettled([s.decode("a", 3)]);
  equal(missing.status, "rejected");
  equal(calls, [1, 1]);
  equal(await s.decode("b", 4), "24");
});

Deno.test("a failed singleton blocks queued retries until close, even without OPFS", async () => {
  const { s, calls, engine } = fixture();
  s.cache = {};
  const forward = engine.forwardToken;
  engine.forwardToken = function (token) {
    forward.call(this, token);
    throw new Error("read failed");
  };
  const results = await Promise.allSettled([s.decode("a", 1), s.decode("a", 2), s.switchTo({})]);
  equal(results.map((r) => r.reason.message), ["read failed", "close failed session before reuse", "invalid session id"]);
  equal(calls, [1]);
  await s.close("a");
  engine.forwardToken = forward;
  equal(await s.decode("a", 3), "3");
});

Deno.test("invalid GPU slot budgets are rejected", () => {
  for (const budget of [-1, 0.5, NaN]) {
    try { fixture(budget); }
    catch (error) { if (error instanceof RangeError) continue; throw error; }
    throw new Error("accepted invalid budget");
  }
});

Deno.test("a failed disk removal during close preserves the parked GPU state", async () => {
  const { s, engine } = fixture();
  engine.exportState = () => engine.state;
  await s.decode("a", 1);
  await s.persist();
  await s.decode("b", 2);
  s.cache.remove = async () => { throw new Error("disk busy"); };
  const [close] = await Promise.allSettled([s.close("a")]);
  equal(close.reason.message, "disk busy");
  equal(await s.decode("a", 3), "13");
});

Deno.test("close distinguishes OPFS deletion failure from an already absent file", async () => {
  const { s, engine, disk } = fixture();
  engine.exportState = () => engine.state;
  await s.decode("a", 1);
  await s.persist();
  await s.decode("b", 2);
  s.cache.remove = async () => false;
  s.cache.has = (key) => disk.has(key);
  const [close] = await Promise.allSettled([s.close("a")]);
  equal(close.status, "rejected");
  equal(await s.decode("a", 3), "13");
  disk.clear();
  await s.close("a");
  equal(await s.decode("a", 4), "4");
});

Deno.test("close retries a restored checkpoint that could not be deleted", async () => {
  const { s, disk } = fixture(0);
  await s.decode("a", 1);
  await s.decode("b", 2);
  const remove = s.cache.remove;
  s.cache.remove = async () => false;
  s.cache.has = (key) => disk.has(key);
  equal(await s.decode("a", 3), "13");
  equal(disk.size, 2);
  s.cache.remove = remove;
  await s.close("a");
  equal(disk.size, 1);
  equal(await s.decode("b", 4), "24");
});

Deno.test("restore enforces the GPU budget even if checkpoint cleanup throws", async () => {
  const { s, disk } = fixture(0);
  await s.decode("a", 1);
  await s.decode("b", 2);
  const remove = s.cache.remove;
  s.cache.remove = async () => { throw new Error("remove failed"); };
  const [restore] = await Promise.allSettled([s.decode("a", 3)]);
  equal(restore.reason.message, "remove failed");
  equal(s.where.get("b"), "disk");
  equal(disk.size, 2);
  s.cache.remove = remove;
  equal(await s.decode("a", 3), "13");
  await s.close("a");
  equal(disk.size, 1);
  equal(await s.decode("b", 4), "24");
});
