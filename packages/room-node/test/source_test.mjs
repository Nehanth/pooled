// No GPU, no network: how a streamed shard's bytes are fetched (source.js planChunks,
// rangePrefetcher, fetchRange, openModel with an injected fetch) and the node's loadstat.
//   node --test packages/room-node/test/*_test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { randomBytes } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { planChunks, rangePrefetcher, fetchRange, openModel, localFileReader } from "../source.js";
import { RoomNode } from "../roomnode.js";

const MiB = 2 ** 20;

test("planChunks: neighbours merge up to the chunk size, a long range is cut, far ranges stay apart", () => {
  const c = planChunks([{ off: 100, len: 10 }, { off: 0, len: 50 }, { off: 60, len: 30 }, { off: 10 * MiB, len: 5 }], { maxChunk: 1000, gap: 20 });
  assert.deepEqual(c.map(({ start, end }) => [start, end]), [[0, 110], [10 * MiB, 10 * MiB + 5]]);
  assert.equal(c[0].order, 0);   // the first read that needs it (ranges in the loader's order)
  const big = planChunks([{ off: 0, len: 2500 }], { maxChunk: 1000 });
  assert.deepEqual(big.map(({ start, end }) => [start, end]), [[0, 1000], [1000, 2000], [2000, 2500]]);
  // a chunk never grows past maxChunk by merging
  const many = planChunks(Array.from({ length: 10 }, (_, i) => ({ off: i * 300, len: 300 })), { maxChunk: 1000, gap: 0 });
  assert.ok(many.every((x) => x.end - x.start <= 1000));
  assert.equal(many.reduce((a, x) => a + x.end - x.start, 0), 3000);
});

// a file in memory behind a fetchRange that records concurrency
function fakeFile(n) {
  const body = randomBytes(n);
  const st = { live: 0, max: 0, calls: [] };
  const get = async (a, b, onBytes) => {
    st.live++; st.max = Math.max(st.max, st.live); st.calls.push([a, b]);
    await new Promise((r) => setTimeout(r, 2 + Math.random() * 5));
    st.live--;
    onBytes(b - a);
    return new Uint8Array(body.subarray(a, b));
  };
  return { body, st, get };
}

test("rangePrefetcher: every read gets its bytes (also across chunks), in few requests, at most N at once, memory bounded", async () => {
  const { body, st, get } = fakeFile(4 * MiB);
  // "tensors" of random sizes, read in a shuffled-but-planned order
  const ranges = [];
  for (let off = 4096; off < body.length - 70000;) { const len = 1000 + Math.floor(Math.random() * 60000); ranges.push({ off, len }); off += len + Math.floor(Math.random() * 64); }
  const pre = rangePrefetcher({ fetchRange: get, concurrency: 3, capBytes: 256 * 1024, maxChunk: 64 * 1024, gap: 128 });
  const total = pre.plan(ranges);
  assert.ok(total >= ranges.reduce((a, r) => a + r.len, 0));
  let maxHeld = 0;
  for (const r of ranges) {
    const b = await pre.read(r.off, r.len);
    maxHeld = Math.max(maxHeld, pre.held);
    assert.deepEqual(Buffer.from(b), body.subarray(r.off, r.off + r.len));
  }
  assert.ok(st.max <= 3, `at most 3 in flight (${st.max})`);
  assert.ok(st.calls.length < ranges.length, `fewer requests (${st.calls.length}) than reads (${ranges.length})`);
  assert.ok(maxHeld <= 256 * 1024 + 2 * 64 * 1024, `held ${maxHeld}`);
  assert.equal(pre.held, 0, "everything read is let go");
  // outside the plan: null (the caller fetches it itself)
  assert.equal(await pre.read(0, 100), null);
  pre.close();
});

test("rangePrefetcher: a read the plan did not expect first still goes (no deadlock under a small cap)", async () => {
  const { body, get } = fakeFile(MiB);
  const ranges = Array.from({ length: 16 }, (_, i) => ({ off: i * 65536, len: 65536 }));
  const pre = rangePrefetcher({ fetchRange: get, concurrency: 2, capBytes: 65536, maxChunk: 65536, gap: 0 });
  pre.plan(ranges);
  for (const r of [...ranges].reverse()) assert.deepEqual(Buffer.from(await pre.read(r.off, r.len)), body.subarray(r.off, r.off + r.len));
  pre.close();
});

test("fetchRange: retries a 503 and a dropped body, gives up at once on a 404, and takes back what a failed try counted", async () => {
  const body = randomBytes(1000);
  let n = 0;
  const flaky = async (url, { headers }) => {
    const [, a, b] = /bytes=(\d+)-(\d+)/.exec(headers.range).map(Number);
    n++;
    if (n === 1) return new Response("busy", { status: 503 });
    if (n === 2) {   // half the body, then the connection drops
      const s = new ReadableStream({ start(c) { c.enqueue(body.subarray(a, a + 100)); c.error(new TypeError("fetch failed")); } });
      return new Response(s, { status: 206 });
    }
    return new Response(body.subarray(a, b + 1), { status: 206 });
  };
  let counted = 0;
  const out = await fetchRange(flaky, "u", 10, 510, (k) => { counted += k; }, { backoffMs: 1 });
  assert.deepEqual(Buffer.from(out), body.subarray(10, 510));
  assert.equal(counted, 500);
  assert.equal(n, 3);
  let m = 0;
  await assert.rejects(fetchRange(async () => { m++; return new Response("", { status: 404 }); }, "u", 0, 10, () => {}, { backoffMs: 1 }), /404/);
  assert.equal(m, 1);
});

test("openModel streaming: plan() fetches the shard ahead in big ranges and counts it in stat", async () => {
  const body = randomBytes(3 * MiB);
  const seen = [];
  const fetchImpl = async (url, { headers }) => {
    const [, a, b] = /bytes=(\d+)-(\d+)/.exec(headers.range).map(Number);
    seen.push([a, b]);
    return new Response(body.subarray(a, Math.min(b + 1, body.length)), { status: 206 });
  };
  const src = openModel("qwen3-1.7b", { modelDir: null, fetch: fetchImpl });
  assert.equal(src.stat.from, "Hugging Face");
  const infos = Array.from({ length: 40 }, (_, i) => ({ byteOffset: 1000 + i * 70000, byteLength: 69000 }));
  src.plan(infos);
  assert.ok(src.stat.total >= 40 * 69000);
  for (const t of infos) assert.deepEqual(Buffer.from(await src.bytesOf(t)), body.subarray(t.byteOffset, t.byteOffset + t.byteLength));
  assert.ok(seen.length <= 2, `one or two ranges (${seen.length})`);
  assert.equal(src.stat.fetched, src.stat.total);
  await src.close();
});

test("RoomNode: watchLoad emits loadstat { from, fetched, total, bps }, beforeLoad is kept", async () => {
  const hook = async () => {};
  const n = new RoomNode({ name: "t", pledgeGB: 4, log: () => {}, beforeLoad: hook });
  assert.equal(n.beforeLoad, hook);
  const src = { stat: { from: "Hugging Face", fetched: 0, total: 1000, planned: true } };
  const got = [];
  n.on("loadstat", (s) => got.push(s));
  const stop = n.watchLoad(src, { everyMs: 5 });
  await new Promise((r) => setTimeout(r, 20));
  src.stat.fetched = 600;
  await new Promise((r) => setTimeout(r, 20));
  stop();
  const last = got.at(-1);
  assert.deepEqual(Object.keys(last).sort(), ["bps", "fetched", "from", "total"]);
  assert.equal(last.fetched, 600); assert.equal(last.total, 1000); assert.equal(last.from, "Hugging Face");
  assert.ok(last.bps > 0);
  assert.deepEqual(n.loadStat, last);
});

test("localFileReader: reads at once go to handles of their own, up to lanes; bytes right; a short read fails", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "lfr-")), file = path.join(dir, "f.bin"), data = randomBytes(3 * MiB);
  fs.writeFileSync(file, data);
  const r = localFileReader(file, { lanes: 3 });
  try {
    const offs = Array.from({ length: 24 }, (_, i) => (i * 98765) % (2 * MiB));
    const got = await Promise.all(offs.map((o) => r.readAt(o, 300000)));
    got.forEach((b, i) => assert.deepEqual(Buffer.from(b), data.subarray(offs[i], offs[i] + 300000)));
    assert.equal(r.handles, 3, "one handle per lane, no more than lanes");
    await assert.rejects(r.readAt(3 * MiB - 10, 20), /short read/);
    assert.deepEqual(Buffer.from(await r.readAt(5, 7)), data.subarray(5, 12));
    await r.close();
    await assert.rejects(r.readAt(0, 1), /closed/);
    const bad = localFileReader(path.join(dir, "missing.bin"));
    await assert.rejects(bad.readAt(0, 1), /ENOENT/);
    assert.equal(bad.handles, 0, "a failed open is not kept");
  } finally { await r.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("localFileReader: reads sharing a handle whose open fails (EMFILE) try once more on a fresh one", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "lfr-")), file = path.join(dir, "f.bin"), data = randomBytes(MiB);
  fs.writeFileSync(file, data);
  const open = fs.promises.open;
  let opens = 0;
  fs.promises.open = (...a) => (++opens === 1 ? Promise.reject(Object.assign(new Error("EMFILE: too many open files"), { code: "EMFILE" })) : open(...a));
  const r = localFileReader(file, { lanes: 1 });
  try {
    const offs = [0, 1000, 5000, 70000];
    const got = await Promise.all(offs.map((o) => r.readAt(o, 4096)));   // one lane: all four wait on the first open
    got.forEach((b, i) => assert.deepEqual(Buffer.from(b), data.subarray(offs[i], offs[i] + 4096)));
    assert.equal(opens, 2, "one failed open, one fresh handle for the retries");
    assert.equal(r.handles, 1);
    // an open that fails twice fails the read
    await r.close();
    const r2 = localFileReader(file, { lanes: 1 });
    fs.promises.open = () => Promise.reject(Object.assign(new Error("EMFILE: too many open files"), { code: "EMFILE" }));
    await assert.rejects(r2.readAt(0, 1), /EMFILE/);
    assert.equal(r2.handles, 0);
  } finally { fs.promises.open = open; await r.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("openModel: a local GGUF smaller than the 12 MB header read (a test's synthetic model) is read whole", async () => {
  const { writeSynth } = await import("../../../tests/e2e/synth.mjs");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rn-small-"));
  fs.mkdirSync(path.join(dir, "qwen3.8-27b"));
  writeSynth(path.join(dir, "qwen3.8-27b/Qwen3.8-27B-Q4_0.gguf"), { seed: 1 });
  const src = openModel("qwen3.8-27b", { modelDir: dir });
  assert.ok(src.local && fs.statSync(src.local).size < 12 * 2 ** 20);
  const G = await src.header(true);
  assert.ok(Object.keys(G.tensors).length > 0);
  await src.close();
  fs.rmSync(dir, { recursive: true });
});

test("openModel: cfg() and tokJson() reject non-OK HTTP responses instead of returning error JSON", async () => {
  const fetch404 = async () => new Response(JSON.stringify({ error: "not found" }), { status: 404, headers: { "content-type": "application/json" } });
  const src = openModel("qwen3-1.7b", { modelDir: null, fetch: fetch404 });
  try {
    await assert.rejects(src.cfg(), /404/);
    await assert.rejects(src.tokJson(), /404/);
  } finally {
    await src.close();
  }
});

test("rangePrefetcher: duplicate planned reads keep chunk until all reads finish, close() resets held, and len=0 returns empty", async () => {
  const { body, st, get } = fakeFile(16384);
  const pre = rangePrefetcher({ fetchRange: get, concurrency: 2, capBytes: 65536, maxChunk: 4096, gap: 0 });
  pre.plan([{ off: 0, len: 1024 }, { off: 0, len: 1024 }, { off: 4096, len: 1024 }]);
  const first = await pre.read(0, 1024);
  assert.deepEqual(Buffer.from(first), body.subarray(0, 1024));
  // Chunk [0, 1024) must still be available for the second planned read without returning null.
  const second = await pre.read(0, 1024);
  assert.ok(second, "second planned read of same range should hit prefetched chunk");
  assert.deepEqual(Buffer.from(second), body.subarray(0, 1024));
  assert.deepEqual(await pre.read(0, 0), new Uint8Array(0));
  // Wait for chunk [4096, 5120) to finish prefetching, then close() must drop held back to 0.
  await new Promise((r) => setTimeout(r, 30));
  assert.ok(pre.held > 0);
  pre.close();
  assert.equal(pre.held, 0, "close() releases held bytes");
  assert.equal(await pre.read(4096, 1024), null, "closed prefetcher serves no chunks");
  assert.equal(st.calls.length, 2, "each chunk fetched only once");
});

test("fetchRange: zero-length range returns empty without HTTP fetch and inverted range rejects", async () => {
  let called = 0;
  const out = await fetchRange(async () => { called++; return new Response("", { status: 500 }); }, "u", 0, 0);
  assert.deepEqual(out, new Uint8Array(0));
  assert.equal(called, 0);
  await assert.rejects(fetchRange(async () => { called++; return new Response("", { status: 206 }); }, "u", 10, 5, () => {}, { backoffMs: 1 }), /invalid range/i);
  assert.equal(called, 0);
});

test("localFileReader: clamps lanes <= 0 and rejects cleanly if closed while open() is pending", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "lfr-edge-")), file = path.join(dir, "f.bin"), data = randomBytes(4096);
  fs.writeFileSync(file, data);
  const r0 = localFileReader(file, { lanes: 0 });
  const origOpen = fs.promises.open;
  try {
    assert.deepEqual(Buffer.from(await r0.readAt(10, 20)), data.subarray(10, 30));
    assert.equal(r0.handles, 1);
    await r0.close();

    // Close while open() is still pending: readAt must reject with "closed", not EBADF or a silent read.
    let releaseOpen;
    const openStarted = new Promise((res) => {
      fs.promises.open = (...args) => {
        res();
        return new Promise((resolve, reject) => {
          releaseOpen = () => origOpen(...args).then(resolve, reject);
        });
      };
    });
    const r1 = localFileReader(file, { lanes: 1 });
    const pendingRead = r1.readAt(0, 16);
    await openStarted;
    const closing = r1.close();
    releaseOpen();
    await closing;
    await assert.rejects(pendingRead, /closed/);
  } finally {
    fs.promises.open = origOpen;
    await r0.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
