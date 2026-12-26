// pooled pull / list / rm (cli/lib/cache.js) against a local HTTP server with Range support, and the
// room node reading a pulled model from disk (packages/room-node/source.js).
import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createHash, randomBytes } from "node:crypto";
import { pullModel, pullFile, modelState, listModels, removeModel, modelsDir, resolveModel, progressLine, progressPlain, rateMeter, fmtBytes, modelFiles, tryPullLock, pullLock, pullLockPath, PullError } from "../lib/cache.js";
import { parseLendArgs } from "../lib/lend.js";
import { openModel } from "../../packages/room-node/source.js";

// a fake GGUF: the magic, then random bytes
const BODY = Buffer.concat([Buffer.from("GGUF"), randomBytes(3 * 2 ** 20 - 4)]);
const SHA = createHash("sha256").update(BODY).digest("hex");

// serves /Fake-Q8.gguf (Range), /config.json, /tokenizer.json; /wrong.gguf is a different size.
// opts.ranges: every Range header seen
function server() {
  const seen = { ranges: [], gets: 0 };
  const srv = http.createServer((req, res) => {
    const files = { "/Fake-Q8.gguf": BODY, "/wrong.gguf": BODY.subarray(0, 1000), "/config.json": Buffer.from('{"num_hidden_layers":2}'), "/tokenizer.json": Buffer.from("{}") };
    const body = files[req.url];
    if (!body) { res.writeHead(404); res.end(); return; }
    seen.gets++;
    const m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || "");
    if (m) {
      seen.ranges.push(req.headers.range);
      const a = +m[1], b = m[2] ? +m[2] : body.length - 1;
      if (a >= body.length) { res.writeHead(416, { "content-range": `bytes */${body.length}` }); res.end(); return; }
      res.writeHead(206, { "content-range": `bytes ${a}-${b}/${body.length}`, "content-length": b - a + 1 });
      res.end(body.subarray(a, b + 1));
      return;
    }
    res.writeHead(200, { "content-length": body.length });
    // in pieces, so a test can abort in the middle
    let o = 0;
    const next = () => { if (o >= body.length) { res.end(); return; } const n = Math.min(256 * 1024, body.length - o); res.write(body.subarray(o, o + n)); o += n; setImmediate(next); };
    next();
  });
  return new Promise((r) => srv.listen(0, "127.0.0.1", () => r({ srv, seen, base: `http://127.0.0.1:${srv.address().port}` })));
}
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "pooled-pull-"));
const fakeModels = (base) => ({
  "fake-1b": { label: "Fake 1B · Q8", kind: "gguf", gguf: `${base}/Fake-Q8.gguf`, cfg: `${base}/config.json`, tok: `${base}/tokenizer.json` },
  "fake-moe": { label: "Fake MoE · Q4", kind: "qwen35", gguf: `${base}/wrong.gguf` },
});

test("pull: the model's files land in <dir>/<model>, with progress; a second pull does nothing", async () => {
  const { srv, base } = await server();
  const dir = tmp();
  try {
    const MODELS = fakeModels(base), FILES = { "fake-1b": { bytes: BODY.length, sha256: SHA } };
    const seen = [];
    const r = await pullModel("fake-1b", { dir, MODELS, FILES, onProgress: (p) => seen.push(p) });
    assert.equal(r.skipped, false);
    assert.deepEqual(fs.readFileSync(path.join(dir, "fake-1b", "Fake-Q8.gguf")), BODY);
    assert.ok(fs.existsSync(path.join(dir, "fake-1b", "config.json")) && fs.existsSync(path.join(dir, "fake-1b", "tokenizer.json")));
    assert.ok(!fs.existsSync(path.join(dir, "fake-1b", "Fake-Q8.gguf.part")));
    assert.ok(seen.length > 2, "progress as the bytes come");
    assert.equal(seen.at(-1).done, BODY.length); assert.equal(seen.at(-1).total, BODY.length);
    assert.ok(seen.every((p, i) => i === 0 || p.done >= seen[i - 1].done));
    const st = modelState(dir, "fake-1b", MODELS, FILES);
    assert.equal(st.pulled, true); assert.equal(st.main, path.join(dir, "fake-1b", "Fake-Q8.gguf"));
    assert.equal((await pullModel("fake-1b", { dir, MODELS, FILES })).skipped, true);
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: an empty response cannot install a model file of unknown size", async () => {
  const dir = tmp();
  try {
    const MODELS = fakeModels("https://example.invalid");
    for (const headers of [{ "content-length": "0" }, {}]) {
      await assert.rejects(pullModel("fake-1b", { dir, MODELS, fetch: async () => new Response("", { headers }) }),
        (e) => e.type === "short");
      assert.ok(!fs.existsSync(path.join(dir, "fake-1b", "config.json")));
    }
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: an empty cached side file is missing and only that file is retried", async () => {
  const dir = tmp(), MODELS = fakeModels("https://example.invalid"), d = path.join(dir, "fake-1b");
  try {
    fs.mkdirSync(d);
    fs.writeFileSync(path.join(d, "Fake-Q8.gguf"), "GGUF");
    fs.writeFileSync(path.join(d, "config.json"), "{}");
    fs.writeFileSync(path.join(d, "tokenizer.json"), "");
    assert.equal(modelState(dir, "fake-1b", MODELS).pulled, false);
    const urls = [];
    const result = await pullModel("fake-1b", { dir, MODELS, fetch: async (url) => {
      urls.push(url);
      return new Response("{}");
    } });
    assert.deepEqual(urls, [MODELS["fake-1b"].tok]);
    assert.equal(result.skipped, false);
    assert.equal(modelState(dir, "fake-1b", MODELS).pulled, true);
    assert.equal(fs.readFileSync(path.join(d, "tokenizer.json"), "utf8"), "{}");
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: an empty 206 cannot turn an unfinished side file into a complete one", async () => {
  const dir = tmp(), f = { name: "config.json", url: "https://example.invalid/config.json" };
  const part = path.join(dir, f.name + ".part");
  try {
    fs.writeFileSync(part, '{"v":');
    await assert.rejects(pullFile(f, dir, { fetch: async () => new Response("", {
      status: 206, headers: { "content-range": "bytes 5-6/*" },
    }) }), (e) => e.type === "short");
    assert.equal(fs.readFileSync(part, "utf8"), '{"v":');
    const result = await pullFile(f, dir, { fetch: async (_url, opts) => {
      assert.equal(opts.headers.range, "bytes=5-");
      return new Response("1}", { status: 206, headers: { "content-range": "bytes 5-6/7" } });
    } });
    assert.equal(fs.readFileSync(result.path, "utf8"), '{"v":1}');
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: an abort leaves a .part, and the next pull resumes it with a Range request", async () => {
  const { srv, seen, base } = await server();
  const dir = tmp();
  try {
    const MODELS = fakeModels(base), FILES = { "fake-1b": { bytes: BODY.length, sha256: SHA } };
    const ac = new AbortController();
    await assert.rejects(pullModel("fake-1b", { dir, MODELS, FILES, signal: ac.signal, onProgress: (p) => { if (p.done > BODY.length / 3) ac.abort(); } }),
      (e) => e.type === "aborted");
    const part = path.join(dir, "fake-1b", "Fake-Q8.gguf.part");
    const had = fs.statSync(part).size;
    assert.ok(had > 0 && had < BODY.length, `a partial file (${had})`);
    assert.equal(modelState(dir, "fake-1b", MODELS, FILES).pulled, false);
    assert.equal(modelState(dir, "fake-1b", MODELS, FILES).partBytes, had);
    let first = null;
    const r = await pullModel("fake-1b", { dir, MODELS, FILES, onProgress: (p) => { first ??= p; } });
    assert.equal(first.resumed, had, "picks up where it stopped");
    assert.ok(seen.ranges.includes(`bytes=${had}-`));
    assert.deepEqual(fs.readFileSync(path.join(dir, "fake-1b", "Fake-Q8.gguf")), BODY);
    assert.equal(r.skipped, false);
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: a whole .part (stopped right at the end) is kept: the server's 416 says it is complete", async () => {
  const { srv, base } = await server();
  const dir = tmp();
  try {
    const MODELS = fakeModels(base), FILES = { "fake-1b": { bytes: BODY.length, sha256: SHA } };
    fs.mkdirSync(path.join(dir, "fake-1b"), { recursive: true });
    fs.writeFileSync(path.join(dir, "fake-1b", "Fake-Q8.gguf.part"), BODY);
    const r = await pullFile({ name: "Fake-Q8.gguf", url: `${base}/Fake-Q8.gguf`, bytes: null, sha256: SHA, main: true }, path.join(dir, "fake-1b"));
    assert.equal(r.bytes, BODY.length);
    assert.deepEqual(fs.readFileSync(path.join(dir, "fake-1b", "Fake-Q8.gguf")), BODY);
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: a file of the wrong size or hash is rejected and never becomes the model", async () => {
  const { srv, base } = await server();
  const dir = tmp();
  try {
    const MODELS = fakeModels(base);
    // the server's file is 1000 bytes, room/models.js FILES says otherwise
    await assert.rejects(pullModel("fake-moe", { dir, MODELS, FILES: { "fake-moe": { bytes: 5000 } } }), (e) => e.type === "size" && /1000 bytes, not the 5000/.test(e.message));
    assert.ok(!fs.existsSync(path.join(dir, "fake-moe", "wrong.gguf")));
    assert.equal(modelState(dir, "fake-moe", MODELS, { "fake-moe": { bytes: 5000 } }).pulled, false);
    // right size, wrong SHA-256: removed
    await assert.rejects(pullModel("fake-1b", { dir, MODELS, FILES: { "fake-1b": { bytes: BODY.length, sha256: "0".repeat(64) } } }), (e) => e.type === "hash");
    assert.ok(!fs.existsSync(path.join(dir, "fake-1b", "Fake-Q8.gguf")) && !fs.existsSync(path.join(dir, "fake-1b", "Fake-Q8.gguf.part")));
    // a file of the wrong size under the final name (copied by hand) is not taken as pulled
    fs.writeFileSync(path.join(dir, "fake-1b", "Fake-Q8.gguf"), "short");
    assert.equal(modelState(dir, "fake-1b", MODELS, { "fake-1b": { bytes: BODY.length } }).pulled, false);
    // an unknown host answer
    await assert.rejects(pullFile({ name: "x.gguf", url: `${base}/nothing.gguf`, main: true }, dir), (e) => e.type === "http" && /404/.test(e.message));
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: a big file comes in several ranges at once, resumes each after an abort, and keeps a one-connection .part", async () => {
  const { srv, seen, base } = await server();
  const dir = tmp();
  try {
    const MODELS = fakeModels(base), FILES = { "fake-1b": { bytes: BODY.length, sha256: SHA } };
    const seg = { segments: 4, minSegmentedBytes: 0 };
    const gguf = path.join(dir, "fake-1b", "Fake-Q8.gguf"), part = gguf + ".part";
    // straight through: four ranges that cover the file
    const r = await pullModel("fake-1b", { dir, MODELS, FILES, ...seg });
    assert.equal(r.skipped, false);
    assert.deepEqual(fs.readFileSync(gguf), BODY);
    const q = BODY.length / 4;
    for (let i = 0; i < 4; i++) assert.ok(seen.ranges.includes(`bytes=${Math.floor(q * i)}-${Math.floor(q * (i + 1)) - 1}`), `range ${i}`);
    assert.ok(!fs.existsSync(part) && !fs.existsSync(part + ".json"));
    removeModel(dir, "fake-1b");
    // stopped halfway: the .part and its .json say how far each range got; the next pull asks only for the rest
    const ac = new AbortController();
    await assert.rejects(pullModel("fake-1b", { dir, MODELS, FILES, ...seg, signal: ac.signal, onProgress: (p) => { if (p.done > BODY.length / 3) ac.abort(); } }),
      (e) => e.type === "aborted");
    const meta = JSON.parse(fs.readFileSync(part + ".json", "utf8"));
    const had = meta.base + meta.segs.reduce((a, g) => a + g.done, 0);
    assert.ok(had > 0 && had < BODY.length, `partial (${had})`);
    assert.equal(modelState(dir, "fake-1b", MODELS, FILES).partBytes, had);
    seen.ranges.length = 0;
    let first = null;
    await pullModel("fake-1b", { dir, MODELS, FILES, ...seg, onProgress: (p) => { first ??= p; } });
    assert.equal(first.resumed, had);
    for (const g of meta.segs) if (g.done < g.end - g.start) assert.ok(seen.ranges.includes(`bytes=${g.start + g.done}-${g.end - 1}`));
    assert.deepEqual(fs.readFileSync(gguf), BODY);
    assert.ok(!fs.existsSync(part + ".json"));
    removeModel(dir, "fake-1b");
    // a .part from a one-connection download (0.3.0): its bytes stay, the ranges fetch the rest
    fs.mkdirSync(path.dirname(part), { recursive: true });
    fs.writeFileSync(part, BODY.subarray(0, 1000000));
    seen.ranges.length = 0;
    await pullModel("fake-1b", { dir, MODELS, FILES, ...seg });
    assert.deepEqual(fs.readFileSync(gguf), BODY);
    assert.ok(seen.ranges.some((r) => r.startsWith("bytes=1000000-")), "starts after the bytes it had");
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: an empty 200 to a single range request keeps the existing prefix", async () => {
  const { srv, base } = await server();
  const dir = tmp();
  try {
    const f = { name: "Fake-Q8.gguf", url: base + "/Fake-Q8.gguf", bytes: BODY.length, sha256: SHA };
    const dest = path.join(dir, f.name);
    fs.writeFileSync(dest + ".part", BODY.subarray(0, 1024));
    await assert.rejects(pullFile(f, dir, { segments: 1, fetch: async (_, opts) => {
      assert.equal(opts.headers.range, "bytes=1024-");
      return new Response("");
    } }), (e) => e.type === "short");
    const retried = await pullFile(f, dir, { segments: 1 });
    assert.equal(retried.resumedFrom, 1024);
    assert.deepEqual(fs.readFileSync(dest), BODY);
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

for (const [failure, retry] of [["aborted", 2], ["empty", 2], ["aborted", 1]]) {
  test(`pull: ${failure} fallback after ignored ranges, then a ${retry === 1 ? "single-connection" : "segmented"} retry`, async () => {
    const { srv, base } = await server();
    const dir = tmp();
    try {
      const f = { name: "Fake-Q8.gguf", url: `${base}/Fake-Q8.gguf`, bytes: BODY.length, sha256: SHA };
      const dest = path.join(dir, f.name), ac = new AbortController();
      const seg = { segments: 2, minSegmentedBytes: 0 };
      fs.writeFileSync(dest + ".part", BODY.subarray(0, 1024));
      await assert.rejects(pullFile(f, dir, { ...seg, signal: ac.signal, fetch: async (_, opts) => {
        if (opts.headers?.range) return new Response(null, { status: 200 });
        if (failure === "empty") return new Response("");
        ac.abort();
        throw ac.signal.reason;
      } }), (e) => e.type === (failure === "empty" ? "short" : "aborted"));
      assert.ok(fs.existsSync(dest + ".part.json"));
      const r = await pullFile(f, dir, { ...seg, segments: retry });
      assert.equal(r.resumedFrom, 1024);
      assert.deepEqual(fs.readFileSync(dest), BODY);
    } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
  });
}

for (const [segments, status] of [[1, 200], [1, 416], [4, 200]]) {
  test(`pull: stopping at HTTP ${status} fallback keeps the prefix (segments=${segments})`, async () => {
    const { srv, base, seen } = await server();
    const dir = tmp(), ac = new AbortController();
    try {
      const f = { name: "Fake-Q8.gguf", url: base + "/Fake-Q8.gguf", bytes: BODY.length, sha256: SHA };
      const part = path.join(dir, f.name + ".part"), had = BODY.length - 1024;
      fs.writeFileSync(part, BODY.subarray(0, had)); // one remaining range
      let requests = 0;
      const fetch = async () => {
        requests++;
        if (ac.signal.aborted) throw ac.signal.reason;
        if (segments === 1 && status === 200) { ac.abort(); return new Response(BODY); }
        // The 416 and segmented paths cancel the response before retrying.
        return new Response(new ReadableStream({ cancel() { ac.abort(); } }), { status });
      };
      await assert.rejects(pullFile(f, dir, { segments, minSegmentedBytes: 0, fetch, signal: ac.signal }),
        (e) => e.type === "aborted");
      assert.equal(requests, 1);
      const result = await pullFile(f, dir, { segments: 1 });
      assert.equal(result.resumedFrom, had);
      assert.deepEqual(seen.ranges, [`bytes=${had}-`]);
      assert.deepEqual(fs.readFileSync(result.path), BODY);
    } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
  });
}

test("pull: a single connection keeps completed ranges until the first replacement byte", async () => {
  const { srv, base, seen } = await server();
  const dir = tmp();
  try {
    const f = { name: "Fake-Q8.gguf", url: base + "/Fake-Q8.gguf", bytes: BODY.length };
    const part = path.join(dir, f.name + ".part"), half = BODY.length / 2;
    const data = Buffer.from(BODY).fill(0, 1024, half);
    const marker = JSON.stringify({ total: f.bytes, base: 0, segs: [
      { start: 0, end: half, done: 1024 }, { start: half, end: f.bytes, done: half },
    ] });
    fs.writeFileSync(part, data);
    fs.writeFileSync(part + ".json", marker);
    await assert.rejects(pullFile(f, dir, { segments: 1, fetch: async () => new Response("") }),
      (e) => e.type === "short");
    assert.deepEqual(fs.readFileSync(part), data);
    assert.equal(fs.readFileSync(part + ".json", "utf8"), marker);
    const r = await pullFile(f, dir, { segments: 1 });
    assert.deepEqual(seen.ranges, ["bytes=1024-"]);
    assert.deepEqual(fs.readFileSync(r.path), BODY);
    assert.ok(!fs.existsSync(part + ".json"));
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pull: a server that ignores ranges still works (one connection), and a wrong size is caught in ranges too", async () => {
  const srv = http.createServer((req, res) => { res.writeHead(200, { "content-length": BODY.length }); res.end(BODY); });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${srv.address().port}`;
  const dir = tmp();
  try {
    const f = { name: "Fake-Q8.gguf", url: `${base}/Fake-Q8.gguf`, bytes: BODY.length, sha256: SHA, main: true };
    const r = await pullFile(f, dir, { segments: 4, minSegmentedBytes: 0 });
    assert.deepEqual(fs.readFileSync(r.path), BODY);
    assert.ok(!fs.existsSync(r.path + ".part.json"));
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
  const { srv: s2, base: b2 } = await server();
  const d2 = tmp();
  try {
    await assert.rejects(pullFile({ name: "Fake-Q8.gguf", url: `${b2}/Fake-Q8.gguf`, bytes: BODY.length + 5, main: true }, d2, { segments: 4, minSegmentedBytes: 0 }),
      (e) => e.type === "size");
    assert.ok(!fs.existsSync(path.join(d2, "Fake-Q8.gguf.part")) && !fs.existsSync(path.join(d2, "Fake-Q8.gguf.part.json")));
  } finally { s2.close(); fs.rmSync(d2, { recursive: true, force: true }); }
});

test("pull: bounded 206 and 416 responses without numeric Content-Range total do not use Content-Length as file size", async () => {
  let gets = 0;
  const srv = http.createServer((req, res) => {
    gets++;
    const m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || "");
    if (m) {
      const a = +m[1], b = m[2] ? +m[2] : BODY.length - 1;
      if (a >= BODY.length) {
        const msg = "Range Not Satisfiable";
        res.writeHead(416, { "content-length": Buffer.byteLength(msg) });
        res.end(msg);
        return;
      }
      const slice = BODY.subarray(a, b + 1);
      res.writeHead(206, { "content-range": `bytes ${a}-${b}/*`, "content-length": slice.length });
      res.end(slice);
      return;
    }
    res.writeHead(200, { "content-length": BODY.length });
    res.end(BODY);
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${srv.address().port}`;
  const dir = tmp();
  try {
    // Segmented 206 with Content-Range ".../*" must not treat segment Content-Length as total file size
    const f = { name: "Fake-Q8.gguf", url: `${base}/Fake-Q8.gguf`, bytes: BODY.length, sha256: SHA, main: true };
    const r = await pullFile(f, dir, { segments: 4, minSegmentedBytes: 0 });
    assert.deepEqual(fs.readFileSync(r.path), BODY);
    assert.equal(gets, 4);

    // 416 with an error body and no Content-Range must fall back to expected bytes instead of re-downloading
    fs.rmSync(r.path);
    fs.writeFileSync(r.path + ".part", BODY);
    gets = 0;
    const r2 = await pullFile(f, dir, { segments: 1 });
    assert.equal(gets, 1);
    assert.equal(r2.bytes, BODY.length);
    assert.deepEqual(fs.readFileSync(r2.path), BODY);
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("list and rm: what is here, what is not, partial downloads; rm deletes one model", async () => {
  const { srv, base } = await server();
  const dir = tmp();
  try {
    const MODELS = fakeModels(base), FILES = { "fake-1b": { bytes: BODY.length }, "fake-moe": { bytes: 1000 } };
    await pullModel("fake-1b", { dir, MODELS, FILES });
    fs.mkdirSync(path.join(dir, "fake-moe"), { recursive: true });
    fs.writeFileSync(path.join(dir, "fake-moe", "wrong.gguf.part"), Buffer.alloc(300));
    const rows = listModels(dir, MODELS, FILES);
    assert.deepEqual(rows.map((r) => [r.key, r.pulled]), [["fake-1b", true], ["fake-moe", false]]);
    assert.equal(rows[0].bytes, BODY.length + 23 + 2);
    assert.equal(rows[1].partBytes, 300); assert.equal(rows[1].fileBytes, 1000);
    assert.equal(removeModel(dir, "fake-1b"), BODY.length + 25);
    assert.equal(modelState(dir, "fake-1b", MODELS, FILES).pulled, false);
    assert.equal(removeModel(dir, "fake-1b"), null, "nothing left to remove");
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

test("the models directory: --models, else POOLED_MODELS, else ~/.pooled/models; names by a part of them", () => {
  assert.equal(modelsDir({ flag: "/m", env: { POOLED_MODELS: "/e" } }), "/m");
  assert.equal(modelsDir({ env: { POOLED_MODELS: "/e" } }), "/e");
  assert.equal(modelsDir({ env: {} }), path.join(os.homedir(), ".pooled", "models"));
  const keys = ["qwen3-0.6b", "qwen3-1.7b", "qwen3.8-27b", "qwen3.6-35b-moe"];
  assert.deepEqual(resolveModel("35b", keys), { key: "qwen3.6-35b-moe" });
  assert.deepEqual(resolveModel("QWEN3-1.7B", keys), { key: "qwen3-1.7b" });
  assert.match(resolveModel("qwen3", keys).error, /more than one/);
  assert.match(resolveModel("gpt", keys).error, /unknown model/);
  assert.deepEqual(modelFiles("x", { x: { label: "X", kind: "qwen35", gguf: "https://h/a/X.gguf" } }).map((f) => f.name), ["X.gguf"]);
});

test("progress: one line with a bar, %, size, speed and ETA that fits the width; plain lines for logs", () => {
  const l = progressLine({ done: 512 * 2 ** 20, total: 2 * 2 ** 30, bps: 64 * 2 ** 20, width: 80 });
  assert.match(l, /▕█+░+▏\s+25%\s+512 MB \/ 2\.0 GB\s+64 MB\/s\s+ETA 24s/);
  assert.ok(l.length <= 80);
  assert.ok(progressLine({ done: 1, total: 2 ** 40, bps: 1, width: 40 }).length <= 40);
  assert.equal(progressPlain({ done: 2 ** 30, total: 4 * 2 ** 30, bps: 2 ** 30 / 10 }), "25% 1.0 GB of 4.0 GB at 102 MB/s, 30s left");
  let t = 0;
  const rate = rateMeter(5000, () => t);
  assert.equal(rate(0), null);
  t = 1000; assert.equal(rate(10 * 2 ** 20), 10 * 2 ** 20);
  assert.equal(fmtBytes(20836243072), "19.4 GB");
});

test("host and join read a pulled model from disk: the room node finds <dir>/<model>/<file>", async () => {
  const dir = tmp();
  try {
    fs.mkdirSync(path.join(dir, "qwen3-1.7b"), { recursive: true });
    fs.writeFileSync(path.join(dir, "qwen3-1.7b", "Qwen3-1.7B-Q8_0.gguf"), BODY);
    fs.writeFileSync(path.join(dir, "qwen3-1.7b", "config.json"), '{"num_hidden_layers":28}');
    const src = openModel("qwen3-1.7b", { modelDir: dir });
    assert.equal(src.local, path.join(dir, "qwen3-1.7b", "Qwen3-1.7B-Q8_0.gguf"));
    assert.deepEqual(Buffer.from(await src.readAt(0, 4)), Buffer.from("GGUF"));
    assert.equal((await src.cfg()).num_hidden_layers, 28, "the side files next to it");
    await src.close();
    // not pulled: the URL (range requests), as before
    assert.equal(openModel("qwen3.6-35b-moe", { modelDir: dir }).local, null);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pooled host <model>: the model as a positional (or a part of its name), --model still works", () => {
  const MODELS = { "qwen3-1.7b": { kind: "gguf" }, "qwen3.6-35b-moe": { kind: "qwen35" } };
  assert.equal(parseLendArgs("host", ["qwen3.6-35b-moe"], { models: MODELS }).model, "qwen3.6-35b-moe");
  assert.equal(parseLendArgs("host", ["35b"], { models: MODELS }).model, "qwen3.6-35b-moe");
  assert.equal(parseLendArgs("host", ["--model", "qwen3.6-35b-moe"], { models: MODELS }).model, "qwen3.6-35b-moe");
  assert.equal(parseLendArgs("host", ["qwen3.6-35b-moe", "--model", "qwen3.6-35b-moe"], { models: MODELS }).modelGiven, true);
  const d = parseLendArgs("host", [], { models: MODELS });
  assert.equal(d.model, "qwen3-1.7b"); assert.equal(d.modelGiven, false);
});

test("one writer per model: .pull.lock, taken over only when its process is gone and it is unchanged", async () => {
  const { tryPullLock, pullLock, pullLockPath } = await import("../lib/cache.js");
  const fs2 = await import("node:fs"); const os2 = await import("node:os"); const path2 = await import("node:path");
  const dir = fs2.mkdtempSync(path2.join(os2.tmpdir(), "pooled-lock-"));
  const rel = tryPullLock(dir, "qwen3-1.7b");
  assert.ok(rel, "free: taken");
  const held = JSON.parse(fs2.readFileSync(pullLockPath(dir, "qwen3-1.7b"), "utf8"));
  assert.equal(held.pid, process.pid); assert.equal(held.host, os2.hostname()); assert.ok(Date.parse(held.at));
  assert.equal(tryPullLock(dir, "qwen3-1.7b", { pid: 999999 }), null, "a live holder (this process) keeps it");
  rel();
  assert.ok(!fs2.existsSync(pullLockPath(dir, "qwen3-1.7b")), "released");
  // a dead holder's lock is taken over
  fs2.writeFileSync(pullLockPath(dir, "qwen3-1.7b"), JSON.stringify({ pid: 424242, host: os2.hostname(), at: new Date().toISOString() }));
  const rel2 = tryPullLock(dir, "qwen3-1.7b", { isAlive: () => false });
  assert.ok(rel2); rel2();
  // another machine's lock (a shared folder) counts for a day
  fs2.writeFileSync(pullLockPath(dir, "qwen3-1.7b"), JSON.stringify({ pid: 1, host: "other-machine", at: new Date().toISOString() }));
  assert.equal(tryPullLock(dir, "qwen3-1.7b", { isAlive: () => false }), null);
  fs2.writeFileSync(pullLockPath(dir, "qwen3-1.7b"), JSON.stringify({ pid: 1, host: "other-machine", at: new Date(Date.now() - 2 * 864e5).toISOString() }));
  const rel3 = tryPullLock(dir, "qwen3-1.7b"); assert.ok(rel3); rel3();
  // a lock that changed after it was judged stale is not removed (someone took it over meanwhile)
  fs2.writeFileSync(pullLockPath(dir, "qwen3-1.7b"), JSON.stringify({ pid: 424242, host: os2.hostname(), at: "x" }));
  let calls = 0;
  const r4 = tryPullLock(dir, "qwen3-1.7b", { isAlive: (pid) => { if (calls++ === 0) fs2.writeFileSync(pullLockPath(dir, "qwen3-1.7b"), JSON.stringify({ pid: 777, host: os2.hostname(), at: "y" })); return pid === 777; } });
  assert.equal(r4, null, "the fresh lock stays");
  assert.equal(JSON.parse(fs2.readFileSync(pullLockPath(dir, "qwen3-1.7b"), "utf8")).pid, 777);
  // waiting: onWait once, then the lock when it frees; an abort stops the wait
  let waited = 0;
  setTimeout(() => fs2.rmSync(pullLockPath(dir, "qwen3-1.7b")), 60);
  const r5 = await pullLock(dir, "qwen3-1.7b", { pollMs: 20, onWait: () => waited++, isAlive: () => true });
  assert.equal(waited, 1); r5();
  const keep = tryPullLock(dir, "qwen3-1.7b");
  const ac = new AbortController(); setTimeout(() => ac.abort(), 50);
  await assert.rejects(pullLock(dir, "qwen3-1.7b", { pollMs: 20, signal: ac.signal, pid: 5 }), /stopped/);
  keep();
  fs2.rmSync(dir, { recursive: true, force: true });
});

test("tryPullLock: a new writer may still be filling in the lock", () => {
  const dir = tmp();
  const p = pullLockPath(dir, "tiny");
  fs.mkdirSync(path.dirname(p), { recursive: true });
  try {
    // A second process reaches the lock between open("wx") and the first write.
    const fd = fs.openSync(p, "wx");
    try {
      assert.equal(tryPullLock(dir, "tiny"), null);
      fs.writeFileSync(fd, JSON.stringify({ pid: process.pid, host: os.hostname(), at: new Date().toISOString() }));
    } finally { fs.closeSync(fd); }
    assert.equal(tryPullLock(dir, "tiny"), null);
    // A process that died before writing cannot leave the model locked forever.
    fs.writeFileSync(p, "");
    const old = new Date(Date.now() - 3600e3);
    fs.utimesSync(p, old, old);
    const release = tryPullLock(dir, "tiny");
    assert.ok(release);
    release();
    assert.deepEqual(fs.readdirSync(path.dirname(p)), []);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("tryPullLock: two callers racing to replace a dead holder get one writer", () => {
  const dir = tmp();
  const p = pullLockPath(dir, "tiny");
  fs.mkdirSync(path.dirname(p), { recursive: true });
  fs.writeFileSync(p, JSON.stringify({ pid: process.pid + 1, host: os.hostname(), at: new Date().toISOString() }));
  const remove = fs.rmSync;
  let other = null, raced = false;
  const opts = { isAlive: (pid) => pid === process.pid };
  try {
    fs.rmSync = (file, ...args) => {
      if (file === p && !raced) {
        // Another caller arrives after the last stale check, just before unlink.
        raced = true;
        other = tryPullLock(dir, "tiny", opts);
      }
      return remove(file, ...args);
    };
    const release = tryPullLock(dir, "tiny", opts);
    assert.ok(raced);
    assert.equal([release, other].filter(Boolean).length, 1);
    assert.equal(tryPullLock(dir, "tiny", opts), null);
    (release || other)();
    assert.deepEqual(fs.readdirSync(path.dirname(p)), []);
  } finally { fs.rmSync = remove; fs.rmSync(dir, { recursive: true, force: true }); }
});

test("tryPullLock: a busy setup marker must not block the next pull after release", () => {
  const dir = tmp();
  const guard = pullLockPath(dir, "tiny") + ".takeover";
  const unlink = fs.unlinkSync;
  let busy = false;
  try {
    fs.unlinkSync = (file, ...args) => {
      if (!busy && typeof file === "string" && path.dirname(file) === guard) {
        busy = true;
        throw Object.assign(new Error("busy"), { code: "EBUSY" });
      }
      return unlink(file, ...args);
    };
    const first = tryPullLock(dir, "tiny");
    assert.ok(first);
    first();
    assert.ok(busy);
    const next = tryPullLock(dir, "tiny");
    assert.ok(next);
    next();
    assert.deepEqual(fs.readdirSync(path.dirname(guard)), []);
  } finally { fs.unlinkSync = unlink; fs.rmSync(dir, { recursive: true, force: true }); }
});

test("tryPullLock: a crashed takeover stops blocking a dead holder", () => {
  const dir = tmp();
  try {
    const p = pullLockPath(dir, "tiny");
    const takeover = p + ".takeover";
    const marker = path.join(takeover, ".pull.lock.takeover-ABC123");
    fs.mkdirSync(takeover, { recursive: true });
    fs.writeFileSync(p, JSON.stringify({ pid: process.pid + 1, host: os.hostname() }));
    const opts = { isAlive: () => false };
    const old = new Date(Date.now() - 3600e3);
    fs.writeFileSync(marker, JSON.stringify({ host: os.hostname(), pid: process.pid, at: old.toISOString() }));
    fs.utimesSync(marker, old, old);
    assert.equal(tryPullLock(dir, "tiny", opts), null);
    fs.writeFileSync(marker, JSON.stringify({ host: os.hostname(), pid: -1, at: new Date().toISOString() }));
    const release = tryPullLock(dir, "tiny", opts);
    assert.ok(release);
    release();
    assert.deepEqual(fs.readdirSync(path.dirname(p)), []);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pullLock: rejects pre-aborted signals without locking and aborts promptly during pollMs", async () => {
  const dir = tmp();
  try {
    const pre = new AbortController();
    pre.abort();
    await assert.rejects(pullLock(dir, "qwen3-1.7b", { signal: pre.signal }), (e) => e instanceof PullError && e.type === "aborted");
    assert.ok(!fs.existsSync(pullLockPath(dir, "qwen3-1.7b")), "pre-aborted pullLock must not create .pull.lock");

    const keep = tryPullLock(dir, "qwen3-1.7b");
    assert.ok(keep);
    const ac = new AbortController();
    setTimeout(() => { ac.abort(); keep(); }, 25);
    const t0 = Date.now();
    await assert.rejects(
      pullLock(dir, "qwen3-1.7b", { pollMs: 1200, signal: ac.signal, pid: 5 }),
      (e) => e instanceof PullError && e.type === "aborted",
    );
    const elapsed = Date.now() - t0;
    assert.ok(elapsed < 400, `pullLock waited ${elapsed}ms instead of aborting promptly`);
    assert.ok(!fs.existsSync(pullLockPath(dir, "qwen3-1.7b")), "aborted pullLock must not acquire lock after release");
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("tryPullLock: malformed foreign timestamp is stale and stale release does not delete another host's same-PID lock", () => {
  const dir = tmp();
  try {
    const lp = pullLockPath(dir, "qwen3-1.7b");
    fs.mkdirSync(path.dirname(lp), { recursive: true });
    // unparseable foreign timestamp must not deadlock forever
    fs.writeFileSync(lp, JSON.stringify({ pid: 1, host: "other-machine", at: "not-a-date" }));
    const rel = tryPullLock(dir, "qwen3-1.7b", { hostname: "host-a", isAlive: () => false });
    assert.ok(rel, "foreign lock with malformed timestamp should be treated as stale");
    rel();

    // shared folder: host-a (PID 1) expires, host-b (also PID 1) takes over; stale host-a release must keep host-b's lock
    const relA = tryPullLock(dir, "qwen3-1.7b", { pid: 1, hostname: "host-a" });
    assert.ok(relA);
    fs.writeFileSync(lp, JSON.stringify({ pid: 1, host: "host-a", at: new Date(Date.now() - 2 * 864e5).toISOString() }));
    const relB = tryPullLock(dir, "qwen3-1.7b", { pid: 1, hostname: "host-b" });
    assert.ok(relB, "host-b takes over expired host-a lock");
    relA();
    assert.ok(fs.existsSync(lp), "stale release from host-a must not delete host-b's active lock");
    assert.equal(JSON.parse(fs.readFileSync(lp, "utf8")).host, "host-b");
    relB();
    assert.ok(!fs.existsSync(lp));
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pullFile: wraps fetch aborts/network errors, rejects mismatched 206 start, and handles WriteStream open errors cleanly", async () => {
  const dir = tmp();
  try {
    const f = { name: "Tiny.gguf", url: "https://example.invalid/Tiny.gguf", bytes: 1000, main: true };
    const part = path.join(dir, "Tiny.gguf.part");
    fs.writeFileSync(part + ".json", '{"keep":true}');

    // already-aborted signal must not wipe existing .part.json
    const pre = new AbortController();
    pre.abort();
    await assert.rejects(pullFile(f, dir, { segments: 1, signal: pre.signal, fetch: async () => { throw new Error("should not fetch"); } }),
      (e) => e instanceof PullError && e.type === "aborted");
    assert.ok(fs.existsSync(part + ".json"), "pre-aborted pullFile preserves .part.json");

    // single-connection fetch AbortError and network error normalize to PullError
    await assert.rejects(
      pullFile(f, dir, { segments: 1, fetch: async () => { throw Object.assign(new Error("The operation was aborted"), { name: "AbortError" }); } }),
      (e) => e instanceof PullError && e.type === "aborted",
    );
    await assert.rejects(
      pullFile(f, dir, { segments: 1, fetch: async () => { throw new TypeError("fetch failed"); } }),
      (e) => e instanceof PullError && e.type === "network",
    );

    // single-connection resume with mismatched 206 Content-Range start offset must reject without corrupting .part
    fs.writeFileSync(part, Buffer.alloc(400, 0xaa));
    let cancelled = false;
    await assert.rejects(
      pullFile(f, dir, {
        segments: 1,
        fetch: async () => ({
          ok: true,
          status: 206,
          headers: new Headers({ "content-range": "bytes 0-999/1000", "content-length": "1000" }),
          body: { cancel: async () => { cancelled = true; }, async *[Symbol.asyncIterator]() { yield Buffer.alloc(1000); } },
        }),
      }),
      (e) => e instanceof PullError && e.type === "http",
    );
    assert.equal(cancelled, true);
    assert.equal(fs.statSync(part).size, 400, "existing .part bytes untouched on mismatched 206 start");
    fs.rmSync(part, { force: true });

    // disk WriteStream error (part path is a directory -> EISDIR) rejects cleanly instead of crashing or hanging
    fs.mkdirSync(part);
    await assert.rejects(
      pullFile({ name: "Tiny.gguf", url: "https://example.invalid/Tiny.gguf", bytes: 4, main: true }, dir, {
        segments: 1,
        fetch: async () => ({
          ok: true,
          status: 200,
          headers: new Headers({ "content-length": "4" }),
          body: { cancel: async () => {}, async *[Symbol.asyncIterator]() { yield Buffer.from("GGUF"); } },
        }),
      }),
      (e) => e instanceof PullError && e.type === "io",
    );
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("pullSegmented & modelState: recovers from corrupt .part.json, rejects wrong 206 start, and loops short fh.write", async () => {
  const { srv, base } = await server();
  const dir = tmp();
  try {
    const MODELS = fakeModels(base), FILES = { "fake-1b": { bytes: BODY.length, sha256: SHA } };
    const folder = path.join(dir, "fake-1b");
    const gguf = path.join(folder, "Fake-Q8.gguf");
    const part = gguf + ".part";
    fs.mkdirSync(folder, { recursive: true });

    // corrupt .part.json with non-numeric done and empty segs: modelState must report 0 (never NaN) and pullFile recovers
    fs.writeFileSync(part, Buffer.alloc(BODY.length));
    fs.writeFileSync(part + ".json", JSON.stringify({ total: BODY.length, base: 0, segs: [{ start: 0, end: BODY.length, done: "bad" }] }));
    assert.equal(modelState(dir, "fake-1b", MODELS, FILES).partBytes, 0);
    fs.writeFileSync(part + ".json", JSON.stringify({ total: BODY.length, base: 0, segs: [] }));
    assert.equal(modelState(dir, "fake-1b", MODELS, FILES).partBytes, 0);
    const r = await pullModel("fake-1b", { dir, MODELS, FILES, segments: 4, minSegmentedBytes: 0 });
    assert.equal(r.skipped, false);
    assert.deepEqual(fs.readFileSync(gguf), BODY);
    assert.ok(!fs.existsSync(part + ".json"));

    // segmented 206 with mismatched Content-Range start offset rejects instead of corrupting .part
    const dir2 = tmp();
    try {
      const segSize = 512 * 1024;
      const f2 = { name: "Seg.gguf", url: "https://example.invalid/Seg.gguf", bytes: segSize, main: true };
      await assert.rejects(
        pullFile(f2, dir2, {
          segments: 2,
          minSegmentedBytes: 0,
          fetch: async (_url, { headers }) => {
            const m = /^bytes=(\d+)-(\d+)$/.exec(headers.range);
            const a = +m[1], b = +m[2];
            const badStart = 0; // second range (a = 262144) receives wrong start 0
            const len = b - a + 1;
            return {
              ok: true,
              status: 206,
              headers: new Headers({ "content-range": `bytes ${badStart}-${badStart + len - 1}/${segSize}`, "content-length": String(len) }),
              body: { cancel: async () => {}, async *[Symbol.asyncIterator]() { yield Buffer.alloc(len, 1); } },
            };
          },
        }),
        (e) => e instanceof PullError && e.type === "http",
      );
    } finally { fs.rmSync(dir2, { recursive: true, force: true }); }

    // short fh.write (partial bytesWritten per call) still writes every byte cleanly without zero holes
    const dir3 = tmp();
    const origOpen = fs.promises.open;
    try {
      const small = Buffer.concat([Buffer.from("GGUF"), randomBytes(4092)]);
      const smallSha = createHash("sha256").update(small).digest("hex");
      fs.promises.open = async (...args) => {
        const fh = await origOpen(...args);
        const origWrite = fh.write.bind(fh);
        fh.write = async (buf, offset, length, position) => origWrite(buf, offset, Math.min(length, 512), position);
        return fh;
      };
      const f3 = { name: "ShortWrite.gguf", url: "https://example.invalid/ShortWrite.gguf", bytes: small.length, sha256: smallSha, main: true };
      const r3 = await pullFile(f3, dir3, {
        segments: 2,
        minSegmentedBytes: 0,
        fetch: async (_url, { headers }) => {
          const m = /^bytes=(\d+)-(\d+)$/.exec(headers.range);
          const a = +m[1], b = +m[2];
          const slice = small.subarray(a, b + 1);
          return {
            ok: true,
            status: 206,
            headers: new Headers({ "content-range": `bytes ${a}-${b}/${small.length}`, "content-length": String(slice.length) }),
            body: { cancel: async () => {}, async *[Symbol.asyncIterator]() { yield slice; } },
          };
        },
      });
      assert.deepEqual(fs.readFileSync(r3.path), small);
    } finally {
      fs.promises.open = origOpen;
      fs.rmSync(dir3, { recursive: true, force: true });
    }
  } finally { srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});
