// Weight conversion off the event loop: the tensors the GPU has no kernel for (Q4_1, Q5_0, Q5_K,
// Q6_K) are requantized to Q8 on the CPU at load (engine/gguf.js convertEntry). In JS that is slow:
// one ffn_down_exps of the 35B MoE (Q4_1, 160 MB) took 3-6.6 s on the RTX 5070 PC, every layer,
// and it ran on the event loop, so a gateway or a room node stopped answering its peers meanwhile
// (a Mac peer dropped out of an OpenClaw room during a 13 s stall). Here a pool of worker threads
// takes row slices of the tensor; each runs requantQ8Streaming, the inline path's own function, and
// Q8 blocks never span rows, so the bytes are the same. Everything else (Q4_0 / Q8_0 repacks, f32)
// stays inline: it is fast. If the pool can't start (a bundle without the worker file, say), the
// tensor converts inline as before.
//   G.convert = convertPool().convert   (engine/gguf.js ggufEntry calls it when set)
import os from "node:os";
import { convertEntry, ggmlTypeBytes, GGML_F32, GGML_F16, GGML_Q8_0, GGML_Q4_0, GGML_BF16 } from "../../engine/gguf.js";

const inline = (t) => t === GGML_Q8_0 || t === GGML_Q4_0 || t === GGML_F32 || t === GGML_F16 || t === GGML_BF16;

export function convertPool({ threads = Math.max(1, Math.min(8, (os.availableParallelism?.() ?? os.cpus().length) - 2)),
  minBytes = 8 * 2 ** 20, workerURL = new URL("./convert_worker.js", import.meta.url), log = () => {} } = {}) {
  let workers = null, starting = null, broken = false, closed = false, seq = 0;
  const waiting = new Map(), busy = new Map();
  const bump = (w, d) => {
    const n = (busy.get(w) || 0) + d;
    if (n > 0) { busy.set(w, n); if (n === d) w.ref(); }
    else { busy.delete(w); w.unref(); }
  };
  const rejectAll = (err) => { for (const p of waiting.values()) { bump(p.w, -1); p.reject(err); } waiting.clear(); };
  const terminateAll = (ws) => Promise.all((ws || []).map((w) => w.terminate().catch(() => {})));
  const failPool = (err) => {
    if (closed) return;
    broken = true;
    const ws = workers; workers = null;
    rejectAll(err);
    if (ws) terminateAll(ws);
  };
  async function start() {
    if (workers) return workers;
    if (starting) return starting;
    starting = (async () => {
      const { Worker } = await import("node:worker_threads");
      if (closed || broken) throw new Error("convertPool closed");
      const ws = [];
      try {
        for (let i = 0; i < threads; i++) {
          const w = new Worker(workerURL);
          w.unref();   // an idle pool never holds the process open
          w.on("message", (m) => { const p = waiting.get(m.id); if (!p) return; waiting.delete(m.id); bump(w, -1); m.error ? p.reject(new Error(m.error)) : p.resolve(m); });
          w.on("error", (e) => failPool(e));
          w.on("exit", (code) => { busy.delete(w); w.unref(); if (!closed && !broken) failPool(new Error(`worker exited with code ${code}`)); });
          ws.push(w);
        }
      } catch (e) {
        await terminateAll(ws);
        throw e;
      }
      if (closed || broken) {
        await terminateAll(ws);
        throw new Error("convertPool closed");
      }
      workers = ws;
      return ws;
    })();
    try { return await starting; } finally { starting = null; }
  }
  const run = (w, msg, transfer) => new Promise((resolve, reject) => {
    const id = ++seq;
    waiting.set(id, { w, resolve, reject });
    bump(w, 1);
    try { w.postMessage({ id, ...msg }, transfer); }
    catch (e) { waiting.delete(id); bump(w, -1); reject(e); }
  });
  async function requant(info, bytes) {
    const [rows, cols] = info.shape, rowBytes = ggmlTypeBytes(info.ggmlType, cols);
    const ws = await start();
    const per = Math.ceil(rows / ws.length);
    const parts = [];
    for (let r0 = 0, k = 0; r0 < rows; r0 += per, k++) {
      const rc = Math.min(per, rows - r0);
      const slice = bytes.slice(r0 * rowBytes, (r0 + rc) * rowBytes);   // a copy the worker owns
      parts.push(run(ws[k], { ggmlType: info.ggmlType, rows: rc, cols, bytes: slice.buffer }, [slice.buffer]).then((m) => ({ r0, rc, ...m })));
    }
    const n = rows * cols, qs = new Uint8Array(n), scales = new Uint32Array(Math.ceil(n / 32 / 2)), sc16 = new Uint16Array(scales.buffer);
    for (const p of await Promise.all(parts)) {
      qs.set(p.qs, p.r0 * cols);
      sc16.set(new Uint16Array(p.scales.buffer, 0, (p.rc * cols) / 32), (p.r0 * cols) / 32);
    }
    return { kind: "q8", qs, scales, shape: info.shape };
  }
  // Q4_0 / Q8_0 repack across the threads, for a tensor whose bytes are in shared memory (fastload.js): the result's
  // qs and scales are views of `out` ({ qs: SharedArrayBuffer, sc: SharedArrayBuffer }, at least n / 2 or n bytes and
  // two bytes a block), the same bytes convertEntry gives. -> the entry, or null when the pool can't (convert inline)
  async function repackShared(info, bytes, out) {
    const T = info.ggmlType, n = info.nElems ?? info.shape.reduce((a, b) => a * b, 1), nb = n / 32;
    const qsB = T === GGML_Q4_0 ? n / 2 : n, scWords = Math.ceil(nb / 2), srcNeed = nb * (T === GGML_Q4_0 ? 18 : 34);
    if (closed || broken || threads < 2 || (T !== GGML_Q4_0 && T !== GGML_Q8_0) || info.shape.length !== 2 || !(n > 0) || nb % 1
      || !(bytes?.buffer instanceof SharedArrayBuffer) || bytes.byteOffset !== 0 || bytes.byteLength < srcNeed
      || !(out?.qs instanceof SharedArrayBuffer) || !(out?.sc instanceof SharedArrayBuffer)
      || out.qs.byteLength < qsB || out.sc.byteLength < scWords * 4) return null;
    try {
      const ws = await start();
      const per = Math.ceil(nb / ws.length / 2) * 2;   // whole u32 words of scales per thread
      const jobs = [];
      for (let b0 = 0, k = 0; b0 < nb; b0 += per, k++)
        jobs.push(run(ws[k], { ggmlType: T, repack: { src: bytes.buffer, qs: out.qs, sc: out.sc, b0, b1: Math.min(nb, b0 + per) } }, []));
      await Promise.all(jobs);
    } catch (e) {
      if (!closed) { failPool(e); log(`weight conversion pool unavailable (${String(e?.message || e).split("\n")[0]}): converting on the main thread`); }
      return null;
    }
    return { kind: T === GGML_Q4_0 ? "q4" : "q8", qs: new Uint8Array(out.qs, 0, qsB), scales: new Uint32Array(out.sc, 0, scWords), shape: info.shape };
  }
  return {
    repackShared,
    get threads() { return threads; },
    // a tensor convert() requantizes (not Q4_0 / Q8_0 / floats): what fastload.js converts ahead on the threads
    requantizes: (info) => !inline(info.ggmlType) && info.shape.length === 2 && ggmlTypeBytes(info.ggmlType, info.shape[1]) >= 0,
    // (info, bytes) -> the entry convertEntry(info, bytes) returns
    // any: on the threads whatever the tensor's size (fastload.js converts ahead of the loader: off the event loop
    // even a 1 MB Q5_0 tensor's 45 ms is worth it)
    async convert(info, bytes, { any = false } = {}) {
      const T = info.ggmlType;
      if (closed || broken || info.shape.length !== 2 || inline(T) || (info.byteLength < minBytes && !any) || threads < 2 || ggmlTypeBytes(T, info.shape[1]) < 0) return convertEntry(info, bytes);
      try { return await requant(info, bytes); }
      catch (e) {
        if (!closed) { failPool(e); log(`weight conversion pool unavailable (${String(e?.message || e).split("\n")[0]}): converting on the main thread`); }
        return convertEntry(info, bytes);
      }
    },
    async close() {
      closed = true;
      rejectAll(new Error("convertPool closed"));
      if (starting) await starting.catch(() => {});
      const ws = workers || [];
      workers = null;
      await terminateAll(ws);
    },
  };
}
