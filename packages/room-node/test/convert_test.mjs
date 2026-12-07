// The room node's weight conversion pool (convert.js): a tensor requantized on worker threads, in row
// slices, is byte for byte what the inline conversion (engine/gguf.js convertEntry) makes.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { convertPool } from "../convert.js";
import { convertEntry, f32ToF16, GGML_Q4_1, GGML_Q4_0 } from "../../../engine/gguf.js";

function q41(rows, cols, seed = 7) {   // a Q4_1 tensor: per 32 values f16 d, f16 m, 16 bytes of nibbles
  const nb = (rows * cols) / 32, b = new Uint8Array(nb * 20), dv = new DataView(b.buffer);
  for (let i = 0; i < nb; i++) {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    dv.setUint16(i * 20, f32ToF16(((seed % 1000) + 1) / 50000), true);
    dv.setUint16(i * 20 + 2, f32ToF16(-((seed >> 10) % 1000) / 20000), true);
    for (let j = 0; j < 16; j++) { seed = (seed * 1103515245 + 12345) & 0x7fffffff; b[i * 20 + 4 + j] = seed & 0xff; }
  }
  return { info: { ggmlType: GGML_Q4_1, shape: [rows, cols], nElems: rows * cols, byteLength: b.byteLength }, bytes: b };
}

test("convertPool: worker-thread requant equals the inline conversion", async () => {
  const pool = convertPool({ threads: 3, minBytes: 0 });
  try {
    for (const [rows, cols] of [[7, 64], [301, 256]]) {   // rows that don't divide evenly over the workers
      const { info, bytes } = q41(rows, cols);
      const want = convertEntry(info, bytes), got = await pool.convert(info, bytes);
      assert.equal(got.kind, "q8");
      assert.deepEqual(got.shape, want.shape);
      assert.deepEqual(Buffer.from(got.qs), Buffer.from(want.qs));
      assert.deepEqual(Buffer.from(got.scales.buffer), Buffer.from(want.scales.buffer));
    }
    // Q4_0 is repacked inline (fast), not sent to the pool
    const info = { ggmlType: GGML_Q4_0, shape: [2, 32], nElems: 64, byteLength: 36 };
    const bytes = new Uint8Array(36).fill(3);
    assert.deepEqual(Buffer.from((await pool.convert(info, bytes)).qs), Buffer.from(convertEntry(info, bytes).qs));
  } finally { await pool.close(); }
});

test("convertPool: converts inline when the workers can't start", async () => {
  const logs = [];
  const pool = convertPool({ threads: 2, minBytes: 0, workerURL: new URL("./no_such_worker.js", import.meta.url), log: (m) => logs.push(m) });
  const { info, bytes } = q41(4, 64);
  const got = await pool.convert(info, bytes);
  assert.deepEqual(Buffer.from(got.qs), Buffer.from(convertEntry(info, bytes).qs));
  assert.match(logs.join("\n"), /converting on the main thread/);
  await pool.close();
});

test("convertPool: concurrent calls share one startup and close prevents worker respawn", { timeout: 5000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pooled-convert-"));
  const stamp = path.join(dir, "starts.txt");
  const realWorker = new URL("../convert_worker.js", import.meta.url).href;
  const wrapper = path.join(dir, "counting_worker.mjs");
  fs.writeFileSync(wrapper, `import { execFile } from "node:child_process";
import fs from "node:fs";\nfs.appendFileSync(${JSON.stringify(stamp)}, "1");\nawait import(${JSON.stringify(realWorker)});\n`);
  const pool = convertPool({ threads: 2, minBytes: 0, workerURL: pathToFileURL(wrapper) });
  try {
    const { info, bytes } = q41(8, 64);
    const want = convertEntry(info, bytes);
    const results = await Promise.all([
      pool.convert(info, bytes),
      pool.convert(info, bytes),
      pool.convert(info, bytes),
      pool.convert(info, bytes),
    ]);
    for (const got of results) {
      assert.deepEqual(Buffer.from(got.qs), Buffer.from(want.qs));
    }
    assert.equal(fs.readFileSync(stamp, "utf8").length, 2, "concurrent startup must spawn exactly `threads` workers");
    await pool.close();
    const afterClose = await pool.convert(info, bytes);
    assert.deepEqual(Buffer.from(afterClose.qs), Buffer.from(want.qs));
    const q4Sab = new SharedArrayBuffer(36);
    const q4Info = { ggmlType: GGML_Q4_0, shape: [2, 32], nElems: 64, byteLength: 36 };
    const afterRepack = await pool.repackShared(q4Info, new Uint8Array(q4Sab, 0, 36), {
      qs: new SharedArrayBuffer(32),
      sc: new SharedArrayBuffer(4),
    });
    assert.equal(afterRepack, null);
    assert.equal(fs.readFileSync(stamp, "utf8").length, 2, "calls after close() must not respawn workers");
  } finally {
    await pool.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("convertPool: close() settles in-flight jobs and unexpected worker exit does not hang", { timeout: 5000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pooled-convert-hang-"));
  const hangWorker = path.join(dir, "hang_worker.mjs");
  fs.writeFileSync(hangWorker, `import { parentPort } from "node:worker_threads";\nparentPort.on("message", () => {});\n`);
  const exitWorker = path.join(dir, "exit_worker.mjs");
  fs.writeFileSync(exitWorker, `import { parentPort } from "node:worker_threads";\nparentPort.on("message", () => process.exit(1));\n`);
  try {
    const { info, bytes } = q41(4, 64);
    const want = convertEntry(info, bytes);

    const pHang = convertPool({ threads: 2, minBytes: 0, workerURL: pathToFileURL(hangWorker) });
    const inflight = pHang.convert(info, bytes);
    await new Promise((r) => setTimeout(r, 30));
    await pHang.close();
    const gotClose = await inflight;
    assert.deepEqual(Buffer.from(gotClose.qs), Buffer.from(want.qs), "in-flight convert falls back inline on close()");

    const pExit = convertPool({ threads: 2, minBytes: 0, workerURL: pathToFileURL(exitWorker) });
    const gotExit = await pExit.convert(info, bytes);
    assert.deepEqual(Buffer.from(gotExit.qs), Buffer.from(want.qs), "unexpected worker exit falls back inline instead of hanging");
    await pExit.close();
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("convertPool: undersized repackShared output returns null without breaking the pool", { timeout: 5000 }, async () => {
  const pool = convertPool({ threads: 2, minBytes: 0 });
  try {
    const q4Info = { ggmlType: GGML_Q4_0, shape: [4, 32], nElems: 128, byteLength: 72 };
    const srcSab = new SharedArrayBuffer(72);
    const srcBytes = new Uint8Array(srcSab, 0, 72).fill(5);
    const bad = await pool.repackShared(q4Info, srcBytes, {
      qs: new SharedArrayBuffer(4),
      sc: new SharedArrayBuffer(4),
    });
    assert.equal(bad, null);
    const good = await pool.repackShared(q4Info, srcBytes, {
      qs: new SharedArrayBuffer(64),
      sc: new SharedArrayBuffer(8),
    });
    assert.ok(good, "pool must remain usable after rejecting an undersized output buffer");
    assert.deepEqual(Buffer.from(good.qs), Buffer.from(convertEntry(q4Info, srcBytes).qs));
  } finally {
    await pool.close();
  }
});

test("convertPool: in-flight jobs keep the event loop alive and an idle pool lets the process exit", { timeout: 10000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pooled-convert-ref-"));
  const convURL = new URL("../convert.js", import.meta.url).href;
  const ggufURL = new URL("../../../engine/gguf.js", import.meta.url).href;
  const runNode = (script) => new Promise((resolve, reject) => {
    execFile(process.execPath, [script], { timeout: 5000 }, (err, stdout, stderr) => {
      if (err) reject(Object.assign(err, { stdout, stderr }));
      else resolve({ stdout, stderr });
    });
  });
  try {
    const slowExitWorker = path.join(dir, "slow_exit_worker.mjs");
    fs.writeFileSync(slowExitWorker, `import { parentPort } from "node:worker_threads";\nparentPort.on("message", () => setTimeout(() => process.exit(1), 60));\n`);
    const inflightScript = path.join(dir, "inflight.mjs");
    fs.writeFileSync(inflightScript, [
      `import { convertPool } from ${JSON.stringify(convURL)};`,
      `import { GGML_Q4_1 } from ${JSON.stringify(ggufURL)};`,
      `const pool = convertPool({ threads: 2, minBytes: 0, workerURL: new URL(${JSON.stringify(pathToFileURL(slowExitWorker).href)}) });`,
      `const info = { ggmlType: GGML_Q4_1, shape: [4, 64], nElems: 256, byteLength: 160 };`,
      `const got = await pool.convert(info, new Uint8Array(160));`,
      `console.log("INFLIGHT_OK:" + got.kind);`,
    ].join("\n"));
    const r1 = await runNode(inflightScript);
    assert.match(r1.stdout, /INFLIGHT_OK:q8/);

    const idleScript = path.join(dir, "idle.mjs");
    fs.writeFileSync(idleScript, [
      `import { convertPool } from ${JSON.stringify(convURL)};`,
      `import { GGML_Q4_1 } from ${JSON.stringify(ggufURL)};`,
      `const pool = convertPool({ threads: 2, minBytes: 0 });`,
      `const info = { ggmlType: GGML_Q4_1, shape: [4, 64], nElems: 256, byteLength: 160 };`,
      `const got = await pool.convert(info, new Uint8Array(160));`,
      `console.log("IDLE_OK:" + got.kind);`,
    ].join("\n"));
    const r2 = await runNode(idleScript);
    assert.match(r2.stdout, /IDLE_OK:q8/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
