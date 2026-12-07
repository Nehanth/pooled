import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  setStateDir,
  roomFile,
  readJson,
  writeJson,
  loadRoomState,
  saveJoinState,
  joinState,
} from "../src/state.js";
import { fixedPart, replayBody, remember, prewarm, prewarmFile } from "../src/prewarm.js";

const makeTmp = (prefix) => fs.mkdtempSync(path.join(os.tmpdir(), `pooled-state-prewarm-${prefix}-`));

test("state: readJson/loadRoomState/joinState reject arrays, primitives, and prototype keys", () => {
  const dir = makeTmp("arrays");
  try {
    setStateDir(dir);
    const rf = roomFile();
    fs.mkdirSync(path.dirname(rf), { recursive: true });

    // Top-level JSON array must be rejected by readJson and normalized by loadRoomState.
    fs.writeFileSync(rf, "[1, 2, 3]\n");
    assert.equal(readJson(rf), null);
    assert.deepEqual(loadRoomState(), { host: null, join: {} });

    // Corrupt array join map or primitive host must not swallow saved join state.
    fs.writeFileSync(rf, JSON.stringify({ host: ["bad"], join: ["bad"] }) + "\n");
    assert.deepEqual(loadRoomState(), { host: null, join: {} });
    assert.equal(saveJoinState("ABC123", { key: "secretkey1234567890123" }), true);
    assert.equal(joinState("ABC123").key, "secretkey1234567890123");

    // Prototype property names and corrupt sibling entries must not leak or throw.
    assert.deepEqual(joinState("toString"), {});
    fs.writeFileSync(
      rf,
      JSON.stringify({ host: null, join: { BAD1: null, BAD2: "oops", GOOD: { key: "k", at: "2026-01-01T00:00:00.000Z" } } }) + "\n"
    );
    assert.deepEqual(joinState("BAD1"), {});
    assert.deepEqual(joinState("BAD2"), {});
    assert.equal(saveJoinState("BAD2", { key: "fixed" }), true);
    assert.equal(joinState("BAD2").key, "fixed");
    assert.equal(saveJoinState("GOOD", null), false);
  } finally {
    setStateDir(null);
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("state: writeJson cleans up its temp file if rename fails", () => {
  const dir = makeTmp("write-err");
  try {
    // Point target at an existing directory so renameSync fails with EISDIR/EEXIST/ENOTEMPTY.
    const targetDir = path.join(dir, "blocked.json");
    fs.mkdirSync(path.join(targetDir, "nested"), { recursive: true });
    assert.throws(() => writeJson(targetDir, { ok: true }));
    const leftover = fs.readdirSync(dir).filter((name) => name.endsWith(".tmp"));
    assert.deepEqual(leftover, []);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("prewarm: remember retries after write failure and writes when state dir changes", () => {
  const d1 = makeTmp("pw1");
  const d2 = makeTmp("pw2");
  try {
    const body = {
      api: 2,
      system: "You are OpenClaw.",
      messages: [{ role: "user", text: "hi" }],
      tools: [{ name: "read" }],
      params: { toolChoice: "auto" },
    };

    // Block prewarm.json in d1 with a non-empty directory so the first write fails.
    setStateDir(d1);
    const blocked = prewarmFile();
    fs.mkdirSync(path.join(blocked, "keep"), { recursive: true });
    assert.equal(remember(body, "qwen3-1.7b"), false);

    // Once unblocked, the same body+model must NOT be suppressed by a poisoned cache.
    fs.rmSync(blocked, { recursive: true, force: true });
    assert.equal(remember(body, "qwen3-1.7b"), true);
    assert.ok(fs.existsSync(blocked));
    assert.equal(remember(body, "qwen3-1.7b"), false);

    // Switching state dir must still write prewarm.json in the new directory.
    setStateDir(d2);
    assert.equal(remember(body, "qwen3-1.7b"), true);
    assert.ok(fs.existsSync(prewarmFile()));
  } finally {
    setStateDir(null);
    fs.rmSync(d1, { recursive: true, force: true });
    fs.rmSync(d2, { recursive: true, force: true });
  }
});

test("prewarm: fixedPart/replayBody reject non-object params & non-array tools, and prewarm handles ai-gendone err", async () => {
  const f = fixedPart({ api: 2, system: "sys", tools: "not-an-array", params: "bad" });
  assert.deepEqual(f, { api: 2, system: "sys", params: {} });

  assert.equal(replayBody({ body: { system: 123 } }), null);
  const rb = replayBody({ body: { api: 2, system: "sys", params: ["bad"] } });
  assert.deepEqual(rb.params, { maxTokens: 1, temperature: 0, client: "OpenClaw (warm-up)" });

  const dir = makeTmp("pw-err");
  try {
    setStateDir(dir);
    const file = prewarmFile();
    writeJson(file, { body: { api: 2, system: "sys", params: {} } });
    const logs = [];
    const r = {
      node: {
        request: (_b, h, { rid }) => {
          setTimeout(() => {
            h({ t: "ai-genstart", rid, promptTokens: 0 });
            h({ t: "ai-gendone", rid, err: "context too large" });
          }, 5);
        },
      },
    };
    const res = await prewarm(r, { log: (m) => logs.push(m), file });
    assert.equal(res, null);
    assert.match(logs[0] || "", /warm-up skipped: context too large/);
  } finally {
    setStateDir(null);
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
