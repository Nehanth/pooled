// No GPU, no network, no OpenClaw install: the plugin's request conversion, its StreamFn against a
// scripted room (in process and over a bridge), and onboarding's config.
//   node --test packages/openclaw/test/*_test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { toRequest, toAsk, toolSchema, MAX_TOKENS } from "../src/convert.js";
import { createPooledStream, busyMessage, isSetupCheck } from "../src/stream.js";
import { roomSettings, keyOf, modelInfo, MODEL_CHOICES, roomLink } from "../src/pool.js";
import { providerConfig, applyToConfig, setupFromEnv, modelRef, PROVIDER, newCode } from "../src/setup.js";
import { validateApiAsk, apiPrompt2, TurnCache, EncodeCache } from "../../../room/api.js";
import { templateProfile } from "../../../room/conversation.js";
import { makeTokenizer } from "../../../engine/tokenizer.js";
import { setStateDir, stateDir } from "../src/state.js";

const state = fs.mkdtempSync(path.join(os.tmpdir(), "pooled-oc-test-"));
test.after(() => fs.rmSync(state, { recursive: true, force: true }));

const FX = JSON.parse(fs.readFileSync(new URL("fixtures/openclaw-tools.json", import.meta.url), "utf8"));
const HOST2 = { api: 2, ctx: 65536 };
const TOOLS = [{ name: "read", description: "Read a file", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } }];

// ---------------- convert ----------------
test("convert: a plain chat is a v1 ask; the system prompt, text parts and images are carried", () => {
  const { v2, body, req } = toAsk({ systemPrompt: "Be brief.", messages: [{ role: "user", content: [{ type: "text", text: "Hi " }, { type: "image", data: "x" }] }] },
    { maxTokens: 100000, temperature: 0 }, { maxTokens: 4096 }, { hostMeta: HOST2 });
  assert.equal(v2, false);
  assert.equal(body.system, "Be brief.");
  assert.match(body.messages[0].text, /^Hi \[image omitted/);
  assert.equal(body.params.maxTokens, MAX_TOKENS, "capped");
  assert.equal(body.params.client, "OpenClaw");
  assert.equal(req.temperature, 0);
});

test("convert: a tool turn is a v2 ask; calls, results (in call order), reasoning and errors map over", () => {
  const ctx = {
    systemPrompt: "sys",
    tools: TOOLS,
    messages: [
      { role: "user", content: "Read a.txt and b.txt" },
      { role: "assistant", stopReason: "toolUse", content: [{ type: "thinking", thinking: "two reads" }, { type: "toolCall", id: "t1", name: "read", arguments: { path: "a.txt" } }, { type: "toolCall", id: "t2", name: "read", arguments: { path: "b.txt" } }] },
      { role: "toolResult", toolCallId: "t2", content: [{ type: "text", text: "B" }], isError: true },
      { role: "toolResult", toolCallId: "t1", content: [{ type: "text", text: "A" }] },
    ],
  };
  const { v2, body } = toAsk(ctx, { reasoning: "high" }, { reasoning: true }, { hostMeta: HOST2 });
  assert.equal(v2, true);
  assert.equal(body.api, 2);
  assert.deepEqual(body.messages[1], { role: "assistant", text: "", calls: [{ name: "read", args: { path: "a.txt" } }, { name: "read", args: { path: "b.txt" } }], reasoning: "two reads" });
  assert.deepEqual(body.messages.slice(2), [{ role: "tool", text: "A" }, { role: "tool", text: "Error: B" }], "results sorted into call order");
  assert.equal(body.params.thinking, true);
  assert.equal(body.params.toolChoice, "auto");
  // a model without reasoning never thinks
  assert.equal(toAsk(ctx, { reasoning: "high" }, { reasoning: false }, { hostMeta: HOST2 }).body.params.thinking, false);
});

test("convert: a failed turn is dropped, a conversation ending on the assistant gets a Continue, bad schemas go free", () => {
  const r = toRequest({ messages: [{ role: "user", content: "q" }, { role: "assistant", stopReason: "error", content: [] }, { role: "assistant", content: [{ type: "text", text: "partial" }] }] });
  assert.deepEqual(r.messages.map((m) => m.role), ["user", "assistant", "user"]);
  assert.equal(r.messages.at(-1).text, "Continue.");
  const logs = [];
  assert.deepEqual(toolSchema({ name: "x", parameters: { type: "object", properties: { a: { $ref: "#/nowhere" } } } }, (m) => logs.push(m)), { type: "object" });
  assert.match(logs[0], /arguments unconstrained/);
  assert.deepEqual(toolSchema({ name: "y" }), { type: "object", properties: {} });
});

test("convert: an older host (v1 only) refuses tools before anything is sent", () => {
  assert.throws(() => toAsk({ tools: TOOLS, messages: [{ role: "user", content: "q" }] }, {}, {}, { hostMeta: { api: 1 } }), /older Pooled/);
  // a plain chat still works with it
  assert.equal(toAsk({ messages: [{ role: "user", content: "q" }] }, {}, {}, { hostMeta: { api: 1 } }).v2, false);
});

// the host's side of the same request: OpenClaw's real tools compile, render and fit (offline)
function qwenByteTok() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const vocab = {};
  cs.forEach((c, i) => { vocab[String.fromCharCode(c)] = i; });
  const added = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<think>", "</think>", "<tool_response>", "</tool_response>"].map((content, k) => ({ id: 256 + k, content, special: true }));
  return makeTokenizer({ model: { vocab, merges: [] }, added_tokens: added });
}
test("offline: OpenClaw's 11 real tools pass the host's checks and render for Qwen3 and the MoE's template", () => {
  const ctx = { systemPrompt: FX.systemPrompt, tools: FX.tools, messages: [{ role: "user", content: "What is the secret word in notes.txt?" }] };
  const { body } = toAsk(ctx, { maxTokens: 4096 }, { maxTokens: 4096 }, { hostMeta: HOST2 });
  assert.equal(body.tools.length, 11);
  const tok = qwenByteTok();
  for (const tpl of ["qwen3-1.7b", "qwen3.6-35b-moe"]) {
    const profile = templateProfile(fs.readFileSync(new URL(`../../../tests/fixtures/api/templates/${tpl}.jinja`, import.meta.url), "utf8"), tok);
    const v = validateApiAsk({ rid: "oc1", ...body }, { profile });
    assert.ok(!v.err, `${tpl}: ${v.err}`);
    const p = apiPrompt2(tok, v.req, 1 << 20, { profile, cache: new TurnCache(), encoder: new EncodeCache(), model: tpl });
    assert.ok(!p.err, p.err);
    const text = tok.decode(p.ids);
    for (const t of FX.tools) assert.ok(text.includes(t.name), `${tpl}: tool ${t.name} rendered`);
    assert.ok(text.includes("notes.txt"));
    // too small a context: refused as ctx, never trimmed
    const small = apiPrompt2(tok, v.req, 2048, { profile, cache: new TurnCache(), encoder: new EncodeCache(), model: tpl });
    assert.equal(small.code, "ctx");
  }
});

// ---------------- the StreamFn ----------------
// OpenClaw's event stream, as far as the plugin uses it
function fakeSdk() {
  return {
    createEmptyTransportUsage: () => ({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 }),
    createAssistantMessageEventStream() {
      const evs = [], wake = []; let final = null, done = false;
      return {
        push(e) { evs.push(e); wake.splice(0).forEach((f) => f()); },
        end(m) { final = m; done = true; wake.splice(0).forEach((f) => f()); },
        async result() { while (!done) await new Promise((r) => wake.push(r)); return final; },
        async *[Symbol.asyncIterator]() { let i = 0; for (;;) { while (i < evs.length) yield evs[i++]; if (done) return; await new Promise((r) => wake.push(r)); } },
      };
    },
    failTransportStream({ stream, output, error }) { output.stopReason = "error"; output.errorMessage = error.message; stream.push({ type: "error", reason: "error", error: output }); stream.end(output); },
  };
}
// a room whose host answers from a script: [ai-* messages] per ask
function scriptedRoom({ hosting = true, hostMeta = HOST2, script }) {
  const asks = [];
  const handler = (rid, body, h) => {
    asks.push(body);
    const msgs = script[asks.length - 1] || [];
    setTimeout(() => { for (const m of msgs) h({ rid, ...m }); }, 0);
    return { stop() {} };
  };
  const node = { hosting: () => hosting, hostMeta, admission: "in", ai: { online: true, degraded: false }, log() {}, request: (body, h, { rid }) => handler(rid, body, h), status: () => ({ devices: [] }) };
  const bridge = { ready: true, kicked: null, hostMeta, ask: (rid, body, h) => { handler(rid, body, h); return true; }, stop() {} };
  return { node, bridge, asks };
}
// Restore the room and state directory at the end of the current test, even after an assertion fails.
const ROOM = Symbol.for("pooled.openclaw.room");
function isolateRoom() {
  const previous = globalThis[ROOM];
  const dir = stateDir({ OPENCLAW_STATE_DIR: state });   // state if no explicit directory was set
  test.after(() => {
    if (previous === undefined) delete globalThis[ROOM];
    else globalThis[ROOM] = previous;
    setStateDir(dir === state ? null : dir);
  });
  setStateDir(state);
  delete globalThis[ROOM];
}
function install(room, cfg) {
  isolateRoom();
  const s = roomSettings(cfg, {});
  globalThis[ROOM] = { key: keyOf(s), s, ready: Promise.resolve({ s, node: room.node, bridge: room.bridge, code: "TEST", link: "https://pooled.run/r/TEST", P: {} }) };
  return createPooledStream({ getPluginConfig: () => cfg, sdk: fakeSdk() });
}
const MODEL = { id: "qwen3-1.7b", provider: "pooled", api: "openai-completions", maxTokens: 4096, reasoning: false };
// StreamFn reads the room key and onboarding settings synchronously. Match install()'s empty
// environment without hiding other settings or keeping any overrides removed across an await.
const roomEnv = ["MODE", "CODE", "LINK", "KEY", "MODEL", "MODELS", "PLEDGE_GB", "SIGNAL",
  "CTX", "ALLOW_API", "ASK", "NAME", "MIN_DEVICES"].map((k) => "POOLED_" + k);
async function run(fn, context) {
  const saved = {};
  let st;
  try {
    for (const k of roomEnv) if (process.env[k] !== undefined) {
      saved[k] = process.env[k];
      delete process.env[k];
    }
    st = fn(MODEL, context, { maxTokens: 512 });
  } finally { Object.assign(process.env, saved); }
  const types = []; for await (const ev of st) types.push(ev.type);
  const msg = await st.result();
  return { types, msg };
}
const CALL_TURN = [{ t: "ai-genstart", api: 2, promptTokens: 123 }, { t: "ai-call", i: 0, name: "read" }, { t: "ai-call", i: 0, a: "{\"path\":" }, { t: "ai-call", i: 0, a: "\"notes.txt\"}" }, { t: "ai-call", i: 0, end: 1 },
  { t: "ai-gendone", api: 2, reason: "stop", usage: { in: 123, out: 20 }, reused: 100, calls: [{ name: "read", args: "{\"path\":\"notes.txt\"}" }], stats: "20 tok" }];
const TEXT_TURN = [{ t: "ai-genstart", api: 2, promptTokens: 160 }, { t: "ai-token", text: "The secret " }, { t: "ai-token", text: "word is PELICAN-42." }, { t: "ai-gendone", api: 2, reason: "stop", usage: { in: 160, out: 9 }, reused: 150, calls: [] }];

for (const hosting of [true, false]) {
  test(`stream (${hosting ? "this device hosts" : "through the bridge"}): a tool call, its result, then text; refusals in the chat`, async () => {
    const room = scriptedRoom({ hosting, script: [CALL_TURN, TEXT_TURN, [{ t: "ai-busy", code: "ctx", why: "too long", n: 20000, max: 16352 }]] });
    const fn = install(room, { mode: hosting ? "host" : "join", code: "TEST", model: "qwen3-1.7b" });
    const c1 = { systemPrompt: "You are helpful.", messages: [{ role: "user", content: "What is the secret word in notes.txt?", timestamp: 1 }], tools: TOOLS };
    const r1 = await run(fn, c1);
    assert.equal(r1.msg.stopReason, "toolUse", r1.msg.errorMessage);
    const call = r1.msg.content.find((c) => c.type === "toolCall");
    assert.deepEqual(call.arguments, { path: "notes.txt" });
    assert.match(call.id, /^call_[A-Za-z0-9]{24}$/);
    assert.deepEqual(r1.types, ["start", "toolcall_start", "toolcall_delta", "toolcall_delta", "toolcall_end", "done"]);
    assert.deepEqual([r1.msg.usage.input, r1.msg.usage.cacheRead, r1.msg.usage.output], [23, 100, 20]);
    const c2 = { ...c1, messages: [...c1.messages, { role: "assistant", content: r1.msg.content, stopReason: "toolUse" },
      { role: "toolResult", toolCallId: call.id, toolName: "read", content: [{ type: "text", text: "The secret word is PELICAN-42." }], isError: false, timestamp: 2 }] };
    const r2 = await run(fn, c2);
    assert.equal(r2.msg.stopReason, "stop");
    assert.equal(r2.msg.content[0].text, "The secret word is PELICAN-42.");
    assert.deepEqual(room.asks[1].messages.slice(1), [{ role: "assistant", text: "", calls: [{ name: "read", args: { path: "notes.txt" } }] }, { role: "tool", text: "The secret word is PELICAN-42." }]);
    const r3 = await run(fn, c1);
    assert.equal(r3.msg.stopReason, "error");
    assert.match(r3.msg.errorMessage, /^Pooled: context length exceeded: the conversation is 20000 tokens; .*16352/);
  });
}

test("stream: a call the request did not allow, or broken arguments, end the answer as an error (the host is untrusted)", async () => {
  const bad = [{ t: "ai-genstart", api: 2, promptTokens: 5 }, { t: "ai-call", i: 0, name: "rm_rf" }];
  const broken = [{ t: "ai-genstart", api: 2, promptTokens: 5 }, { t: "ai-call", i: 0, name: "read" }, { t: "ai-call", i: 0, a: "{\"path\":" }, { t: "ai-call", i: 0, end: 1 }];
  const room = scriptedRoom({ script: [bad, broken] });
  const fn = install(room, { mode: "host", code: "TEST", model: "qwen3-1.7b" });
  const c = { messages: [{ role: "user", content: "hi" }], tools: TOOLS };
  const a = await run(fn, c);
  assert.equal(a.msg.stopReason, "error"); assert.match(a.msg.errorMessage, /not a tool this request allows/);
  const b = await run(fn, c);
  assert.equal(b.msg.stopReason, "error"); assert.match(b.msg.errorMessage, /not a JSON object/);
});

test("stream: unstreamed final calls in ai-gendone are emitted and added to message.content", async () => {
  const unstreamed = [
    { t: "ai-genstart", api: 2, promptTokens: 40 },
    { t: "ai-token", text: "Checking." },
    { t: "ai-gendone", api: 2, reason: "stop", usage: { in: 40, out: 8 }, reused: 0, calls: [{ name: "read", args: '{"path":"notes.txt"}' }] },
  ];
  const room = scriptedRoom({ script: [unstreamed] });
  const fn = install(room, { mode: "host", code: "TEST", model: "qwen3-1.7b" });
  const r = await run(fn, { messages: [{ role: "user", content: "read notes.txt" }], tools: TOOLS });
  assert.equal(r.msg.stopReason, "toolUse");
  assert.deepEqual(r.types, ["start", "text_start", "text_delta", "text_end", "toolcall_start", "toolcall_delta", "toolcall_end", "done"]);
  assert.equal(r.msg.content.length, 2);
  assert.deepEqual(r.msg.content[0], { type: "text", text: "Checking." });
  assert.equal(r.msg.content[1].type, "toolCall");
  assert.equal(r.msg.content[1].name, "read");
  assert.deepEqual(r.msg.content[1].arguments, { path: "notes.txt" });
  assert.match(r.msg.content[1].id, /^call_[A-Za-z0-9]{24}$/);
});

test("stream: a tool call cut off at max_tokens is dropped from message.content and not replayed", async () => {
  const cut = [
    { t: "ai-genstart", api: 2, promptTokens: 40 },
    { t: "ai-token", text: "Let me check." },
    { t: "ai-call", i: 0, name: "read" },
    { t: "ai-call", i: 0, a: '{"path":"no' },
    { t: "ai-gendone", api: 2, reason: "max", usage: { in: 40, out: 12 }, reused: 0, calls: [], open: { i: 0, name: "read" } },
  ];
  const room = scriptedRoom({ script: [cut] });
  const fn = install(room, { mode: "host", code: "TEST", model: "qwen3-1.7b" });
  const r = await run(fn, { messages: [{ role: "user", content: "read notes.txt" }], tools: TOOLS });
  assert.equal(r.msg.stopReason, "length");
  assert.deepEqual(r.msg.content, [{ type: "text", text: "Let me check." }]);
  const replay = toRequest({ messages: [{ role: "user", content: "read notes.txt" }, { role: "assistant", content: r.msg.content, stopReason: r.msg.stopReason }, { role: "user", content: "continue" }], tools: TOOLS });
  assert.equal(replay.messages[1].calls, undefined);
});

test("stream: final calls reconcile by id so a different tool in ai-gendone replaces a streamed call", async () => {
  const twoTools = [...TOOLS, { name: "write", description: "Write a file", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } }];
  const replaced = [
    { t: "ai-genstart", api: 2, promptTokens: 40 },
    { t: "ai-call", i: 0, name: "read" },
    { t: "ai-call", i: 0, a: '{"path":"old.txt"}' },
    { t: "ai-call", i: 0, end: 1 },
    { t: "ai-gendone", api: 2, reason: "stop", usage: { in: 40, out: 10 }, reused: 0, calls: [{ name: "write", args: '{"path":"new.txt"}' }] },
  ];
  const room = scriptedRoom({ script: [replaced] });
  const fn = install(room, { mode: "host", code: "TEST", model: "qwen3-1.7b" });
  const r = await run(fn, { messages: [{ role: "user", content: "update file" }], tools: twoTools });
  assert.equal(r.msg.stopReason, "toolUse");
  assert.equal(r.msg.content.length, 1);
  assert.equal(r.msg.content[0].type, "toolCall");
  assert.equal(r.msg.content[0].name, "write");
  assert.deepEqual(r.msg.content[0].arguments, { path: "new.txt" });
});

test("stream: an older host gets no tools; the chat says why", async () => {
  const room = scriptedRoom({ hostMeta: { api: 1 }, script: [] });
  const fn = install(room, { mode: "join", code: "TEST", model: "qwen3-1.7b" });
  const r = await run(fn, { messages: [{ role: "user", content: "hi" }], tools: TOOLS });
  assert.equal(r.msg.stopReason, "stop");
  assert.match(r.msg.content[0].text, /^\*\*Pooled\*\* · `TEST` · the host runs an older Pooled\n\n.*older Pooled/);
  assert.equal(room.asks.length, 0);
});

test("stream: OpenClaw's setup check (onboard's live completion) is answered at once, without opening the room", async () => {
  const CHECK = "Reply with the single word OK. Do not use tools.";
  isolateRoom();   // no room in this process: the check must not open one
  for (const [cfg, re] of [
    [{ mode: "host", code: "ZBBDY4", model: "qwen3-1.7b", minDevices: 2 }, /^OK\. Pooled room ZBB-DY4 \(Qwen3 1\.7B\) opens when OpenClaw's gateway starts and answers once 2 devices are in: .*\/pooled link/],
    [{ mode: "host", code: "ZBBDY4", model: "qwen3-1.7b", minDevices: 1 }, /answers once the model is loaded/],
    [{ mode: "join", code: "ZBBDY4" }, /^OK\. This device joins Pooled room ZBB-DY4 when OpenClaw's gateway starts/],
  ]) {
    const fn = createPooledStream({ getPluginConfig: () => cfg, sdk: fakeSdk() });
    for (const content of [CHECK, [{ type: "text", text: CHECK }]]) {
      const t0 = Date.now();
      const r = await run(fn, { messages: [{ role: "user", content, timestamp: 1 }], tools: [] });
      assert.ok(Date.now() - t0 < 1000);
      assert.equal(r.msg.stopReason, "stop");
      assert.deepEqual(r.types, ["start", "text_start", "text_delta", "text_end", "done"]);
      assert.match(r.msg.content[0].text, re);
      assert.ok(!r.msg.content[0].text.includes("#k="), "no invite key in the answer");
    }
  }
  assert.equal(globalThis[ROOM], undefined, "no room opened");
  // a real chat turn is not the check: tools, more messages, other words
  assert.ok(isSetupCheck({ messages: [{ role: "user", content: CHECK }] }));
  assert.ok(!isSetupCheck({ messages: [{ role: "user", content: CHECK }], tools: TOOLS }));
  assert.ok(!isSetupCheck({ messages: [{ role: "assistant", content: "hi" }, { role: "user", content: CHECK }] }));
  assert.ok(!isSetupCheck({ messages: [{ role: "user", content: "Reply with the single word OK. Do not use tools. Then list my files." }] }));
});

test("stream: the room's own conditions (queue full, loading, ...) come back as visible text, dropped on replay", async () => {
  // OpenClaw hides a provider's error text and resubmits an empty error turn 3 times: a notice is a turn
  const room = scriptedRoom({ script: [[{ t: "ai-busy", code: "queue" }], TEXT_TURN] });
  const fn = install(room, { mode: "host", code: "TEST", model: "qwen3-1.7b" });
  const c1 = { messages: [{ role: "user", content: "hi", timestamp: 1 }] };
  const r1 = await run(fn, c1);
  assert.equal(r1.msg.stopReason, "stop");
  assert.match(r1.msg.content[0].text, /^\*\*Pooled\*\* · `TEST` · the room is busy\n\nRoom TEST's queue is full\. Try again/);
  assert.deepEqual(r1.types, ["start", "text_start", "text_delta", "text_end", "done"]);
  const c2 = { messages: [...c1.messages, { role: "assistant", content: r1.msg.content, stopReason: "stop" }, { role: "user", content: "hi again", timestamp: 2 }] };
  await run(fn, c2);
  assert.deepEqual(room.asks[1].messages.map((m) => m.role), ["user"]);   // the two user turns merge; the notice is gone
  // a 0.2.x notice still in a conversation's history is dropped too
  const old = { messages: [{ role: "user", content: "hi" }, { role: "assistant", content: [{ type: "text", text: "⚠️ Pooled: Pooled room TEST's queue is full" }], stopReason: "stop" }, { role: "user", content: "again" }] };
  assert.deepEqual(toRequest(old).messages.map((m) => m.role), ["user", "user"]);
});

test("busyMessage: every refusal reads as a sentence with the room code", () => {
  const r = { code: "K7QX", link: "https://pooled.run/r/K7QX" };
  for (const code of ["ctx", "loading", "degraded", "off", "queue", "gone", "other"]) assert.match(busyMessage({ code, n: 1, max: 2, err: "x" }, r), /K7QX/);
});

// ---------------- settings and onboarding ----------------
test("settings: plugin config, overridden by POOLED_* env; codes and links as pasted", () => {
  const s = roomSettings({ mode: "host", code: "4tk-g9p", model: "qwen3.6-35b-moe", pledgeGB: 12 }, { POOLED_PLEDGE_GB: "20" });
  assert.deepEqual([s.mode, s.code, s.model, s.pledgeGB, s.minDevices, s.waitSeconds, s.ask, s.pull, s.prewarm], ["host", "4TKG9P", "qwen3.6-35b-moe", 20, 1, 120, true, true, true]);
  assert.equal(roomSettings({}, {}).mode, null);
  assert.equal(roomSettings({}, {}).modelDir, path.join(os.homedir(), ".pooled", "models"), "the cache pooled pull fills");
  assert.equal(roomSettings({ modelDir: "/m" }, {}).modelDir, "/m");
  assert.equal(roomSettings({ ask: false, pull: false }, {}).ask, false);
  const key = "abcdefghijklmnopqrstuv";
  const j = roomSettings({ mode: "join" }, { POOLED_LINK: `https://pooled.run/r/4TKG9P#k=${key}` });
  assert.deepEqual([j.code, j.key], ["4TKG9P", key]);
  assert.match(roomSettings({}, {}).name, / \(OpenClaw\)$/);
});

test("links: /r/<CODE> with the invite key in the fragment (never the old /room/ path)", () => {
  const key = "abcdefghijklmnopqrstuv";
  assert.equal(roomLink("4TKG9P"), "https://pooled.run/r/4TKG9P");
  assert.equal(roomLink("4TKG9P", { key }), `https://pooled.run/r/4TKG9P#k=${key}`);
  assert.equal(roomLink("ABCD", { signal: "127.0.0.1:9000" }), "https://pooled.run/r/ABCD?signal=127.0.0.1%3A9000");
  assert.equal(roomLink("4TKG9P", { key: "short" }), "https://pooled.run/r/4TKG9P", "not a key: no fragment");
});

test("models: onboarding offers the room's models with their largest context (the MoE: 128k) and what they need", () => {
  assert.deepEqual(MODEL_CHOICES, ["qwen3-1.7b", "qwen3.8-27b", "qwen3.6-35b-moe"]);
  const moe = modelInfo("qwen3.6-35b-moe");
  assert.equal(moe.name, "Qwen3.6 35B MoE"); assert.equal(moe.ctx, 131072);
  assert.ok(moe.needGB > 20 && moe.needGB < 30, `${moe.needGB}`);
  assert.equal(moe.fileBytes, 20836243072);
  assert.equal(modelInfo("qwen3-1.7b").ctx, 16384);
  assert.equal(modelInfo("qwen3-1.7b", 4000).ctx < 16384, true, "an asked context is clamped by room/models.js");
});

test("onboarding: a host config puts one model in the catalog, turns the plugin on and makes it the default", () => {
  const s = { mode: "host", code: "4TKG9P", model: "qwen3.6-35b-moe", pledgeGB: 12, minDevices: 2 };
  const pc = providerConfig(s);
  assert.equal(pc.models.length, 1);
  assert.deepEqual([pc.models[0].id, pc.models[0].contextWindow, pc.models[0].reasoning, pc.authHeader], ["qwen3.6-35b-moe", 131072, true, false]);
  assert.equal(pc.models[0].name, "Qwen3.6 35B MoE · Pooled room 4TK-G9P");
  assert.equal(providerConfig({ ...s, ctx: 20000 }).models[0].contextWindow, 19968);
  const cfg = applyToConfig({ agents: { defaults: { model: { primary: "openai/gpt" } } } }, s);
  assert.equal(cfg.agents.defaults.model.primary, "pooled/qwen3.6-35b-moe");
  assert.deepEqual(cfg.plugins.entries[PROVIDER], { enabled: true, config: { mode: "host", code: "4TKG9P", model: "qwen3.6-35b-moe", pledgeGB: 12, minDevices: 2 } });
  assert.equal(cfg.agents.defaults.models["pooled/qwen3.6-35b-moe"].agentRuntime.id, "openclaw");
  assert.equal(applyToConfig({}, { ...s, ask: false, pull: false }).plugins.entries[PROVIDER].config.ask, false, "only a non-default is written");
  // joined: the room's model, context and name once onboarding learned them from the host
  const join = providerConfig({ mode: "join", code: "4TKG9P" });
  assert.deepEqual([join.models[0].id, join.models[0].name, join.models[0].contextWindow], ["room", "Pooled room 4TK-G9P", 32768]);
  const learned = providerConfig({ mode: "join", code: "4TKG9P" }, { model: "qwen3.6-35b-moe", ctx: 65536 });
  assert.deepEqual([learned.models[0].name, learned.models[0].contextWindow, learned.models[0].reasoning], ["Pooled room 4TK-G9P (Qwen3.6 35B MoE)", 65536, true]);
  assert.equal(modelRef({ mode: "join" }), "pooled/room");
  // the invite key never goes into openclaw.json
  assert.ok(!JSON.stringify(applyToConfig({}, { mode: "join", code: "4TKG9P", key: "abcdefghijklmnopqrstuv" })).includes("abcdefghijklmnopqrstuv"));
});

test("onboarding (non-interactive): POOLED_* env; a join takes the room's link; codes are six characters", () => {
  const h = setupFromEnv({});
  assert.equal(h.mode, "host"); assert.match(h.code, /^[A-HJKMNP-TV-Z2-9]{6}$/);
  assert.equal(setupFromEnv({ POOLED_MODE: "join", POOLED_CODE: "4tk-g9p" }).code, "4TKG9P");
  const j = setupFromEnv({ POOLED_LINK: "https://pooled.run/r/4TKG9P#k=abcdefghijklmnopqrstuv" });
  assert.deepEqual([j.mode, j.code, j.key], ["join", "4TKG9P", "abcdefghijklmnopqrstuv"]);
  assert.throws(() => setupFromEnv({ POOLED_MODE: "join", POOLED_CODE: "I0O1-" }), /POOLED_LINK/);
  assert.throws(() => setupFromEnv({ POOLED_MODE: "host", POOLED_CODE: "I0O1" }), /POOLED_CODE/);
  assert.match(newCode(), /^[A-HJKMNP-TV-Z2-9]{6}$/);
});

// With a local OpenClaw (OC_ROOT=<dir with node_modules/openclaw>, run with --import ./test/oc-resolve.mjs):
// the plugin entry loads, and the StreamFn drives OpenClaw's real event stream.
test("with OpenClaw's SDK: the entry registers and the StreamFn feeds its real event stream", { skip: !process.env.OC_ROOT && "OC_ROOT not set" }, async () => {
  const entry = (await import("../index.js")).default;
  const got = {};
  entry.register({ registrationMode: "setup", logger: {}, pluginConfig: {}, registerProvider: (p) => { got.provider = p; }, registerService: () => {} });
  assert.equal(got.provider.id, "pooled");
  assert.equal(got.provider.auth[0].id, "room");
  const llm = await import("openclaw/plugin-sdk/llm");
  const tr = await import("openclaw/plugin-sdk/provider-transport-runtime");
  const room = scriptedRoom({ script: [CALL_TURN] });
  install(room, { mode: "host", code: "TEST", model: "qwen3-1.7b" });
  const fn = createPooledStream({ getPluginConfig: () => ({ mode: "host", code: "TEST", model: "qwen3-1.7b" }),
    sdk: { createAssistantMessageEventStream: llm.createAssistantMessageEventStream, createEmptyTransportUsage: tr.createEmptyTransportUsage, failTransportStream: tr.failTransportStream } });
  const r = await run(fn, { messages: [{ role: "user", content: "read notes.txt", timestamp: 1 }], tools: TOOLS });
  assert.equal(r.msg.stopReason, "toolUse", r.msg.errorMessage);
  assert.deepEqual(r.msg.content.find((c) => c.type === "toolCall").arguments, { path: "notes.txt" });
});

// The 1.7B opens at 16k, or at 8k when the room's memory is short for 16k (room/models.js pickCtx).
// OpenClaw's prompt alone is ~12k tokens, so an 8k room is too short for it: the plugin says so.
test("the 1.7B: the plugin asks the room node for no context (16k, 8k when short), and warns when OpenClaw gets 8k", async () => {
  const { pluginAsk, pluginCtx, shortCtxNote, ownShortCtxNote, modelChoices, OPENCLAW_MIN_CTX, lib } = await import("../src/models.js");
  const { roomFitNow } = await import("../../../cli/lib/hostui.js");
  assert.equal(pluginCtx("qwen3-1.7b"), 16384, "what OpenClaw is told: 16k");
  assert.equal(pluginAsk("qwen3-1.7b"), 0, "the node picks 16k, or 8k when the room is short");
  assert.equal(pluginAsk("qwen3-1.7b", 16384), 16384, "an asked context stays asked");
  assert.equal(pluginAsk("qwen3.6-35b-moe"), 0, "the MoE's ladder: the node opens the longest it holds at full speed");
  assert.equal(pluginCtx("qwen3.6-35b-moe"), 131072, "up to 128k");
  assert.equal(pluginAsk("qwen3.8-27b"), 0, "the 27B's ladder too");
  // one machine lending 4 GB: the room opens the 1.7B at 8k; 6 GB holds 16k
  const one = (gb) => roomFitNow(lib, { model: "qwen3-1.7b", devices: [{ name: "this machine", meta: { contribGB: gb, webgpu: true } }], ctxAsk: pluginAsk("qwen3-1.7b") });
  assert.deepEqual([one(4).fits, one(4).ctx, one(4).fellBack], [true, 8192, true]);
  assert.deepEqual([one(6).fits, one(6).ctx, one(6).fellBack], [true, 16384, false]);
  // onboarding says it before the owner picks
  const dir = fs.mkdtempSync(path.join(state, "models-"));
  const r4 = modelChoices(dir, 4).rows.find((r) => r.key === "qwen3-1.7b");
  assert.match(r4.hint, /needs about [\d.]+ GB across the room \([\d.]+ GB at 8k\) · 16k context · fits on this machine alone at 8k \(OpenClaw needs 16k\)/);
  assert.match(modelChoices(dir, 8).rows.find((r) => r.key === "qwen3-1.7b").hint, / · fits on this machine alone · /);
  // its own room at 8k: what the owner reads (/pooled)
  const own = ownShortCtxNote("qwen3-1.7b", 8192, one(4).ctxNote, 5.5);
  assert.match(own, /^Qwen3 1\.7B · 8K context: the room's memory is short for 16K\. OpenClaw needs 16k \(its own instructions and tools take about 12k tokens\), so answers may end in "Context overflow"\. Raise this machine's pledge \(\/pooled pledge <GB>: about 6 GB across the room\) or add a device/);
  assert.equal(ownShortCtxNote("qwen3-1.7b", 16384, "", 5.5), null, "16k: nothing to say");
  // a joined room at 8k: the host's memory was short; more memory gets 16k
  const joined = shortCtxNote("qwen3-1.7b", 8192, "spark");
  assert.match(joined, /spark runs this room with a 8192-token context, but OpenClaw needs 16k/);
  assert.match(joined, /`pooled host qwen3-1\.7b --ctx 16384` \(the room opens Qwen3 1\.7B at 8K when its memory is short for 16K: a device lending more, or one more device, gets 16K\)\.$/);
  assert.equal(shortCtxNote("qwen3-1.7b", 16384), null);
  assert.equal(OPENCLAW_MIN_CTX, 16384);
});
