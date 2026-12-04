// OpenClaw's model call, answered by the Pooled room: a custom StreamFn (provider hook
// createStreamFn), so there is no HTTP hop. The conversation becomes the same API ask `pooled serve`
// sends (convert.js: finishRequest + askBody); it goes to the room's host (this process, or another
// device over WebRTC: pool.js transport), which renders it with the model's chat template, constrains
// tool calls with the call grammar and parses them (room/api.js apiRun2). The answer is checked the
// way `pooled serve` checks it (cli/lib/answer.js Ask) and streamed back as OpenClaw assistant events.
//
// sdk: OpenClaw's { createAssistantMessageEventStream, createEmptyTransportUsage, failTransportStream }
// (index.js passes the real ones from openclaw/plugin-sdk; the unit tests pass stand-ins).
import { Ask, Collector } from "../../../cli/lib/answer.js";
import { ids, outcome, ApiError, OLD_HOST_MSG } from "../../../cli/lib/common.js";
import { ensureRoom, roomSettings, transport, PooledError, fmtCode, modelInfo } from "./pool.js";
import { toAsk } from "./convert.js";
import { noticeText } from "./ui.js";
import { remember } from "./prewarm.js";

let seq = 0;
const newRid = () => "oc" + Date.now().toString(36) + (seq++).toString(36);

// a refusal from the room (ai-busy, or a failed link) -> a message for the chat. "ctx" stays an error
// worded the way OpenClaw recognizes a context overflow, so it compacts the session and asks again
export function busyMessage(ev, r) {
  switch (ev.code) {
    case "ctx": return `context length exceeded: the conversation is ${ev.n} tokens; Pooled room ${r.code}'s context holds ${ev.max}. Start a new session (/new) or compact it`;
    case "loading": return `room ${r.code} is still loading the model. Ask again in a moment.`;
    case "degraded": return `a device left room ${r.code} while it held layers of the model. Open the room's invite link on it again (\`/pooled link\`), or wait for the room to deal the layers again.`;
    case "off": return `the host of Pooled room ${r.code} does not allow API clients: turn on "Allow API clients" in the room's Serve API panel`;
    case "queue": return `room ${r.code}'s queue is full. Try again after the current answer.`;
    case "gone": return `lost the link to Pooled room ${r.code}'s host (${ev.err})`;
    default: return `Pooled room ${r.code}: ${ev.err || "the answer failed"}`;
  }
}

// the checked answer -> OpenClaw's assistant events on `message`
function openclawEncoder(stream, message) {
  let textIdx = -1, thinkIdx = -1;
  const calls = new Map();   // i -> { idx, tc }
  const closeText = () => { if (textIdx >= 0) { stream.push({ type: "text_end", contentIndex: textIdx, content: message.content[textIdx].text, partial: message }); textIdx = -1; } };
  const closeThink = () => { if (thinkIdx >= 0) { stream.push({ type: "thinking_end", contentIndex: thinkIdx, content: message.content[thinkIdx].thinking, partial: message }); thinkIdx = -1; } };
  return {
    calls,
    close() { closeThink(); closeText(); },
    start() {},
    think(t) {
      closeText();
      if (thinkIdx < 0) { thinkIdx = message.content.length; message.content.push({ type: "thinking", thinking: "" }); stream.push({ type: "thinking_start", contentIndex: thinkIdx, partial: message }); }
      message.content[thinkIdx].thinking += t;
      stream.push({ type: "thinking_delta", contentIndex: thinkIdx, delta: t, partial: message });
    },
    text(t) {
      closeThink();
      if (textIdx < 0) { textIdx = message.content.length; message.content.push({ type: "text", text: "" }); stream.push({ type: "text_start", contentIndex: textIdx, partial: message }); }
      message.content[textIdx].text += t;
      stream.push({ type: "text_delta", contentIndex: textIdx, delta: t, partial: message });
    },
    callStart(i, id, name) {
      closeThink(); closeText();
      const idx = message.content.length, tc = { type: "toolCall", id, name, arguments: {} };
      message.content.push(tc);
      calls.set(i, { idx, tc });
      stream.push({ type: "toolcall_start", contentIndex: idx, partial: message });
    },
    callArgs(i, a) { const c = calls.get(i); if (c) stream.push({ type: "toolcall_delta", contentIndex: c.idx, delta: a, partial: message }); },
    callEnd(i, args) {
      const c = calls.get(i); if (!c) return;
      try { c.tc.arguments = JSON.parse(args || "{}"); } catch { c.tc.arguments = {}; }
      c.ended = true;
      stream.push({ type: "toolcall_end", contentIndex: c.idx, toolCall: c.tc, partial: message });
    },
    done() {}, error() {}, keepAlive() {},
  };
}

const NOTICE_CODES = new Set(["setup", "noroom", "lobby", "denied", "waiting", "memory", "degraded", "downloading", "install", "start", "off", "queue", "loading", "older"]);
export const isNotice = (error, message, signal) => !signal?.aborted && error instanceof PooledError && NOTICE_CODES.has(error.code) &&
  !message.content.some((c) => c.type === "toolCall" || (c.type === "text" && c.text.trim()));
const noticeTurn = (stream, message, code, text, room) => textTurn(stream, message, noticeText(code, text, room));
// a whole answer of one text block
function textTurn(stream, message, body) {
  message.content = [{ type: "text", text: body }];
  message.stopReason = "stop";
  stream.push({ type: "text_start", contentIndex: 0, partial: message });
  stream.push({ type: "text_delta", contentIndex: 0, delta: body, partial: message });
  stream.push({ type: "text_end", contentIndex: 0, content: body, partial: message });
  stream.push({ type: "done", reason: "stop", message });
  stream.end(message);
}

// OpenClaw's setup check: `openclaw onboard` (2026.9.7) ends the model step with one live completion
// (this prompt, tools off, 90 s) and keeps the model as the default only if text comes back; otherwise
// it says "The completion timed out" and goes back to the provider picker. The check runs in the
// onboarding process, not in the gateway, and the room lives with the gateway: answering it here would
// open a second copy of the room (same code) in a process about to exit, and a room that waits for its
// other devices (or a download) can't answer in 90 s anyway. So the check gets the room's state at
// once, as text, and the room opens when the gateway starts.
export const SETUP_CHECK_PROMPT = /^\s*Reply with the single word OK\.\s*Do not use tools\.?\s*$/i;
const userText = (m) => typeof m?.content === "string" ? m.content
  : Array.isArray(m?.content) ? m.content.filter((c) => c?.type === "text").map((c) => c.text).join("") : "";
export const isSetupCheck = (context) => !(context?.tools?.length) && context?.messages?.length === 1 &&
  context.messages[0].role === "user" && SETUP_CHECK_PROMPT.test(userText(context.messages[0]));
export function setupCheckText(s) {
  const code = s.code ? fmtCode(s.code) : "";
  if (s.mode === "join") return `OK. This device joins Pooled room ${code} when OpenClaw's gateway starts; the room answers once its host has the model running. /pooled in the chat shows the room.`;
  const devs = s.minDevices > 1 ? `once ${s.minDevices} devices are in: open the invite link on the other device${s.minDevices > 2 ? "s" : ""} (\`/pooled link\` shows it), or run \`npx @pooled/cli join <link>\` there` : "once the model is loaded";
  return `OK. Pooled room ${code} (${modelInfo(s.model).name}) opens when OpenClaw's gateway starts and answers ${devs}. /pooled in the chat shows the room.`;
}

export function createPooledStream({ getPluginConfig, log = () => {}, sdk }) {
  const { createAssistantMessageEventStream, createEmptyTransportUsage, failTransportStream } = sdk;
  return (model, context, options) => {
    const stream = createAssistantMessageEventStream();
    // (the released 2026.9.6 SDK has no buildAssistantMessage yet: the same shape by hand, as its apple-fm does)
    const message = { role: "assistant", content: [], api: model.api, provider: model.provider, model: model.id, usage: createEmptyTransportUsage(), stopReason: "stop", timestamp: Date.now() };
    stream.push({ type: "start", partial: message });
    if (isSetupCheck(context)) {
      const s = roomSettings(getPluginConfig());
      if (s.mode) { log(`answered OpenClaw's setup check without the room (it opens with the gateway)`); textTurn(stream, message, setupCheckText(s)); return stream; }
    }
    void (async () => {
      let r = null;
      const signal = options?.signal;
      try {
        const s = roomSettings(getPluginConfig());
        r = await ensureRoom(s, (m) => log(m));
        const t = await transport(r, { signal });
        r.asked = true;   // (a warm-up after this would only queue behind real work)
        let asked;
        try { asked = toAsk(context, options, model, { hostMeta: t.hostMeta, log }); }
        catch (err) {   // an older host and tools: a notice (too long stays an error: OpenClaw compacts and asks again)
          throw err instanceof ApiError && err.message.includes(OLD_HOST_MSG) ? new PooledError("older", err.message) : err;
        }
        const { req, v2, body } = asked;
        if (r.s.mode === "host" && r.s.prewarm) remember(body, r.s.model);   // the next gateway start warms up with it
        const enc = openclawEncoder(stream, message);
        const ask = new Ask({ req, v2, encoders: [new Collector(), enc], idFor: () => ids.call(), log, label: `room ${r.code}` });
        let stats = "", promptTokens = 0;
        const answer = await new Promise((resolve, reject) => {
          const rid = newRid();
          let h = null;
          if (signal?.aborted) { reject(Object.assign(new Error("aborted"), { name: "AbortError" })); return; }   // an abort event already fired never fires again
          const onAbort = () => h?.stop();
          signal?.addEventListener?.("abort", onAbort);
          const end = (fn) => { signal?.removeEventListener?.("abort", onAbort); fn(); };
          h = t.ask(rid, body, (d) => {
            if (d.t === "ai-busy") { end(() => reject(new PooledError(d.code || "busy", busyMessage({ code: d.code, err: d.why, n: d.n, max: d.max }, r)))); return; }
            if (d.t === "x-fail") { end(() => reject(new PooledError("gone", busyMessage({ code: "gone", err: d.why }, r)))); return; }
            if (d.t === "ai-genstart") { promptTokens = d.promptTokens; log(`answering in room ${r.code}: ${d.promptTokens} prompt tokens`); }
            if (d.t === "ai-gendone") stats = d.stats || d.err || "";
            const x = ask.feed(d);
            if (x?.error) end(() => reject(x.error));
            else if (x?.answer) end(() => resolve(x.answer));
          });
        });
        enc.close();
        log(`done in room ${r.code}: ${answer.reason}, ${promptTokens} prompt tokens (${answer.reused} reused), ${answer.usage.out} out, calls ${answer.calls.map((c) => c.name).join(",") || "none"}; ${stats}`);
        // the complete calls are the truth (docs/protocol.md): fix up any call whose fragments differ,
        // drop incomplete / replaced streamed calls from the final message, and emit any unstreamed calls
        const byId = new Map([...enc.calls.values()].map((h) => [h.tc.id, h]));
        const finalIds = new Set(answer.calls.map((c) => c.id));
        const unstreamed = [];
        for (const c of answer.calls) {
          let args = {}; try { args = JSON.parse(c.args || "{}"); } catch {}
          const have = byId.get(c.id);
          if (have) {
            have.tc.arguments = args;
            if (!have.ended) { have.ended = true; stream.push({ type: "toolcall_end", contentIndex: have.idx, toolCall: have.tc, partial: message }); }
          } else unstreamed.push({ c, args });
        }
        if (enc.calls.size) message.content = message.content.filter((b) => b.type !== "toolCall" || finalIds.has(b.id));
        for (const { c, args } of unstreamed) {
          const idx = message.content.length, tc = { type: "toolCall", id: c.id, name: c.name, arguments: args };
          message.content.push(tc);
          stream.push({ type: "toolcall_start", contentIndex: idx, partial: message });
          if (c.args) stream.push({ type: "toolcall_delta", contentIndex: idx, delta: c.args, partial: message });
          stream.push({ type: "toolcall_end", contentIndex: idx, toolCall: tc, partial: message });
        }
        const u = answer.usage;
        message.usage.input = Math.max(0, u.in - answer.reused); message.usage.output = u.out;   // input without the cached prefix (cacheRead)
        message.usage.cacheRead = answer.reused;
        message.usage.totalTokens = u.in + u.out;
        const how = outcome(answer, req);
        message.stopReason = how === "tool" && !answer.open ? "toolUse" : how === "length" || how === "ctx" ? "length" : "stop";
        if (signal?.aborted) throw Object.assign(new Error("aborted"), { name: "AbortError" });
        stream.push({ type: "done", reason: message.stopReason, message });
        stream.end(message);
      } catch (error) {
        const e = error instanceof PooledError || error instanceof ApiError ? new Error(`Pooled: ${error.message}`) : error;
        log(`request failed: ${e.message}`);
        // OpenClaw shows a provider's error text to no one ("Agent run failed") and resubmits an
        // error turn with no output up to 3 times. The room's own conditions (the lobby, waiting
        // for devices, a download, a refusal) are things the owner acts on: they come back as the
        // turn's visible text instead, once. convert.js drops them when the history is replayed.
        if (isNotice(error, message, signal)) { noticeTurn(stream, message, error.code, e.message, r?.code || null); return; }
        failTransportStream({ stream, output: message, error: e, signal });
      }
    })();
    return stream;
  };
}
