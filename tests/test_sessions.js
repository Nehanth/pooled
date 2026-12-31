// node tests/e2e/synth.mjs --dim 1024 --inter 2048 --eos-at 1000
// deno run --unstable-webgpu --allow-read tests/test_sessions.js
import { sessionEngine } from "./session_fixture.js";
import { Sessions } from "../harness/sessions.js";
import { argmax } from "../engine/sampling.js";

const engine = await sessionEngine({ kvQ8: Deno.args.includes("--q8") });
if (!(engine.sessionWidth >= 3)) throw new Error("batching unavailable");
const prompts = [[20, 31, 57], [91, 17, 51, 32, 43, 55, 66], [72, 39]];
// Cross both the first attention split and several KV growth boundaries.
const steps = 66;
const reference = [];
for (const prompt of prompts) {
  engine.reset();
  await engine.prefillTokens(prompt.slice(0, -1));
  let token = prompt.at(-1);
  const rows = [];
  for (let i = 0; i <= steps + 1; i++) {
    const row = await engine.forwardToken(token);
    rows.push(row);
    token = argmax(row);
  }
  reference.push(rows);
}
const sessions = new Sessions(engine, { gpuSlots: 2 });
const tokens = prompts.map((p) => p.at(-1));
for (const [id, prompt] of prompts.entries()) {
  await sessions.switchTo(id);
  await engine.prefillTokens(prompt.slice(0, -1));
}
function check(row, id, step) {
  const ref = reference[id][step];
  const j = row.findIndex((v, i) => !Number.isFinite(v) || !Object.is(v, ref[i]));
  if (j >= 0 || row.length !== ref.length) throw new Error(`session ${id} step ${step} logit ${j}: ${row[j]} vs ${ref[j]}`);
  tokens[id] = argmax(row);
}
for (let i = 0; i < steps; i++) {
  const ids = (i >> 1) % 2 ? [1, 0, 2] : [0, 1, 2];
  const rows = await Promise.all(ids.map((id) => sessions.decode(id, tokens[id])));
  rows.forEach((row, c) => check(row, ids[c], i));
}
for (const id of [0, 1, 2]) {
  await sessions.switchTo(id);
  check(await engine.forwardToken(tokens[id]), id, steps);
}

// A full parked context must not advance its healthy sibling.
const active = sessions.active, before = engine.pos;
const parked = engine.slots.get(sessions._slot(0));
const saved = parked.pos;
const sparse = [1, 2];
delete sparse[1];
const [bad] = await Promise.allSettled([engine.forwardSessions(sparse, [sessions._slot(0)])]);
if (bad.reason?.message !== "invalid session token" || engine.pos !== before || parked.pos !== saved)
  throw new Error("sparse input reused a previous embedding");
parked.pos = engine.maxSeq;
const pair = () => Promise.allSettled([sessions.decode(0, 2), sessions.decode(active, 3)]);
const full = await pair();
if (full.some((r) => r.reason?.message !== "session context full") || engine.pos !== before || parked.pos !== engine.maxSeq)
  throw new Error("full batch advanced a session");
parked.pos = saved;

// A failure after submission cannot be retried as though no tokens were consumed.
const read = engine._readBatchHead;
engine._readBatchHead = async () => { throw new Error("readback failed"); };
const failed = await pair();
engine._readBatchHead = read;
if (failed.some((r) => !r.reason?.sessionsInvalid)) throw new Error("expected failed readback");
if ((await pair()).some((r) => r.status !== "rejected")) throw new Error("invalid state reused");
await sessions.switchTo(1);
check(await engine.forwardToken(tokens[1]), 1, steps + 1);
await sessions.close(0);
await sessions.close(active);
await sessions.decode(0, 4);
if (engine.pos !== 1) throw new Error("failed session did not restart cleanly");
console.log("PASS: batched sessions, recovery and resumed logits match uninterrupted decode");
