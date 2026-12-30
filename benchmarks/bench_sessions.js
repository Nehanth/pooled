// node tests/e2e/synth.mjs --dim 1024 --inter 2048 --eos-at 1000
// deno run --unstable-webgpu --allow-read benchmarks/bench_sessions.js [--serial]
import { sessionEngine } from "../tests/session_fixture.js";
import { Sessions } from "../harness/sessions.js";
import { argmax } from "../engine/sampling.js";

const engine = await sessionEngine();
if (!Deno.args.includes("--serial") && engine.sessionWidth < 2) throw new Error("batching unavailable");
const sessions = new Sessions(engine);
const serial = Deno.args.includes("--serial");
const ids = ["a", "b"], tokens = [40, 91];
for (const id of ids) {
  await sessions.switchTo(id);
  await engine.prefillTokens(id === "a" ? [20, 21, 22] : [31, 32, 33, 34, 35]);
}
async function step() {
  if (serial) {
    // Decode the active session first, so even the serial baseline switches only once per pair.
    for (const i of (sessions.active === ids[0] ? [0, 1] : [1, 0])) {
      const id = ids[i];
      await sessions.switchTo(id);
      tokens[i] = argmax(await engine.forwardToken(tokens[i]));
    }
  } else {
    const logits = await Promise.all(ids.map((id, i) => sessions.decode(id, tokens[i])));
    for (let i = 0; i < ids.length; i++) tokens[i] = argmax(logits[i]);
  }
}
for (let i = 0; i < 8; i++) await step();
const rates = [];
for (let r = 0; r < 5; r++) {
  const start = performance.now();
  for (let i = 0; i < 32; i++) await step();
  rates.push(64000 / (performance.now() - start));
}
console.log(serial ? "serial" : "batch", rates, "median total tok/s", [...rates].sort((a, b) => a - b)[2], "final tokens", tokens);
