import { MODELS, FILES, weightFileBytes } from "../../room/models.js";
import { cacheKey } from "../../room/weightcache.js";

const eq = (a, b) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${JSON.stringify(a)} != ${JSON.stringify(b)}`); };
const ok = (x, message) => { if (!x) throw new Error(message || "assertion failed"); };

Deno.test("model URLs pin weights, configs and tokenizers to immutable revisions", () => {
  for (const M of Object.values(MODELS)) {
    for (const url of [M.gguf, M.st, M.mtp, M.cfg, M.tok, ...(M.shards || [])].filter(Boolean)) {
      ok(/^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/resolve\/[a-f0-9]{40}\//.test(url), url);
      const mutable = url.replace(/\/resolve\/[^/]+\//, "/resolve/main/");
      ok(cacheKey(url, 0, 1023) !== cacheKey(mutable, 0, 1023), "pinned ranges must not reuse mutable cache entries");
    }
    if (M.shards) eq(M.shards[0], M.gguf);
  }
});

Deno.test("weight total identifies the exact revision and individual split file", () => {
  for (const [key, F] of Object.entries(FILES)) {
    const M = MODELS[key];
    if (M.mtp) eq(weightFileBytes(M.mtp), F.mtp.bytes);
    if (M.shards) {
      eq(M.shards.map(weightFileBytes), F.shards.map((s) => s.bytes));
      eq(F.shards.reduce((n, s) => n + s.bytes, 0), F.bytes);
    } else eq(weightFileBytes(M.gguf), F.bytes);
    eq(weightFileBytes(M.gguf.replace(/\/resolve\/[^/]+\//, "/resolve/main/")), null);
  }
  eq(weightFileBytes("https://localhost/model.gguf"), null);
});
