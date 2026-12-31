// Generate with node tests/e2e/synth.mjs. Use the same hybrid model for accuracy and timing.
import { Qwen35Engine } from "../engine/qwen35.js";
import { parseGGUFHeader, qwen35Weights, GGML_EMBED } from "../engine/gguf.js";

export async function sessionEngine(opts = {}) {
  const bytes = await Deno.readFile(new URL("../models/synth/qwen35-synth.gguf", import.meta.url));
  const G = parseGGUFHeader(bytes.buffer);
  const hi = G.meta["qwen35.block_count"] - 1;
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  device.addEventListener("uncapturederror", (e) => { throw e.error; });
  const weights = await qwen35Weights(G, async (t) => bytes.slice(t.byteOffset, t.byteOffset + t.byteLength),
    { lo: 0, hi, hasEmbed: true, hasHead: true, mtp: true });
  const engine = await Qwen35Engine.create({ device, meta: G.meta, weights, layerRange: [0, hi],
    vocab: G.tensors[GGML_EMBED].shape[0], maxSeq: 512, coopWG: 64, coopRowsB: 1, ...opts });
  engine.mtpFill = false;
  return engine;
}
