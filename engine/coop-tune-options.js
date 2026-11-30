import { GGML_Q4_0, streamable } from "./gguf.js";

// Benchmark a matrix shape the model actually uses, and check every converted quant
// format present in its header. Q4_0 stays Q4; the other supported quants become Q8.
// Prefer a layer's up projection to the vocabulary head (a much larger allocation).
export function coopTuneOptions(G) {
  const matrices = Object.entries(G?.tensors || {}).filter(([, t]) =>
    t.shape?.length >= 2 && streamable(t.ggmlType) &&
    Number.isInteger(t.shape.at(-1)) && t.shape.at(-1) > 0 && t.shape.at(-1) % 32 === 0 &&
    Number.isInteger(t.shape.at(-2)) && t.shape.at(-2) > 0);
  if (!matrices.length) return null;   // float-only models don't use cooperative quantized GEMV
  const [, t] = matrices.find(([name]) => /^blk\.\d+\.ffn_up(?:_exps|_shexp)?\.weight$/.test(name)) || matrices[0];
  const kindOf = (x) => x.ggmlType === GGML_Q4_0 ? "q4" : "q8";
  return { dIn: t.shape.at(-1), dOut: t.shape.at(-2), kind: kindOf(t), validateKinds: [...new Set(matrices.map(([, x]) => kindOf(x)))] };
}
