import { coopTuneOptions } from "../../engine/coop-tune-options.js";

const eq = (a, b) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${JSON.stringify(a)} != ${JSON.stringify(b)}`); };

Deno.test("autotune chooses a real layer projection and checks both converted formats", () => {
  const G = { tensors: {
    "token_embd.weight": { shape: [151936, 2048], ggmlType: 8 },
    "blk.0.attn_norm.weight": { shape: [2048], ggmlType: 0 },
    "blk.0.ffn_up_exps.weight": { shape: [256, 512, 2048], ggmlType: 2 },
    "blk.0.ffn_down_exps.weight": { shape: [256, 2048, 512], ggmlType: 3 },
    "blk.0.ffn_gate.weight": { shape: [512, 2048], ggmlType: 1 },
  } };
  eq(coopTuneOptions(G), { dIn: 2048, dOut: 512, kind: "q4", validateKinds: ["q8", "q4"] });
  G.tensors["blk.0.ffn_up_exps.weight"].ggmlType = 8;
  eq(coopTuneOptions(G), { dIn: 2048, dOut: 512, kind: "q8", validateKinds: ["q8"] });
});

Deno.test("autotune handles dense and float-only models without assuming the 27B shape", () => {
  eq(coopTuneOptions({ tensors: { "blk.0.ffn_up.weight": { shape: [6144, 2048], ggmlType: 8 } } }),
    { dIn: 2048, dOut: 6144, kind: "q8", validateKinds: ["q8"] });
  for (const ggmlType of [0, 1, 30]) eq(coopTuneOptions({ tensors: { "blk.0.ffn_up.weight": { shape: [6144, 2048], ggmlType } } }), null);
  eq(coopTuneOptions({ tensors: { invalid: { shape: [128, 33], ggmlType: 2 } } }), null);
  eq(coopTuneOptions(null), null);
});
