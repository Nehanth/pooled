// Downloading a model into the shared cache (~/.pooled/models, as `pooled pull`): resumable, checked
// against its size and SHA-256 (cli/lib/cache.js pullModel), one writer at a time (pulllock.js).
// A download's state is a plain object the gateway shows in /pooled and in the chat:
//   { key, state: "waiting" | "running" | "checking" | "done" | "error", done, total, bps, error }
import { pullModel, rateMeter, fmtBytes, fmtEta } from "../../../cli/lib/cache.js";
import { MODELS, FILES, diskState, modelInfo } from "./models.js";
import { lock } from "./pulllock.js";

export function pullState(key) { return { key, state: "waiting", done: 0, total: FILES[key]?.bytes || 0, bps: null, error: null }; }

// -> st (state "done" or "error"); onChange(st) as it goes (at most a few times a second)
// (models: { MODELS, FILES } other than room/models.js, for tests)
export async function download(dir, key, { signal, onChange = () => {}, fetch, st = pullState(key), models = { MODELS, FILES } } = {}) {
  const rate = rateMeter();
  let last = 0;
  const change = (force) => { const t = Date.now(); if (force || t - last > 250) { last = t; onChange(st); } };
  let release = null;
  try {
    // a known model only: its key is a folder name under dir (a config typo must not reach the path)
    if (!Object.hasOwn(models.MODELS, key) || !/^[\w.-]+$/.test(key) || key.startsWith(".")) throw new Error(`unknown model ${String(key).slice(0, 40)}`);
    release = await lock(dir, key, { signal, onWait: () => { st.state = "waiting"; change(true); } });
    st.done = models.MODELS === MODELS ? diskState(dir, key).partBytes || 0 : 0;
    st.state = "running"; change(true);
    await pullModel(key, { dir, MODELS: models.MODELS, FILES: models.FILES, signal, ...(fetch ? { fetch } : {}),
      onProgress: (p) => { st.done = p.done; st.total = p.total || st.total; st.bps = rate(p.done) ?? st.bps; change(); },
      onVerify: (d, t) => { st.state = "checking"; st.done = d; st.total = t; change(); } });
    st.state = "done"; st.done = st.total; change(true);
  } catch (e) {
    st.state = "error";
    st.error = e?.type === "aborted" || e?.name === "AbortError" || signal?.aborted ? "stopped" : (e?.message || String(e));
    change(true);
  } finally { release?.(); }
  return st;
}

// one line, as the CLI words it: "42% · 0.8 GB of 1.8 GB · 48 MB/s · 18 s left" / "checking the download"
export function pullLine(st) {
  if (!st) return "";
  if (st.state === "waiting") return "waiting for another download of it to finish";
  const total = Number.isFinite(st.total) && st.total > 0 ? st.total : 0;
  const done = Number.isFinite(st.done) && st.done > 0 ? st.done : 0;
  if (st.state === "checking") return `checking the download (SHA-256 ${total ? Math.min(100, Math.floor((done / total) * 100)) : 0}%)`;
  if (st.state === "done") return `downloaded (${fmtBytes(total)})`;
  if (st.state === "error") return `download failed: ${st.error}`;
  const bps = Number.isFinite(st.bps) && st.bps > 0 ? st.bps : 0;
  const pct = total ? Math.min(100, Math.floor((done / total) * 100)) : null;
  const rate = bps ? `${bps >= 1e6 ? Math.round(bps / 1e6) : (bps / 1e6).toFixed(1)} MB/s` : null;
  return [pct != null ? `${pct}%` : null, `${fmtBytes(done)}${total ? ` of ${fmtBytes(total)}` : ""}`, rate,
    bps && total ? `${fmtEta(Math.max(0, total - done) / bps)} left` : null].filter(Boolean).join(" · ");
}
// the chat's notice while the host downloads (stream.js puts the header on it)
export const downloadingMessage = (st, code) =>
  `${modelInfo(st.key).name} is downloading for room ${code}: ${pullLine(st)}. Ask again when it's done; devices can join the room meanwhile.`;
