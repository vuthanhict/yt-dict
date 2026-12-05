// Pronunciation scoring worker for the "Luyện nói" mode.
// Runs the OpenPronounce browser port (AGPL-3.0-or-later, vendor/openpronounce) with the int8
// wav2vec2 phone model from Hugging Face in onnxruntime-web, away from the page's main thread.
// Messages in:  {type:"check"} | {type:"load", ep} | {type:"assess", id, samples, sentence, tokens}
// Messages out: {type:"cached", yes} | {type:"progress", got, total} | {type:"ready", fromCache, ms, saved}
//               {type:"result", id, ...} | {type:"error", id?, message}
import { createAssessor, wordsOf } from "./vendor/openpronounce/src/index.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const MODEL = "https://huggingface.co/OpenPronounce/wav2vec2-base-phones-en/resolve/main/onnx/model_int8.onnx";
const VOCABS = [
  "https://huggingface.co/OpenPronounce/wav2vec2-base-phones-en/resolve/main/vocab.json",
  "https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft/resolve/main/vocab.json",
];
const CACHE = "yt-dict-openpronounce-v1";   // shared with lab/noi
const post = (m, t) => self.postMessage(m, t || []);
let assessor = null;
let loading = null;

async function cached(url) {
  try { const c = await caches.open(CACHE); const r = await c.match(url); return r ? new Uint8Array(await r.arrayBuffer()) : null; }
  catch { return null; }
}
async function has(url) {
  try { const c = await caches.open(CACHE); return !!(await c.match(url)); } catch { return false; }
}
async function keep(url, bytes) {
  try { const c = await caches.open(CACHE); await c.put(url, new Response(bytes)); return true; } catch { return false; }
}
async function download(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("tải mô hình lỗi HTTP " + r.status);
  const total = Number(r.headers.get("Content-Length")) || 123e6;
  const reader = r.body.getReader();
  const chunks = [];
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (got - last > 1e6) { last = got; post({ type: "progress", got, total }); }
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
async function vocabUrl() {
  for (const u of VOCABS) {
    try {
      const r = await fetch(u);
      if (!r.ok) continue;
      const v = await r.json();
      const list = Array.isArray(v) ? v : Object.entries(v).sort((a, b) => a[1] - b[1]).map(([t]) => t);
      return URL.createObjectURL(new Blob([JSON.stringify(list)], { type: "application/json" }));
    } catch { /* next */ }
  }
  throw new Error("không tải được bảng âm vị");
}
async function load(ep) {
  const t0 = performance.now();
  const ort = await import(ORT + (ep === "webgpu" ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"));
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  let bytes = await cached(MODEL);
  const fromCache = !!bytes;
  let saved = fromCache;
  if (!bytes) { bytes = await download(MODEL); saved = await keep(MODEL, bytes); }
  post({ type: "progress", got: 1, total: 1, stage: "init" });
  assessor = await createAssessor({
    ort, modelBytes: bytes, dataUrl: new URL("./vendor/openpronounce/models/", self.location.href).href,
    files: { "vocab.json": await vocabUrl() }, executionProviders: ep === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
  });
  post({ type: "ready", fromCache, saved, ms: Math.round(performance.now() - t0) });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "check") post({ type: "cached", yes: await has(MODEL) });
    else if (m.type === "load") { if (!loading) loading = load(m.ep || "wasm"); await loading; }
    else if (m.type === "assess") {
      if (!assessor) throw new Error("mô hình chưa sẵn sàng");
      const t0 = performance.now();
      const r = await assessor.assess(m.samples, m.sentence);
      // the page shows the sentence as whitespace tokens: map scored word positions to tokens
      const map = [];
      (m.tokens || []).forEach((t, i) => { for (let k = wordsOf(t).length; k > 0; k--) map.push(i); });
      const words = (r.differences.words || []).map((w) => ({
        tok: map[w.position] ?? null, word: w.word, bad: !!w.mispronounced, missing: !!w.missing, guessed: !!w.guessed,
        expected: w.expected.join(""), actual: w.actual.join(""),
        phones: w.phones.filter((p) => p.confidence >= 0.5).map((p) => [p.expected, p.heard]),
      }));
      const sc = r.scores || {};
      post({ type: "result", id: m.id, score: r.score, accuracy: sc.accuracy, fluency: sc.fluency, prosody: sc.prosodic,
        reasons: r.reasons || [], words,
        ms: { model: Math.round(r.timings.model_ms), scoring: Math.round(r.timings.scoring_ms), total: Math.round(performance.now() - t0) } });
    }
  } catch (err) {
    loading = null;
    post({ type: "error", id: m.id, stage: m.type, message: String(err && err.message || err) });
  }
};
