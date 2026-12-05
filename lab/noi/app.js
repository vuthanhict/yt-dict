// Speaking test page for yt-dict: runs the OpenPronounce browser port (AGPL-3.0, vendored in
// ../openpronounce) with the int8 wav2vec2 phone model from Hugging Face, and reports timings.
//   ?ep=webgpu                    start with WebGPU selected
//   ?clip=<url>&text=<sentence>   score an audio file as soon as the model is ready (testing)
//   ?auto=1                       load the model without waiting for the button (testing)
import { createAssessor, decodeToMono16k } from "../../vendor/openpronounce/src/index.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const MODEL = "https://huggingface.co/OpenPronounce/wav2vec2-base-phones-en/resolve/main/onnx/model_int8.onnx";
const VOCABS = [
  "https://huggingface.co/OpenPronounce/wav2vec2-base-phones-en/resolve/main/vocab.json",
  "https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft/resolve/main/vocab.json",
];
const CACHE = "yt-dict-openpronounce-v1";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const params = new URLSearchParams(location.search);
const M = { page: "yt-dict/lab/noi", started: new Date().toISOString() };
window.__m = M;

/* ---------- 1. device ---------- */
function deviceName() {
  const ua = navigator.userAgent;
  const ios = /iPhone|iPad|iPod/.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const v = (ua.match(/OS (\d+)_(\d+)/) || [])[0];
  if (ios) return (/iPad/.test(ua) ? "iPad" : "iPhone") + (v ? " · iOS " + v.slice(3).replace("_", ".") : "") + (/CriOS/.test(ua) ? " · Chrome" : " · Safari");
  if (/Android/.test(ua)) return "Android " + ((ua.match(/Android ([\d.]+)/) || [])[1] || "") + (/Chrome\/(\d+)/.test(ua) ? " · Chrome " + ua.match(/Chrome\/(\d+)/)[1] : "");
  if (/Mac OS X/.test(ua)) return "Mac" + (/Chrome\/(\d+)/.test(ua) ? " · Chrome " + ua.match(/Chrome\/(\d+)/)[1] : " · Safari");
  if (/Windows/.test(ua)) return "Windows" + (/Edg\//.test(ua) ? " · Edge" : /Chrome\/(\d+)/.test(ua) ? " · Chrome " + ua.match(/Chrome\/(\d+)/)[1] : "");
  return ua.slice(0, 60);
}
M.device = deviceName();
M.cores = navigator.hardwareConcurrency || null;
M.memoryGB = navigator.deviceMemory || null;
M.isolated = !!self.crossOriginIsolated;
M.webgpu = !!navigator.gpu;
M.standalone = matchMedia("(display-mode: standalone)").matches || !!navigator.standalone;
const devRows = [
  ["Thiết bị", M.device],
  ["Số nhân CPU", M.cores ?? "không rõ"],
  ["Đa luồng", M.isolated ? "có" : "không (GitHub Pages chỉ cho 1 luồng)"],
  ["WebGPU", M.webgpu ? "có" : "không"],
  ["Ghi âm", navigator.mediaDevices?.getUserMedia ? "có" : "không"],
];
$("dev").innerHTML = devRows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join("");
if (!M.webgpu) $("ep").querySelector("[value=webgpu]").disabled = true;
if (params.get("ep") === "webgpu" && M.webgpu) $("ep").value = "webgpu";

/* ---------- 2. model ---------- */
const mstat = (t) => { $("mStatus").textContent = t; };
const rstat = (t) => { $("rStatus").textContent = t; };
const bar = (f) => { $("bar").hidden = false; $("bar").firstElementChild.style.width = Math.round(f * 100) + "%"; };

async function cached(url) {
  try { const c = await caches.open(CACHE); const r = await c.match(url); return r ? new Uint8Array(await r.arrayBuffer()) : null; }
  catch { return null; }
}
async function keep(url, bytes) {
  try { const c = await caches.open(CACHE); await c.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } })); return true; }
  catch { return false; }
}
async function download(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = Number(r.headers.get("Content-Length")) || 123e6;
  const reader = r.body.getReader();
  const chunks = [];
  let got = 0;
  const t0 = performance.now();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    bar(Math.min(1, got / total));
    const s = (performance.now() - t0) / 1000;
    mstat(`Đang tải: ${(got / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB · ${(got / 1e6 / Math.max(s, 0.1)).toFixed(1)} MB/giây`);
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
      M.vocab = { from: u.includes("facebook") ? "teacher" : "student", size: list.length };
      return URL.createObjectURL(new Blob([JSON.stringify(list)], { type: "application/json" }));
    } catch { /* try the next one */ }
  }
  throw new Error("không tải được bảng âm vị (vocab.json)");
}

let assessor = null;
async function load() {
  $("load").disabled = true;
  $("ep").disabled = true;
  const t0 = performance.now();
  const ep = $("ep").value;
  M.backend = ep;
  mstat("Đang chuẩn bị…");
  const ort = await import(ORT + (ep === "webgpu" ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"));
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  M.threads = ort.env.wasm.numThreads;
  let bytes = await cached(MODEL);
  M.fromCache = !!bytes;
  if (!bytes) {
    bytes = await download(MODEL);
    M.downloadMs = Math.round(performance.now() - t0);
    M.savedInCache = await keep(MODEL, bytes);
  }
  M.modelMB = +(bytes.length / 1e6).toFixed(1);
  bar(1);
  mstat("Đang khởi động mô hình…");
  const t1 = performance.now();
  const vocab = await vocabUrl();
  assessor = await createAssessor({
    ort, modelBytes: bytes, dataUrl: new URL("../../vendor/openpronounce/models/", location.href).href,
    files: { "vocab.json": vocab }, executionProviders: ep === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
  });
  M.initMs = Math.round(performance.now() - t1);
  M.readyMs = Math.round(performance.now() - t0);
  $("bar").hidden = true;
  mstat(`Sẵn sàng sau ${(M.readyMs / 1000).toFixed(1)} giây` + (M.fromCache ? " (mô hình đã có sẵn trong máy)." : "."));
  $("mInfo").textContent = M.fromCache ? "Mô hình lấy từ bộ nhớ của máy, không phải tải lại." :
    (M.savedInCache ? "Đã tải xong và lưu lại trong máy cho lần sau." : "Đã tải xong (trình duyệt không cho lưu lại, lần sau sẽ phải tải lại).");
  $("rec").disabled = false;
  $("file").disabled = false;
  rstat("Bấm ghi âm, đọc to câu ở bước 3, rồi bấm lần nữa để dừng.");
  if (params.get("clip")) {
    if (params.get("text")) $("sentence").value = params.get("text");
    const buf = await (await fetch(params.get("clip"))).arrayBuffer();
    await score(buf);
  }
}
$("load").addEventListener("click", () => load().catch(fail));
(async () => {
  if (await cached(MODEL)) { $("load").textContent = "Mở mô hình (đã có trong máy)"; $("mInfo").textContent = "Mô hình đã có sẵn trong máy."; }
  if (params.get("auto")) load().catch(fail);
})();

/* ---------- 3. sentence ---------- */
const EXAMPLES = [
  "Thank you very much for your help.",
  "I think it's going to rain this afternoon.",
  "She bought three new books yesterday.",
  "What time does the train leave?",
  "The weather is really nice today.",
];
$("chips").innerHTML = EXAMPLES.map((t) => `<button data-t="${esc(t)}">${esc(t)}</button>`).join("");
$("chips").addEventListener("click", (e) => { const b = e.target.closest("button[data-t]"); if (b) $("sentence").value = b.dataset.t; });
// sentences of the lessons studied in this browser (saved by the study page, same site)
try {
  const opts = [];
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (!k.startsWith("dd:")) continue;
    const d = JSON.parse(localStorage.getItem(k));
    (d.S || []).forEach((s, n) => { if (s.t && s.t.split(" ").length >= 3) opts.push([`${d.title || k.slice(3)} · câu ${n + 1}`, s.t]); });
  }
  if (opts.length) {
    $("fromLesson").hidden = false;
    $("lessonSel").innerHTML = '<option value="">Chọn một câu trong bài đang học…</option>' +
      opts.map(([label, t], i) => `<option value="${i}">${esc(label)}: ${esc(t.slice(0, 60))}</option>`).join("");
    $("lessonSel").addEventListener("change", () => { const o = opts[+$("lessonSel").value]; if (o) $("sentence").value = o[1]; });
  }
} catch { /* no storage */ }
function say(lang) {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance($("sentence").value);
  u.lang = lang; u.rate = 0.9;
  const v = speechSynthesis.getVoices().find((x) => x.lang.replace("_", "-") === lang);
  if (v) u.voice = v;
  speechSynthesis.speak(u);
}
$("sayUS").addEventListener("click", () => say("en-US"));
$("sayUK").addEventListener("click", () => say("en-GB"));

/* ---------- 4. record ---------- */
let rec = null, timer = null;
$("rec").addEventListener("click", async () => {
  if (rec) { rec.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
    const chunks = [];
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = async () => {
      clearTimeout(timer);
      stream.getTracks().forEach((t) => t.stop());
      rec = null;
      $("rec").textContent = "Bấm để ghi âm";
      $("rec").classList.remove("on");
      const blob = new Blob(chunks, { type: chunks[0]?.type || "audio/webm" });
      $("mine").src = URL.createObjectURL(blob);
      $("mine").hidden = false;
      await score(await blob.arrayBuffer()).catch(fail);
    };
    rec.start();
    timer = setTimeout(() => rec && rec.stop(), 20000);
    $("rec").textContent = "Đang ghi… bấm để dừng";
    $("rec").classList.add("on");
    rstat("Đọc to câu ở bước 3 (tối đa 20 giây).");
  } catch (e) { fail(e); }
});
$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  $("mine").src = URL.createObjectURL(f);
  $("mine").hidden = false;
  await score(await f.arrayBuffer()).catch(fail);
});

/* ---------- 5. score ---------- */
async function score(buf) {
  const sentence = $("sentence").value.trim();
  if (!sentence) { rstat("Nhập câu cần đọc trước."); return; }
  rstat("Đang chấm…");
  const t0 = performance.now();
  const samples = await decodeToMono16k(buf);
  const t1 = performance.now();
  const r = await assessor.assess(samples, sentence);
  const last = { sentence, audioS: +(samples.length / 16000).toFixed(2), decodeMs: Math.round(t1 - t0),
    modelMs: Math.round(r.timings.model_ms), scoringMs: Math.round(r.timings.scoring_ms), totalMs: Math.round(performance.now() - t0),
    score: r.score == null ? null : Math.round(r.score),
    accuracy: r.scores?.accuracy == null ? null : Math.round(r.scores.accuracy),
    fluency: r.scores?.fluency == null ? null : Math.round(r.scores.fluency),
    prosody: r.scores?.prosodic == null ? null : Math.round(r.scores.prosodic),
    flagged: (r.differences.words || []).filter((w) => w.mispronounced).map((w) => w.word), reasons: r.reasons };
  (M.runs = M.runs || []).push(last);
  M.result = r;
  render(r, sentence, last);
  rstat(`Xong sau ${(last.totalMs / 1000).toFixed(1)} giây. Đọc lại bất cứ lúc nào.`);
}
const REASONS = [
  [/^not said: (.*)$/, (m) => "có vẻ chưa đọc: " + m[1]],
  [/the recording does not match the sentence/, () => "bản ghi không khớp với câu"],
  [/speech that is not in the sentence/, () => "có lời nói không nằm trong câu"],
  [/recording too quiet/, () => "ghi âm quá nhỏ"],
  [/recording clipped/, () => "ghi âm bị rè vì quá to"],
  [/recording too short/, () => "ghi âm quá ngắn"],
  [/recording noisy/, () => "nhiều tạp âm"],
];
const vnReason = (s) => { for (const [re, f] of REASONS) { const m = s.match(re); if (m) return f(m); } return s; };
function render(r, sentence, last) {
  $("result").hidden = false;
  const sc = r.scores || {};
  $("total").textContent = r.score == null ? "?" : Math.round(r.score);
  for (const k of ["accuracy", "fluency", "prosodic"]) $(k).textContent = sc[k] == null ? "?" : Math.round(sc[k]);
  const rs = r.reasons || [];
  $("reasons").hidden = !rs.length;
  $("reasons").textContent = rs.length ? "Điểm lần này có thể chưa đáng tin: " + rs.map(vnReason).join("; ") + "." : "";
  const words = r.differences.words || [];
  const byPos = new Map(words.map((w) => [w.position, w]));
  let pos = 0;
  $("words").innerHTML = sentence.split(/(\s+)/).map((tok) => {
    if (/^\s+$/.test(tok)) return tok;
    if (!/[\p{L}\p{N}]/u.test(tok)) return esc(tok);
    const w = byPos.get(pos++);
    const cls = w ? (w.mispronounced ? "bad" : "ok") : "";
    const tip = w ? `cần đọc /${w.expected.join("")}/, máy nghe /${w.actual.join("")}/` : "";
    return `<span class="w ${cls}" title="${esc(tip)}">${esc(tok)}</span>`;
  }).join("");
  const bad = words.filter((w) => w.mispronounced);
  $("details").innerHTML = bad.length ? bad.map((w) => {
    const ph = w.phones.filter((p) => p.confidence >= 0.5).map((p) => p.heard
      ? `<span class="ipa">/${esc(p.expected)}/</span> nghe thành <span class="ipa">/${esc(p.heard)}/</span>`
      : `không nghe thấy <span class="ipa">/${esc(p.expected)}/</span>`);
    const what = w.missing ? "có vẻ chưa đọc từ này" : (ph.join(", ") || "âm chưa rõ");
    return `<div><b>${esc(w.word)}</b> <span class="ipa">/${esc(w.expected.join(""))}/</span>: ${what}</div>`;
  }).join("") : "<div>Không có từ nào bị đánh dấu. Tốt lắm!</div>";
  $("timing").textContent = `${last.audioS} giây âm thanh · mô hình ${last.modelMs} ms · chấm ${last.scoringMs} ms · tổng ${last.totalMs} ms ` +
    `(${M.backend === "webgpu" ? "GPU" : "CPU"}, ${M.threads} luồng)`;
}

/* ---------- report ---------- */
$("copy").addEventListener("click", async () => {
  const out = { ...M };
  delete out.result;
  const text = "Số đo thử chấm phát âm\n" + JSON.stringify(out, null, 1);
  try { await navigator.clipboard.writeText(text); $("cStatus").textContent = "Đã sao chép, dán vào chat cho Claude."; }
  catch { $("cStatus").textContent = "Không sao chép được: chạm giữ để chọn đoạn số đo bên dưới."; $("timing").textContent = text; }
});
function fail(e) {
  console.error(e);
  M.error = String(e && e.message || e);
  const t = "Có lỗi: " + M.error;
  if (!assessor) { mstat(t); $("load").disabled = false; $("ep").disabled = false; } else rstat(t);
}
