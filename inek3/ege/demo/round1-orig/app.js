// ECG photo reader: static front end.
// Mock mode (default): answers come from contract/mock_responses.json and are stamped "Mock data".
// Live mode: set the endpoint with ?endpoint=https://... or, on a static HF Space, a Space
// variable ECG_ENDPOINT (read from window.huggingface.variables). Never commit the URL into the page,
// so the backend can move after the deadline without a push.
// Gallery items never call the backend: their outputs are stored in the JSON (real ones in production).
// The GPU is woken only on intent (a file was chosen), never by a page view.
// ?state=empty|waking|result|unreadable|down&example=<id> forces a state (for screenshots only).

(() => {
  "use strict";

  const params = new URLSearchParams(location.search);
  const spaceVars = (window.huggingface && window.huggingface.variables) || {};
  const ENDPOINT = (params.get("endpoint") || spaceVars.ECG_ENDPOINT || "").replace(/\/$/, "");
  const MODE = ENDPOINT ? "live" : "mock";
  const FORCED = params.get("state");
  const RATE_TOLERANCE = 10; // bpm, same as the eval
  const RETRY_EVERY_MS = 10000;
  const GIVE_UP_AFTER_MS = 6 * 60 * 1000;

  const LABELS = {
    rhythm: { SR: "Sinus rhythm", AFIB: "Atrial fibrillation", STACH: "Sinus tachycardia", SBRAD: "Sinus bradycardia" },
    superclass: { NORM: "Normal", MI: "Myocardial infarction", STTC: "ST/T change", CD: "Conduction disturbance", HYP: "Hypertrophy" },
  };
  const QUESTIONS = [
    { key: "rhythm", label: "Rhythm" },
    { key: "rate_bpm", label: "Heart rate" },
    { key: "superclass", label: "Diagnostic class" },
    { key: "intervals", label: "Intervals" },
  ];
  const STATUS_TEXT = {
    mock: "Mock data: no model connected",
    warm: "Model ready",
    cold: "Model asleep. It starts when you upload a photo.",
    starting: "Model starting on a GPU. The first answer takes a few minutes.",
    down: "Model offline. The examples still show their stored answers.",
  };

  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else n.setAttribute(k, v);
    }
    for (const kid of kids) if (kid != null) n.append(kid);
    return n;
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  let data = null;
  let current = null; // {kind: "example", item} | {kind: "upload", dataUrl}
  let timer = null;

  // ---------- backend ----------
  function setStatus(state) {
    $("status").dataset.state = state;
    $("status-text").textContent = STATUS_TEXT[state];
  }

  async function api(path, opts = {}) {
    return fetch(`${ENDPOINT}${path}`, { cache: "no-store", ...opts });
  }

  // Reads the backend state without waking the GPU.
  async function checkHealth() {
    if (MODE === "mock") { setStatus("mock"); return "mock"; }
    try {
      const j = await (await api("/v1/health")).json();
      const s = j.status === "warm" ? "warm" : "cold";
      setStatus(s);
      return s;
    } catch {
      setStatus("down");
      return "down";
    }
  }

  // Called when the visitor chooses a file: start the GPU while they look at the preview.
  async function wake() {
    if (MODE === "mock") return;
    try {
      const j = await (await api("/v1/wake", { method: "POST" })).json();
      setStatus(j.status === "warm" ? "warm" : "starting");
    } catch {
      setStatus("down");
    }
  }

  // ---------- gallery ----------
  function renderGallery(items) {
    const list = $("example-list");
    list.replaceChildren();
    for (const item of items) {
      const kind = { clean: "Clean print", photo: "Phone photo", unreadable: "Hard to read" }[item.style] || item.style;
      const btn = el("button", { class: "example", type: "button", "aria-pressed": "false", "data-id": item.id },
        el("img", { src: item.file, alt: "", loading: "lazy" }),
        el("span", {}, el("span", { class: "example-title", text: item.title }), el("span", { class: "example-kind", text: kind })));
      btn.addEventListener("click", () => selectExample(item));
      list.append(el("li", {}, btn));
    }
  }

  // An example shows its stored answers at once, with no backend call.
  function selectExample(item) {
    current = { kind: "example", item };
    document.querySelectorAll(".example").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === item.id)));
    showPreview(item.file, `${item.title}. Synthetic placeholder.`);
    $("read-btn").disabled = true;
    renderReading(item.response, false);
  }

  // ---------- upload ----------
  function showPreview(src, caption) {
    $("sheet-empty").hidden = true;
    const img = $("preview");
    img.src = src;
    img.alt = caption;
    img.hidden = false;
    $("sheet-caption").textContent = caption;
    $("sheet-caption").hidden = false;
  }

  async function takeFile(file) {
    if (!file || !file.type.startsWith("image/")) { showError("That file is not an image. Use a JPEG or PNG photo of the ECG."); return; }
    if (file.size > 15 * 1024 * 1024) { showError("That image is over 15 MB. Take the photo again at a lower resolution."); return; }
    const dataUrl = await downscale(file, 2048);
    current = { kind: "upload", dataUrl };
    document.querySelectorAll(".example").forEach((b) => b.setAttribute("aria-pressed", "false"));
    showPreview(dataUrl, "Your image");
    $("read-btn").disabled = false;
    resetReading();
    wake();
  }

  // Shrink large phone photos before upload. The backend resizes to the eval resolution anyway.
  function downscale(file, maxSide) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const s = Math.min(1, maxSide / Math.max(img.width, img.height));
        const c = document.createElement("canvas");
        c.width = Math.round(img.width * s);
        c.height = Math.round(img.height * s);
        c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
        URL.revokeObjectURL(img.src);
        resolve(c.toDataURL("image/jpeg", 0.9));
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }

  // ---------- reading ----------
  function resetReading() {
    clearInterval(timer);
    $("reading").dataset.state = "empty";
    $("reading-empty").hidden = false;
    $("reading-wait").hidden = true;
    $("reading-error").hidden = true;
    $("table-wrap").hidden = true;
    $("mock-stamp").hidden = true;
    $("stored-note").hidden = true;
  }

  function showWait(text, startedAt = performance.now()) {
    resetReading();
    $("reading").dataset.state = "wait";
    $("reading-empty").hidden = true;
    $("reading-wait").hidden = false;
    $("wait-text").textContent = text;
    const tick = () => { $("wait-seconds").textContent = String(Math.floor((performance.now() - startedAt) / 1000)); };
    tick();
    timer = setInterval(tick, 250);
  }

  function showError(msg) {
    resetReading();
    $("reading-empty").hidden = true;
    $("reading-error").textContent = msg;
    $("reading-error").hidden = false;
  }

  async function read() {
    if (!current || current.kind !== "upload") return;
    $("read-btn").disabled = true;
    const t0 = performance.now();
    try {
      let resp;
      if (MODE === "mock") {
        showWait("Reading the image with both models…", t0);
        await sleep(1400);
        resp = data.upload_fallback;
      } else {
        resp = await readLive(t0);
      }
      renderReading(resp, true);
    } catch (e) {
      const offline = e instanceof TypeError;
      if (offline) setStatus("down");
      showError(offline ? "The model server cannot be reached. The examples still show their stored answers." : e.message);
    } finally {
      $("read-btn").disabled = false;
    }
  }

  // POST the image; while the GPU boots the backend answers 503 "starting" and we retry.
  async function readLive(t0) {
    const body = JSON.stringify({ image_b64: current.dataUrl.split(",")[1], models: ["base", "ecg"] });
    showWait("Reading the image with both models…", t0);
    while (performance.now() - t0 < GIVE_UP_AFTER_MS) {
      const r = await api("/v1/read", { method: "POST", headers: { "content-type": "application/json" }, body });
      if (r.status === 503) {
        setStatus("starting");
        showWait("Starting the model on a GPU. This takes a few minutes the first time; later answers take seconds.", t0);
        await sleep(RETRY_EVERY_MS);
        continue;
      }
      if (r.status === 429) throw new Error("Too many requests right now. Try again in a minute.");
      if (!r.ok) throw new Error(`The model server answered ${r.status}. Try again, or open an example.`);
      setStatus("warm");
      return r.json();
    }
    throw new Error("The model did not start in 6 minutes. Try again later; the examples still show their stored answers.");
  }

  // ---------- rendering the comparison ----------
  function renderReading(resp, isUpload) {
    resetReading();
    $("reading").dataset.state = "result";
    $("reading-empty").hidden = true;
    $("table-wrap").hidden = false;
    $("mock-stamp").hidden = !resp.mock;
    let note = "";
    if (resp.mock && isUpload) note = "Mock mode shows the same canned answer for any upload.";
    else if (resp.stored) note = `Stored answers, generated ${resp.stored.generated_at} with adapter ${resp.stored.adapter_revision}.`;
    else if (resp.mock) note = "Stored answers for this example.";
    $("stored-note").textContent = note;
    $("stored-note").hidden = !note;

    const ref = resp.reference;
    const body = $("compare-body");
    body.replaceChildren();
    const base = resp.models.base, ecg = resp.models.ecg;
    for (const q of QUESTIONS) {
      const tr = el("tr", {}, el("th", { scope: "row", text: q.label }));
      tr.append(cell(base, q.key, ref, "base", "Base Glimmer 30B"));
      tr.append(cell(ecg, q.key, ref, "ecg", "Glimmer + ECG LoRA"));
      tr.append(refCell(ref, q.key));
      body.append(tr);
    }
    $("lat-base").textContent = fmtSec(base.latency_ms);
    $("lat-ecg").textContent = fmtSec(ecg.latency_ms);
    $("lat-base").dataset.label = "Base Glimmer 30B";
    $("lat-ecg").dataset.label = "Glimmer + ECG LoRA";
    $("ref-src").textContent = ref ? `Reference: ${ref.source}` : "";
  }

  function cell(model, key, ref, cls, colLabel) {
    const td = el("td", { class: cls, "data-label": colLabel });
    if (!model.readable) {
      if (key === "rhythm") {
        const why = model.answers.rhythm && model.answers.rhythm.rationale;
        td.append(el("div", { class: "cant" }, el("strong", { text: "Can't read this image" }), el("p", { text: why || "" })));
      } else {
        td.append(el("span", { class: "muted", text: "Not answered" }));
      }
      return td;
    }
    const a = model.answers[key];
    if (key === "intervals") {
      if (!a) { td.append(el("span", { class: "muted", text: cls === "base" ? "Not asked" : "Not reported" })); return td; }
      td.append(el("span", { class: "answer num small" }, `${a.pr_ms} / ${a.qrs_ms} / ${a.qt_ms}`, el("span", { class: "unit", text: "ms" })));
      td.append(el("span", { class: "answer-long", text: `PR / QRS / QT, axis ${a.axis_deg}°` }));
      return td;
    }
    if (!a || a.answer == null) { td.append(el("span", { class: "muted", text: "No parseable answer" })); return td; }

    if (key === "rate_bpm") {
      td.append(el("span", { class: "answer num" }, String(a.answer), el("span", { class: "unit", text: "bpm" })));
    } else {
      td.append(el("span", { class: "answer", text: a.answer }));
      const long = (LABELS[key] || {})[a.answer];
      if (long) td.append(el("span", { class: "answer-long", text: long }));
    }
    const v = verdict(key, a.answer, ref);
    if (v) {
      td.append(el("span", { class: `verdict ${v.hit ? "hit" : "miss"}`, text: v.text }));
      if (!v.hit) td.classList.add("differs");
    }
    if (a.option_probs) td.append(probs(a.option_probs));
    if (a.rationale) td.append(el("details", { class: "why" }, el("summary", { text: "Why" }), el("p", { text: a.rationale })));
    return td;
  }

  function verdict(key, answer, ref) {
    if (!ref || ref[key] == null) return null;
    if (key === "rate_bpm") {
      const d = Math.abs(answer - ref.rate_bpm);
      return d <= RATE_TOLERANCE ? { hit: true, text: `Within ${RATE_TOLERANCE} bpm` } : { hit: false, text: `Off by ${d} bpm` };
    }
    return answer === ref[key] ? { hit: true, text: "Matches reference" } : { hit: false, text: "Differs from reference" };
  }

  // Top three options only; the rest add height, not information.
  function probs(p) {
    const wrap = el("div", { class: "probs", role: "group", "aria-label": "Answer probabilities" });
    Object.entries(p).sort((x, y) => y[1] - x[1]).slice(0, 3).forEach(([k, v]) => {
      const bar = el("span", { class: "prob-bar" }, el("span", { style: `width:${Math.round(v * 100)}%` }));
      wrap.append(el("div", { class: "prob" }, el("span", { text: k }), bar, el("span", { class: "prob-v", text: `${Math.round(v * 100)}%` })));
    });
    wrap.append(el("span", { class: "probs-src", text: "Top 3, from the answer token's probabilities" }));
    return wrap;
  }

  function refCell(ref, key) {
    const td = el("td", { class: "ref", "data-label": "Reference" });
    if (!ref) { td.append(el("span", { class: "muted", text: key === "rhythm" ? "None for uploads" : "" })); return td; }
    const v = ref[key];
    if (key === "intervals" || v == null) {
      td.append(el("span", { class: "muted", text: key === "superclass" ? "None (synthetic sheet)" : "None" }));
      return td;
    }
    if (key === "rate_bpm") td.append(el("span", { class: "answer num" }, String(v), el("span", { class: "unit", text: "bpm" })));
    else {
      td.append(el("span", { class: "answer", text: v }));
      const long = (LABELS[key] || {})[v];
      if (long) td.append(el("span", { class: "answer-long", text: long }));
    }
    return td;
  }

  const fmtSec = (ms) => (ms == null ? "" : `${(ms / 1000).toFixed(1)} s`);

  // ---------- wiring ----------
  function wire() {
    $("read-btn").addEventListener("click", read);
    $("upload-btn").addEventListener("click", () => $("file-input").click());
    $("camera-btn").addEventListener("click", () => $("camera-input").click());
    $("file-input").addEventListener("change", (e) => takeFile(e.target.files[0]));
    $("camera-input").addEventListener("change", (e) => takeFile(e.target.files[0]));
    const sheet = $("sheet");
    ["dragenter", "dragover"].forEach((t) => sheet.addEventListener(t, (e) => { e.preventDefault(); sheet.classList.add("dragging"); }));
    ["dragleave", "drop"].forEach((t) => sheet.addEventListener(t, (e) => { e.preventDefault(); sheet.classList.remove("dragging"); }));
    sheet.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
    window.addEventListener("paste", (e) => {
      const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
      if (f) takeFile(f);
    });
  }

  // Screenshot helper: puts the page in a given state without a backend.
  function forceState(state) {
    const byId = (id) => data.gallery.find((g) => g.id === id) || data.gallery[0];
    const ex = byId(params.get("example") || (state === "unreadable" ? "sinus-80-glare" : "sinus-72-clean"));
    if (state === "empty") return;
    if (state === "waking") {
      current = { kind: "upload", dataUrl: ex.file };
      showPreview(ex.file, "Your image");
      setStatus("starting");
      showWait("Starting the model on a GPU. This takes a few minutes the first time; later answers take seconds.", performance.now() - 74000);
      clearInterval(timer);
    } else if (state === "down") {
      setStatus("down");
      selectExample(ex);
    } else {
      selectExample(ex);
    }
  }

  async function init() {
    wire();
    try {
      // Real stored outputs win when present; the mock file is the prototype's stand-in.
      const r = await fetch("contract/stored_outputs.json");
      data = r.ok ? await r.json() : await (await fetch("contract/mock_responses.json")).json();
    } catch {
      showError("Could not load the examples. Serve this folder over HTTP: python3 -m http.server");
      return;
    }
    renderGallery(data.gallery);
    await checkHealth();
    if (FORCED) forceState(FORCED);
  }

  init();
})();
