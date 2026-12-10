// ECG photo reader: static front end (no build step). Contract: contract/schema.md (ecg-read/v1).
// Data: contract/stored_outputs.json (real outputs, once they exist), else contract/mock_outputs.json (invented,
// stamped). ?data=stub shows contract/stub_outputs.json (real request path, stub answers).
// Live uploads: endpoint from ?endpoint=... or the static Space variable ECG_ENDPOINT (window.huggingface.variables).
// The GPU is woken only on intent (a file was chosen), never by a page view; gallery clicks never call the backend.
// ?state=empty|waking|down|resting&example=<id> forces a state, for screenshots only.

(() => {
  "use strict";

  const params = new URLSearchParams(location.search);
  const spaceVars = (window.huggingface && window.huggingface.variables) || {};
  const ENDPOINT = (params.get("endpoint") || spaceVars.ECG_ENDPOINT || "").replace(/\/$/, "");
  const LIVE = Boolean(ENDPOINT);
  const FORCED = params.get("state");
  const RETRY_EVERY_MS = 10000;
  const GIVE_UP_AFTER_MS = 8 * 60 * 1000;
  const HR_TOLERANCE = 10; // bpm

  const RHYTHMS = ["SR", "AFIB", "STACH", "SBRAD"];
  const SUPER = ["NORM", "MI", "STTC", "CD", "HYP"];
  const NAMES = {
    SR: "Sinus rhythm", AFIB: "Atrial fibrillation", STACH: "Sinus tachycardia", SBRAD: "Sinus bradycardia",
    NORM: "Normal ECG", MI: "Myocardial infarction", STTC: "ST/T change", CD: "Conduction disturbance", HYP: "Hypertrophy",
  };
  const KIND = { clean: "Clean print", photo: "Photo style", hard: "Hard to read", blank: "No ECG" };
  const STATUS_TEXT = {
    mock: "Example answers only. Uploads are off.",
    cold: "Model asleep. It starts when you add a photo.",
    starting: "Model starting on a GPU. This takes a few minutes.",
    warm: "Model ready",
    resting: "Model resting for today. The examples still work.",
    down: "Model offline. The examples still work.",
  };
  const CALLOUT = {
    hard: "This photo was blurred, darkened and cropped on purpose. The model has no way to say it cannot read an image: " +
      "it was trained to always give nine answers. Treat both readings of an image like this as noise.",
    blank: "There is no ECG on this page. Any answer here comes from the question alone. " +
      "The evaluation runs the same blank-page check on every model.",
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

  // ---------------- backend ----------------
  function setStatus(state) {
    $("status").dataset.state = state;
    $("status-text").textContent = STATUS_TEXT[state];
  }
  const api = (path, opts = {}) => fetch(`${ENDPOINT}${path}`, { cache: "no-store", ...opts });

  async function checkHealth() {
    if (!LIVE) { setStatus("mock"); return; }
    try {
      const j = await (await api("/v1/health")).json();
      setStatus(STATUS_TEXT[j.status] ? j.status : "cold");
    } catch { setStatus("down"); }
  }

  async function wake() {
    if (!LIVE) return;
    try {
      const j = await (await api("/v1/wake", { method: "POST" })).json();
      setStatus(STATUS_TEXT[j.status] ? j.status : "starting");
    } catch { setStatus("down"); }
  }

  // ---------------- gallery ----------------
  function renderGallery(items) {
    const list = $("example-list");
    list.replaceChildren();
    for (const item of items) {
      const sub = item.ecg_id ? `${KIND[item.kind] || item.kind} · PTB-XL ${item.ecg_id}` : KIND[item.kind] || item.kind;
      const btn = el("button", { class: "example", type: "button", "aria-pressed": "false", "data-id": item.id },
        el("img", { src: item.thumb, alt: "", loading: "lazy", width: "336", height: "261" }),
        el("span", {}, el("span", { class: "example-title", text: item.title }), el("span", { class: "example-kind", text: sub })));
      btn.addEventListener("click", () => selectExample(item, true));
      list.append(el("li", {}, btn));
    }
  }

  function altFor(item) {
    if (item.kind === "blank") return "A blank white page with no ECG.";
    const style = { clean: "Clean 12-lead ECG print", photo: "Photo-style 12-lead ECG print with creases and shading", hard: "Blurred, dark, cropped photo of a 12-lead ECG print" }[item.kind];
    return `${style}, PTB-XL record ${item.ecg_id}.`;
  }

  function selectExample(item, focus) {
    current = { kind: "example", item };
    document.querySelectorAll(".example").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === item.id)));
    showPreview(item.display, altFor(item), `${item.title}${item.ecg_id ? ` · PTB-XL ${item.ecg_id}` : ""}`);
    $("read-btn").disabled = true;
    renderReading(item.response, { item });
    if (focus && window.matchMedia("(max-width: 860px)").matches) $("reading").focus({ preventScroll: false });
  }

  // ---------------- upload ----------------
  function showPreview(src, alt, caption) {
    $("sheet-empty").hidden = true;
    const img = $("preview");
    img.src = src;
    img.alt = alt;
    img.hidden = false;
    $("sheet-caption").textContent = caption;
    $("sheet-caption").hidden = false;
  }

  async function takeFile(file) {
    if (!file) return;
    if (!/^image\/(jpeg|png)$/.test(file.type)) { showError("Use a JPEG or PNG photo of the ECG."); return; }
    if (file.size > 25 * 1024 * 1024) { showError("That image is over 25 MB. Take the photo again at a lower resolution."); return; }
    let dataUrl;
    try { dataUrl = await downscale(file, 2400); } catch { showError("That image could not be opened. Try a JPEG or PNG."); return; }
    current = { kind: "upload", dataUrl };
    document.querySelectorAll(".example").forEach((b) => b.setAttribute("aria-pressed", "false"));
    showPreview(dataUrl, "Your uploaded image.", "Your image");
    $("read-btn").disabled = !LIVE;
    resetReading();
    if (!LIVE) showError("Uploads are off in this preview: no model server is connected. The examples show stored answers.");
    wake();
  }

  // Browsers apply EXIF rotation when drawing, so the pixels sent are upright. The server pads to 2016x1568.
  function downscale(file, maxSide) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const s = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
        const c = document.createElement("canvas");
        c.width = Math.round(img.naturalWidth * s);
        c.height = Math.round(img.naturalHeight * s);
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#fff";
        ctx.fillRect(0, 0, c.width, c.height);
        ctx.drawImage(img, 0, 0, c.width, c.height);
        URL.revokeObjectURL(img.src);
        resolve(c.toDataURL("image/jpeg", 0.92));
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }

  // ---------------- reading states ----------------
  function resetReading() {
    clearInterval(timer);
    $("reading").dataset.state = "empty";
    for (const id of ["reading-wait", "wait-why", "reading-error", "result", "mock-stamp", "stored-note", "callout"]) $(id).hidden = true;
    $("reading-empty").hidden = false;
  }

  function showWait(text, startedAt, why) {
    resetReading();
    $("reading").dataset.state = "wait";
    $("reading-empty").hidden = true;
    $("reading-wait").hidden = false;
    $("wait-why").hidden = !why;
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
    if (!current || current.kind !== "upload" || !LIVE) return;
    $("read-btn").disabled = true;
    const t0 = performance.now();
    try {
      const resp = await readLive(t0);
      renderReading(resp, {});
      $("reading").focus();
    } catch (e) {
      const offline = e instanceof TypeError;
      if (offline) setStatus("down");
      showError(offline ? "The model server cannot be reached. The examples still show their stored answers." : e.message);
    } finally {
      $("read-btn").disabled = false;
    }
  }

  async function readLive(t0) {
    const body = JSON.stringify({ image_b64: current.dataUrl });
    showWait("Reading the image with both models…", t0, false);
    $("reading").scrollIntoView({ block: "start", behavior: "smooth" });
    while (performance.now() - t0 < GIVE_UP_AFTER_MS) {
      const r = await api("/v1/read", { method: "POST", headers: { "content-type": "application/json" }, body });
      if (r.status === 503) {
        setStatus("starting");
        showWait("Starting the model on a GPU…", t0, true);
        await sleep(RETRY_EVERY_MS);
        continue;
      }
      if (r.status === 429) {
        const j = await r.json().catch(() => ({}));
        if (j.status === "resting") { setStatus("resting"); throw new Error("The demo has used today's GPU budget. The examples still show stored answers. Try again tomorrow."); }
        throw new Error("Too many readings from your connection. Wait a minute and try again.");
      }
      if (r.status === 422) throw new Error("The server could not open that image. Use a JPEG or PNG under 8 MB.");
      if (!r.ok) throw new Error(`The model server answered ${r.status}. Try again, or open an example.`);
      setStatus("warm");
      return r.json();
    }
    throw new Error("The model did not start in 8 minutes. Try again later. The examples still show stored answers.");
  }

  // ---------------- the comparison ----------------
  function truthOf(ref) {
    if (!ref) return null;
    const s = new Set([...(ref.rhythms || []), ...(ref.superclasses || [])]);
    return Object.fromEntries([...RHYTHMS, ...SUPER].map((n) => [n, s.has(n)]));
  }

  function renderReading(resp, { item }) {
    resetReading();
    $("reading").dataset.state = "result";
    $("reading-empty").hidden = true;
    $("result").hidden = false;
    $("mock-stamp").hidden = !resp.mock;
    let note = "";
    if (resp.stored && resp.stored.generated_at) note = `Stored answers, generated ${resp.stored.generated_at} with ${resp.stored.adapter} on ${resp.stored.gpu}.`;
    else if (resp.stored && resp.stored.source) note = `Real request path, stub model server (${resp.stored.source}).`;
    else if (resp.mock) note = "These invented answers exercise the page. Real answers replace them before judging.";
    $("stored-note").textContent = note;
    $("stored-note").hidden = !note;
    const kind = item && item.kind;
    $("callout").textContent = CALLOUT[kind] || "";
    $("callout").hidden = !CALLOUT[kind];

    const ref = resp.reference;
    const truth = truthOf(ref);
    const base = resp.models.base, ecg = resp.models.ecg;
    $("ref-head").hidden = !ref;
    document.querySelector(".compare").classList.toggle("no-ref", !ref);

    const body = $("compare-body");
    body.replaceChildren();
    body.append(groupRow("Rhythm"));
    for (const n of RHYTHMS) body.append(statementRow(n, base, ecg, truth));
    body.append(groupRow("Diagnostic class"));
    for (const n of SUPER) body.append(statementRow(n, base, ecg, truth));
    body.append(groupRow("Summary lines"));
    body.append(rateRow(base, ecg, ref, resp.request));
    body.append(boxedRow(base, ecg, ref));
    body.append(timeRow(base, ecg));

    $("tally").textContent = truth ? tally(base, ecg, truth) : "No reference label for this image.";
    $("raw-base").textContent = base.content || "(empty)";
    $("raw-ecg").textContent = ecg.content || "(empty)";
    $("reasoning-box").hidden = !base.reasoning;
    $("reasoning-base").textContent = base.reasoning || "";
    renderHow(resp.request);
  }

  function tally(base, ecg, truth) {
    const count = (m) => Object.keys(truth).filter((n) => m.statements[n] && m.statements[n].answer === truth[n]).length;
    return `Statements matching the reference: base ${count(base)} of 9, fine-tuned ${count(ecg)} of 9.`;
  }

  function groupRow(label) {
    return el("tr", { class: "group" }, el("th", { scope: "rowgroup", colspan: "4", text: label }));
  }

  function statementRow(n, base, ecg, truth) {
    const tr = el("tr", {}, el("th", { scope: "row" }, el("span", { class: "code", text: n }), el("span", { class: "name", text: NAMES[n] })));
    tr.append(ynCell(base.statements[n], truth && truth[n], "base", "Base"));
    tr.append(ynCell(ecg.statements[n], truth && truth[n], "ecg", "Fine-tuned"));
    if (truth) tr.append(el("td", { class: "ref", "data-label": "Reference" }, el("span", { class: "yn", text: truth[n] ? "yes" : "no" })));
    return tr;
  }

  function ynCell(s, truth, cls, label) {
    const td = el("td", { class: cls, "data-label": label });
    if (!s || s.answer == null) { td.append(el("span", { class: "muted", text: "No line" })); return td; }
    const word = s.answer ? "yes" : "no";
    const miss = truth != null && s.answer !== truth;
    const yn = el("span", { class: `yn${miss ? " miss" : ""}`, text: word });
    if (miss) yn.append(el("span", { class: "visually-hidden", text: " (differs from reference)" }));
    td.append(yn);
    if (s.p_yes != null) {
      const pct = Math.round(s.p_yes * 100);
      td.append(el("span", { class: "pbar", role: "img", "aria-label": `Probability of yes ${pct}%` },
        el("span", { class: "pbar-track" }, el("span", { class: "pbar-fill", style: `width:${pct}%` })),
        el("span", { class: "pbar-v", text: `${pct}%` })));
    }
    return td;
  }

  function rateRow(base, ecg, ref, request) {
    const tr = el("tr", {}, el("th", { scope: "row" }, el("span", { class: "code", text: "Rate" }), el("span", { class: "name", text: "Heart rate, bpm" })));
    const asked = !request || request.with_heart_rate;
    for (const [m, cls, label] of [[base, "base", "Base"], [ecg, "ecg", "Fine-tuned"]]) {
      const td = el("td", { class: cls, "data-label": label });
      if (!asked) td.append(el("span", { class: "muted", text: "Not asked" }));
      else if (m.heart_rate == null) td.append(el("span", { class: "muted", text: "No line" }));
      else {
        const off = ref && ref.heart_rate != null ? Math.abs(m.heart_rate - ref.heart_rate) : null;
        const miss = off != null && off > HR_TOLERANCE;
        td.append(el("span", { class: `num${miss ? " miss" : ""}`, text: String(Math.round(m.heart_rate)) }));
        if (off != null) td.append(el("span", { class: `delta${miss ? " miss" : ""}`, text: off === 0 ? "exact" : `off by ${Math.round(off)}` }));
      }
      tr.append(td);
    }
    if (ref) tr.append(el("td", { class: "ref", "data-label": "Reference" }, el("span", { class: "num", text: ref.heart_rate != null ? String(ref.heart_rate) : "—" })));
    return tr;
  }

  function boxedRow(base, ecg, ref) {
    const tr = el("tr", {}, el("th", { scope: "row" }, el("span", { class: "code", text: "Boxed" }), el("span", { class: "name", text: "Classes present" })));
    const refSet = ref ? SUPER.filter((c) => (ref.superclasses || []).includes(c)) : null;
    for (const [m, cls, label] of [[base, "base", "Base"], [ecg, "ecg", "Fine-tuned"]]) {
      const td = el("td", { class: cls, "data-label": label });
      if (!m.boxed) td.append(el("span", { class: "muted", text: m.complete ? "—" : "Incomplete answer" }));
      else {
        const same = refSet && m.boxed.join() === refSet.join();
        td.append(el("span", { class: `boxed${refSet && !same ? " miss" : ""}`, text: m.boxed.join(", ") || "none" }));
      }
      tr.append(td);
    }
    if (ref) tr.append(el("td", { class: "ref", "data-label": "Reference" }, el("span", { class: "boxed", text: refSet.join(", ") })));
    return tr;
  }

  function timeRow(base, ecg) {
    const tr = el("tr", { class: "time" }, el("th", { scope: "row" }, el("span", { class: "name", text: "Time to answer" })));
    for (const [m, cls, label] of [[base, "base", "Base"], [ecg, "ecg", "Fine-tuned"]]) {
      tr.append(el("td", { class: cls, "data-label": label }, el("span", { class: "lat", text: m.latency_ms != null ? `${(m.latency_ms / 1000).toFixed(1)} s` : "" })));
    }
    if (!document.querySelector(".compare").classList.contains("no-ref")) tr.append(el("td", { class: "ref" }));
    return tr;
  }

  function renderHow(q) {
    const dl = $("how");
    dl.replaceChildren();
    if (!q) return;
    const rows = [
      ["Models", `${q.base_model} as is and with our LoRA${q.adapter ? ` (${q.adapter})` : ""}`],
      ["Image", `resized to ${q.image_size.join(" × ")} px, the training size`],
      ["Decoding", `temperature ${q.temperature}, reasoning strength ${q.reasoning_effort}, up to ${q.max_tokens} tokens`],
      ["System message", q.system_message == null ? "none, as in training" : q.system_message],
      ["Request contract", q.contract_sha],
    ];
    for (const [k, v] of rows) dl.append(el("dt", { text: k }), el("dd", { text: v }));
    $("question-text").textContent = q.question;
  }

  // ---------------- wiring ----------------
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

  function forceState(state) {
    const ex = data.gallery.find((g) => g.id === params.get("example")) || data.gallery[0];
    if (state === "waking") {
      current = { kind: "upload", dataUrl: ex.display };
      showPreview(ex.display, "Your uploaded image.", "Your image");
      setStatus("starting");
      showWait("Starting the model on a GPU…", performance.now() - 74000, true);
      clearInterval(timer);
    } else if (state === "down" || state === "resting") {
      setStatus(state);
      selectExample(ex, false);
    } else if (state !== "empty") {
      selectExample(ex, false);
    }
  }

  async function load(name) {
    const r = await fetch(`contract/${name}`, { cache: "no-store" });
    if (!r.ok) throw new Error(name);
    return r.json();
  }

  async function init() {
    wire();
    try {
      data = params.get("data") === "stub" ? await load("stub_outputs.json")
        : await load("stored_outputs.json").catch(() => load("mock_outputs.json"));
    } catch {
      showError("Could not load the examples. Serve this folder over HTTP, e.g. python3 -m http.server");
      return;
    }
    renderGallery(data.gallery);
    await checkHealth();
    if (FORCED && !(LIVE && FORCED === "down")) forceState(FORCED);
    else if (FORCED === "down") forceState("down");
  }

  init();
})();
