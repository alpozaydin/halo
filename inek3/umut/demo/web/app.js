// ECG Reader page. No build step, no dependency but upload.js (inek3/ege/demo/upload.js, served next to this file).
// The API is the one inek3/ege/demo/backend/ecg_demo_core.make_api serves, on this page's own origin:
//   GET /v1/health   {status: warm | starting | cold | resting}      never wakes the GPU
//   POST /v1/wake    starts the GPU if it sleeps
//   POST /v1/read    {image_b64} -> {models: {base, ecg}, request}    503 while the GPU starts, 429 when resting
// Model text never goes through innerHTML: every node below is built with textContent.
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const U = window.ECGUpload;
  const params = new URLSearchParams(location.search);
  const API = (params.get("endpoint") || "").replace(/\/$/, ""); // empty: same origin
  const MAX_SIDE = 2400; // px; the server resizes to 2016 x 1568
  const RETRY_MS = 10000;
  const GIVE_UP_MS = 25 * 60 * 1000;
  const COLD_HINT = "3 to 4 minutes"; // measured Dec 13 on an A100-80GB: vLLM is ready 188 s after the container starts

  const RHYTHMS = ["SR", "AFIB", "STACH", "SBRAD"];
  const GROUPS = ["NORM", "MI", "STTC", "CD", "HYP"];
  const LABEL = {
    SR: "Sinus rhythm", AFIB: "Atrial fibrillation", STACH: "Sinus tachycardia", SBRAD: "Sinus bradycardia",
    NORM: "Normal ECG", MI: "Myocardial infarction", STTC: "ST/T change", CD: "Conduction disturbance", HYP: "Hypertrophy",
  };
  const lower = (n) => (n === "NORM" ? "normal ECG" : n === "STTC" ? "ST/T change" : LABEL[n].toLowerCase());
  const STATUS_TEXT = {
    warm: "Model awake",
    cold: `Model asleep. The first interpretation wakes it (${COLD_HINT}).`,
    starting: "Model waking up…",
    resting: "Today's GPU budget is used. The test ECGs below still open.",
    down: "Model server unreachable. The test ECGs below still open.",
    unknown: "Checking the model…",
  };

  const reader = $("reader");
  let current = null; // {kind: "upload", canvas, turns, dataUrl} | {kind: "example", item}
  let shown = { resp: null, item: null, model: "ecg", note: "" };
  let status = "unknown";
  let timer = null;

  const el = (tag, props = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k.startsWith("data-") || k.startsWith("aria-") || k === "type" || k === "role") n.setAttribute(k, v);
      else n[k] = v;
    }
    for (const kid of kids) if (kid != null) n.append(kid);
    return n;
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const api = (path, opts = {}) => fetch(`${API}${path}`, { cache: "no-store", ...opts });
  const setState = (s) => { reader.dataset.state = s; };

  // ---------------- model status ----------------
  function setStatus(s) {
    status = STATUS_TEXT[s] ? s : "unknown";
    $("status").dataset.status = status;
    $("status-text").textContent = STATUS_TEXT[status];
  }

  async function health() {
    try {
      const r = await api("/v1/health");
      if (!r.ok) throw new Error(String(r.status));
      setStatus((await r.json()).status);
    } catch {
      setStatus("down");
    }
  }

  // Start the GPU as soon as an image is chosen, so it boots while the visitor looks at the preview.
  async function wake() {
    if (status === "warm" || status === "resting" || status === "down") return;
    try {
      const r = await api("/v1/wake", { method: "POST" });
      const j = await r.json().catch(() => ({}));
      if (j.status) setStatus(j.status);
    } catch { /* the read reports it */ }
    watchBoot();
  }

  let watching = false;
  async function watchBoot() {
    if (watching) return;
    watching = true;
    while (status === "starting" && reader.dataset.state === "preview") {
      await sleep(RETRY_MS);
      if (reader.dataset.state === "preview") await health();
    }
    watching = false;
  }

  // ---------------- choosing an image ----------------
  const touch = window.matchMedia && window.matchMedia("(pointer: coarse)").matches;
  function pick(kind) {
    const input = kind === "camera" && touch ? $("file-camera") : $("file-any");
    input.value = "";
    input.click();
  }

  // An unusable file leaves the page as it was, with a line of explanation in the drop zone.
  function showEmptyError(msg) {
    const t = document.querySelector(".drop-sub");
    t.textContent = msg;
    t.style.color = "var(--clay)";
  }

  async function takeFile(file) {
    if (!file) return;
    if (!U.looksLikeImage(file.name, file.type)) return refuse("That file is not an image. Use a photograph or a scan of the ECG.");
    if (file.size > 25 * 1024 * 1024) return refuse("That image is over 25 MB. Take the photograph again at a lower resolution.");
    let canvas;
    try {
      const img = await decode(file);
      const auto = await U.browserAppliesOrientation();
      const o = auto ? 1 : U.exifOrientation(await file.slice(0, 131072).arrayBuffer());
      canvas = U.drawUpright(img, img.naturalWidth, img.naturalHeight, o, MAX_SIDE);
    } catch {
      return refuse(U.isHeic(file.name, file.type)
        ? "This browser cannot open HEIC photographs. Use Safari, or save the photograph as JPEG and choose it again."
        : "That image could not be opened. Use a JPEG, PNG or WebP image.");
    }
    current = { kind: "upload", canvas, turns: 0, dataUrl: null };
    markExample(null);
    showUpload();
    setState("preview");
    reader.scrollIntoView({ block: "start", behavior: "smooth" });
    wake();
  }

  function refuse(msg) {
    current = null;
    markExample(null);
    setState("empty");
    showEmptyError(msg);
  }

  function decode(file) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => { URL.revokeObjectURL(url); img.naturalWidth ? resolve(img) : reject(new Error("empty")); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("decode")); };
      img.src = url;
    });
  }

  function showUpload() {
    const c = U.turnCanvas(current.canvas, current.turns);
    current.dataUrl = c.toDataURL("image/jpeg", 0.92);
    $("preview").src = current.dataUrl;
    $("preview").alt = "Your image, as the model gets it";
    $("sheet-caption").textContent = "Your image, as the model gets it.";
    $("portrait-hint").hidden = !(c.height > c.width * 1.05);
  }

  function reset() {
    current = null;
    shown = { resp: null, item: null, model: "ecg", note: "" };
    markExample(null);
    clearInterval(timer);
    const t = document.querySelector(".drop-sub");
    t.textContent = "or";
    t.style.color = "";
    setState("empty");
    health();
  }

  // ---------------- reading ----------------
  function working(title, text, t0) {
    $("work-title").textContent = title;
    $("work-text").textContent = text;
    clearInterval(timer);
    const tick = () => {
      const s = Math.round((performance.now() - t0) / 1000);
      $("work-time").textContent = s < 5 ? "" : `Waiting for ${s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`}.`;
    };
    tick();
    timer = setInterval(tick, 1000);
    setState("working");
  }

  async function read() {
    if (!current || current.kind !== "upload") return;
    const t0 = performance.now();
    const body = JSON.stringify({ image_b64: current.dataUrl });
    const reading = () => working("Interpreting…", "Base Glimmer and Glimmer-ECG are both interpreting the image. This takes a few seconds.", t0);
    const waking = () => working("Waking the model", `The GPU was asleep, and loading a 30-billion-parameter model takes ${COLD_HINT}. Your image is interpreted as soon as it is up. You can leave this page open.`, t0);
    status === "warm" ? reading() : waking();
    try {
      while (performance.now() - t0 < GIVE_UP_MS) {
        const sent = performance.now();
        const r = await api("/v1/read", { method: "POST", headers: { "content-type": "application/json" }, body });
        if (r.status === 503) { setStatus("starting"); waking(); await sleep(RETRY_MS); continue; }
        if (r.status === 429) {
          const j = await r.json().catch(() => ({}));
          if (j.status === "resting") { setStatus("resting"); throw new Error("The demo has used today's GPU budget. The test ECGs below still open. Try again tomorrow."); }
          throw new Error("Too many interpretations from your connection. Wait a minute and try again.");
        }
        if (r.status === 422) throw new Error("The server could not open that image. Use a JPEG or PNG under 8 MB.");
        if (!r.ok) throw new Error("The model server failed on this image. Try again, or open a test ECG below.");
        const resp = await r.json();
        setStatus("warm");
        clearInterval(timer);
        const secs = ((performance.now() - sent) / 1000).toFixed(1);
        show(resp, null, `Interpreted live in ${secs} s`);
        return;
      }
      throw new Error("The model did not start in time. Try again later. The test ECGs below still open.");
    } catch (e) {
      clearInterval(timer);
      if (e instanceof TypeError) setStatus("down");
      $("error-text").textContent = e instanceof TypeError ? "The model server cannot be reached. The test ECGs below still open." : e.message;
      setState("error");
    }
  }

  // ---------------- the result ----------------
  const yes = (read, n) => read.statements[n] && read.statements[n].answer === true;
  const truthOf = (ref) => {
    if (!ref) return null;
    const s = new Set([...(ref.rhythms || []), ...(ref.superclasses || [])]);
    return Object.fromEntries([...RHYTHMS, ...GROUPS].map((n) => [n, s.has(n)]));
  };
  const matches = (read, truth) => [...RHYTHMS, ...GROUPS].filter((n) => read.statements[n].answer === truth[n]).length;
  const rate = (read) => (read.measurements && read.measurements.heart_rate_bpm != null ? read.measurements.heart_rate_bpm : read.heart_rate);

  function headline(read) {
    if (read.abstained) return "The model abstained from interpreting this image.";
    const rh = RHYTHMS.filter((n) => yes(read, n)).map((n) => LABEL[n]);
    const hr = rate(read);
    const head = rh.length ? rh.join(" and ").replace(/ and S/g, " and s") : "No rhythm named";
    return `${head}${hr != null ? ` at ${Math.round(hr)} bpm` : ""}.`;
  }

  function subline(read) {
    if (read.abstained) return read.abstain_line ? `Its output: “${read.abstain_line}”` : "";
    const dx = GROUPS.filter((n) => yes(read, n));
    if (!dx.length) return "No diagnosis group named.";
    if (dx.length === 1 && dx[0] === "NORM") return "Classified as a normal ECG.";
    return `Diagnosis groups: ${dx.map(lower).join(", ")}.`;
  }

  function show(resp, item, note) {
    shown = { resp, item, model: "ecg", note };
    render();
    setState("result");
    $("result").focus({ preventScroll: true });
    reader.scrollIntoView({ block: "start", behavior: "smooth" });
  }

  function render() {
    const { resp, item, model, note } = shown;
    const read = resp.models[model];
    const other = resp.models[model === "ecg" ? "base" : "ecg"];
    const truth = truthOf(resp.reference);
    for (const m of ["ecg", "base"]) $(`tab-${m}`).setAttribute("aria-selected", String(m === model));
    $("source-note").textContent = note;
    $("verdict").textContent = headline(read);
    $("verdict-sub").textContent = subline(read);

    // measurements
    const ms = read.measurements || {};
    const ref = resp.reference;
    const tiles = [
      ["Heart rate", rate(read) != null ? Math.round(rate(read)) : null, "bpm", ref && ref.heart_rate != null ? `label ${Math.round(ref.heart_rate)}` : null,
        ref && ref.heart_rate != null && rate(read) != null && Math.abs(rate(read) - ref.heart_rate) > 5],
      ["P waves", ms.p_waves || null, "", null, false],
      ["QRS duration", ms.qrs_duration_ms != null ? Math.round(ms.qrs_duration_ms) : null, "ms", null, false],
      ["QRS axis", ms.qrs_axis_deg != null ? Math.round(ms.qrs_axis_deg) : null, "°", null, false],
    ];
    $("measures").replaceChildren(...tiles.map(([name, value, unit, sub, off]) =>
      el("div", {}, el("dt", { text: name }),
        el("dd", { class: off ? "off" : "" }, value == null ? "–" : String(value), value != null && unit ? el("small", { text: unit }) : null),
        sub ? el("span", { class: "ref", text: sub }) : null)));
    $("measures").hidden = read.abstained;

    // statements
    const rows = (names) => names.map((n) => {
      const s = read.statements[n];
      const answer = s.answer === true ? "yes" : s.answer === false ? "no" : "none";
      let mark = null;
      if (truth && s.answer != null) {
        mark = s.answer === truth[n] ? el("span", { class: "mark", text: "✓" }) : el("span", { class: "mark wrong", text: `label: ${truth[n] ? "yes" : "no"}` });
      }
      const bar = el("div", { class: "bar" });
      if (s.p_yes != null) { const i = el("i"); i.style.width = `${Math.round(s.p_yes * 100)}%`; bar.append(i); bar.title = `P(yes) ${(s.p_yes * 100).toFixed(1)}%`; }
      return el("div", { class: "row", "data-answer": answer }, el("div", { class: "name" }, el("span", { text: LABEL[n] }), mark), bar,
        el("span", { class: "pill", text: answer === "none" ? "–" : answer }));
    });
    $("findings").replaceChildren(el("h4", { text: "Rhythm" }), ...rows(RHYTHMS), el("h4", { text: "Diagnosis groups" }), ...rows(GROUPS));
    $("findings").hidden = read.abstained;

    // what the labels say, and how the other model differs
    const who = model === "ecg" ? "Glimmer-ECG" : "base Glimmer";
    let score = "";
    if (truth && !read.abstained) score = `${matches(read, truth)} of 9 statements match the PTB-XL labels for ${who}.`;
    else if (!truth && item) score = read.abstained ? "This is a control image with no ECG to interpret, so abstaining is the correct output." : "This is a control image. The correct output is to abstain.";
    else if (!item) score = "Your image has no labels, so nothing here says whether this interpretation is correct.";
    if (!read.complete && !read.abstained) score += " The output was cut short, so some lines are missing.";
    $("score-note").textContent = score;
    let diff = "";
    if (!read.abstained && !other.abstained) {
      const d = [...RHYTHMS, ...GROUPS].filter((n) => read.statements[n].answer !== other.statements[n].answer).length;
      const otherName = model === "ecg" ? "Base Glimmer" : "Glimmer-ECG";
      const hr = rate(other);
      diff = `${otherName} answers ${d === 0 ? "every statement the same way" : `${d} of 9 statements differently`}${hr != null ? ` and reports ${Math.round(hr)} bpm` : ""}.`;
    } else if (read.abstained !== other.abstained) {
      diff = model === "ecg" ? "Base Glimmer did not abstain on this image." : "Glimmer-ECG abstained on this image.";
    }
    $("diff-note").textContent = diff;

    // how it read this
    $("raw").textContent = read.content || "";
    const q = resp.request || {};
    const facts = [
      ["Image", q.image_size ? `resized to ${q.image_size.join(" × ")} px` : ""],
      ["Answer", "direct, no reasoning turn, low effort"],
      ["Sampling", `temperature ${q.temperature != null ? q.temperature : 0}`],
      ["Model", model === "ecg" ? `${q.base_model || "Muse Glimmer 30B"} with our LoRA adapter (Glimmer-ECG)` : q.base_model || "Muse Glimmer 30B"],
    ];
    $("facts").replaceChildren(...facts.filter((f) => f[1]).flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
  }

  // ---------------- test ECGs with stored answers ----------------
  let examples = [];
  function markExample(id) {
    document.querySelectorAll(".example").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
  }

  function openExample(item) {
    current = { kind: "example", item };
    markExample(item.id);
    $("preview").src = item.display;
    $("preview").alt = item.title;
    $("sheet-caption").textContent = item.response.reference
      ? `Test ECG ${item.ecg_id} from PTB-XL, rendered as a clean image. Patient not seen in training.`
      : "A control image from the test set.";
    show(item.response, item, "Stored output from our test run");
  }

  async function loadExamples() {
    try {
      const r = await fetch("contract/stored_outputs.json");
      if (!r.ok) throw new Error(String(r.status));
      examples = (await r.json()).gallery || [];
    } catch {
      $("examples").hidden = true;
      return;
    }
    $("example-list").replaceChildren(...examples.map((item) => {
      const read = item.response.models.ecg;
      const truth = truthOf(item.response.reference);
      let line, miss = false;
      if (truth) { const k = matches(read, truth); miss = k < 9; line = `${k} of 9 statements correct`; }
      else { miss = !read.abstained; line = read.abstained ? "Abstained, as it should" : "Interpreted anyway"; }
      const b = el("button", { class: "example", type: "button", "aria-pressed": "false", "data-id": item.id },
        el("div", { class: "paper" }, el("img", { src: item.thumb || item.display, alt: "", loading: "lazy" })),
        el("b", { text: item.title }), el("span", { class: miss ? "miss" : "", text: line }));
      b.addEventListener("click", () => openExample(item));
      return b;
    }));
    const hero = examples.find((x) => x.id === "afib-15958") || examples.find((x) => x.response.reference);
    if (hero) {
      const read = hero.response.models.ecg;
      $("hero-img").src = hero.display;
      $("hero-verdict").textContent = headline(read).replace(/\.$/, "");
      $("hero-note").textContent = `Glimmer-ECG on a test ECG. ${matches(read, truthOf(hero.response.reference))} of 9 statements match the labels.`;
      $("hero-card").hidden = false;
    }
  }

  // ---------------- wiring ----------------
  function init() {
    if (!touch) {
      document.querySelectorAll('[data-pick="camera"]').forEach((b) => { b.hidden = true; });
      document.querySelectorAll('[data-pick="file"]').forEach((b) => b.classList.add("primary"));
    }
    document.querySelectorAll("[data-pick]").forEach((b) => b.addEventListener("click", (e) => { e.stopPropagation(); pick(b.dataset.pick); }));
    document.querySelectorAll("[data-reset]").forEach((b) => b.addEventListener("click", reset));
    for (const id of ["file-camera", "file-any"]) $(id).addEventListener("change", (e) => takeFile(e.target.files[0]));
    const drop = $("drop");
    drop.addEventListener("click", () => pick("file"));
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick("file"); } });
    for (const t of ["dragenter", "dragover"]) drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); });
    for (const t of ["dragleave", "drop"]) drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); });
    drop.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
    document.addEventListener("paste", (e) => {
      const f = [...(e.clipboardData ? e.clipboardData.files : [])].find((x) => x.type.startsWith("image/"));
      if (f) takeFile(f);
    });
    $("read-btn").addEventListener("click", read);
    $("retry-btn").addEventListener("click", () => (current && current.kind === "upload" ? read() : reset()));
    $("turn-btn").addEventListener("click", () => { if (current && current.kind === "upload") { current.turns = (current.turns + 1) % 4; showUpload(); } });
    for (const m of ["ecg", "base"]) $(`tab-${m}`).addEventListener("click", () => { if (shown.resp) { shown.model = m; render(); } });
    health();
    loadExamples();
  }

  init();
})();
