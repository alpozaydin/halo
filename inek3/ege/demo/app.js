// ECG photo reader: static front end (no build step). Contract: contract/schema.md (ecg-read/v1).
// Data: contract/stored_outputs.json (real outputs, once they exist), else contract/mock_outputs.json (invented,
// stamped). ?data=stub shows contract/stub_outputs.json (real request path, stub answers).
// Live uploads: endpoint from ?endpoint=... or the static Space variable ECG_ENDPOINT (window.huggingface.variables).
// The GPU is woken only on intent (a file was chosen), never by a page view; gallery clicks never call the backend.
// ?state=empty|waking|down|resting&example=<id> forces a state, for screenshots only.
// The request is the eval's (answer format (b): measurement lines first; forced answer route; seed 0), so the
// reading shows the measurement lines, the nine statements, the boxed classes, or the model's "Unreadable:" line.
// Uploads: upload.js (EXIF orientation, which files to try, the Turn button's quarter turns).

(() => {
  "use strict";

  const params = new URLSearchParams(location.search);
  const spaceVars = (window.huggingface && window.huggingface.variables) || {};
  const ENDPOINT = (params.get("endpoint") || spaceVars.ECG_ENDPOINT || "").replace(/\/$/, "");
  const LIVE = Boolean(ENDPOINT);
  const FORCED = params.get("state");
  const RETRY_EVERY_MS = 10000;
  const GIVE_UP_AFTER_MS = 8 * 60 * 1000;
  // A heart rate is marked when it misses the reference by more than the IEC 60601-2-27 tolerance the team's cards
  // use: 10% or 5 bpm, whichever is larger. P waves are marked when they differ. QRS duration and axis have no
  // agreed tolerance, so they show the difference only.
  const hrTolerance = (ref) => Math.max(5, 0.1 * ref);
  const MAX_SIDE = 2400; // px: the upload is capped here before sending; the server resizes to 2016 x 1568

  const RHYTHMS = ["SR", "AFIB", "STACH", "SBRAD"];
  const SUPER = ["NORM", "MI", "STTC", "CD", "HYP"];
  const NAMES = {
    SR: "Sinus rhythm", AFIB: "Atrial fibrillation", STACH: "Sinus tachycardia", SBRAD: "Sinus bradycardia",
    NORM: "Normal ECG", MI: "Myocardial infarction", STTC: "ST/T change", CD: "Conduction disturbance", HYP: "Hypertrophy",
  };
  const KIND = { clean: "Clean image", photo: "Simulated photograph", hard: "Hard to interpret", blank: "No ECG" };
  const STATUS_TEXT = {
    mock: "Recorded outputs. Live interpretation is off.",
    cold: "Model asleep. It starts when you add an image.",
    starting: "Model starting on a GPU. This takes a few minutes.",
    warm: "Model ready",
    resting: "Model resting for today. The examples still work.",
    down: "Model offline. The examples still work.",
  };
  const CALLOUT = {
    hard: "This image was deliberately degraded. Look for an abstention and check the raw outputs. There is no reference score for this control.",
    blank: "There is no ECG here. Check whether each model explicitly abstains. A list of negative outputs is different from an abstention.",
  };
  const PORTRAIT_HINT = "This image is taller than it is wide. A 12-lead ECG image is wider than tall. " +
    "If the image lies on its side, turn it upright with Turn 90\u00b0 before interpreting.";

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

  const U = window.ECGUpload;
  let data = null;
  let current = null; // {kind: "example", item} | {kind: "upload", canvas, turns, dataUrl}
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
    if (item.kind === "blank") return "A plain image of one colour, with no ECG.";
    const style = { clean: "Clean 12-lead ECG image", photo: "Simulated smartphone photograph of a 12-lead ECG printout with creases and shading", hard: "Degraded (downscaled, blurred, darkened or cropped) 12-lead ECG image" }[item.kind];
    return `${style}, PTB-XL record ${item.ecg_id}.`;
  }

  function selectExample(item, focus) {
    current = { kind: "example", item };
    $("rotate-btn").hidden = true;
    $("upload-hint").hidden = true;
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

  // A file that cannot be used leaves nothing behind: an earlier upload or example must not be read in its place.
  function refuse(msg) {
    current = null;
    document.querySelectorAll(".example").forEach((b) => b.setAttribute("aria-pressed", "false"));
    $("preview").hidden = true;
    $("preview").removeAttribute("src");
    $("sheet-caption").hidden = true;
    $("sheet-empty").hidden = false;
    $("rotate-btn").hidden = true;
    $("upload-hint").hidden = true;
    $("read-btn").disabled = true;
    showError(msg);
  }

  async function takeFile(file) {
    if (!file) return;
    if (!U.looksLikeImage(file.name, file.type)) {
      refuse("That file is not an image. Use a photograph or scan of the ECG: JPEG, PNG, WebP or HEIC.");
      return;
    }
    if (file.size > 25 * 1024 * 1024) { refuse("That image is over 25 MB. Take the photograph again at a lower resolution."); return; }
    let canvas;
    try {
      canvas = await uprightCanvas(file);
    } catch {
      refuse(U.isHeic(file.name, file.type)
        ? "This browser cannot open HEIC photographs. Open the page in Safari, or save the photograph as JPEG " +
          "(on an iPhone: Settings, Camera, Formats, Most Compatible) and upload it again."
        : "That image could not be opened. Use a JPEG, PNG, WebP or HEIC photograph.");
      return;
    }
    current = { kind: "upload", canvas, turns: 0, dataUrl: null };
    document.querySelectorAll(".example").forEach((b) => b.setAttribute("aria-pressed", "false"));
    showUpload();
    wake();
  }

  // The file decoded and drawn upright, longer side at most MAX_SIDE, on white (transparent pixels become paper).
  // Current browsers turn a JPEG by its EXIF tag when they decode it; if this one does not, the tag is applied here.
  async function uprightCanvas(file) {
    const img = await decode(file);
    const auto = await U.browserAppliesOrientation();
    const o = auto ? 1 : U.exifOrientation(await file.slice(0, 131072).arrayBuffer());
    return U.drawUpright(img, img.naturalWidth, img.naturalHeight, o, MAX_SIDE);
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

  // Show the upload as it will be sent (after any quarter turns); a new image clears the last reading.
  function showUpload() {
    const c = U.turnCanvas(current.canvas, current.turns);
    current.dataUrl = c.toDataURL("image/jpeg", 0.92);
    showPreview(current.dataUrl, "Your uploaded image, as it will be sent.", current.turns ? `Your image, turned ${current.turns * 90}\u00b0` : "Your image");
    $("rotate-btn").hidden = false;
    $("upload-hint").textContent = PORTRAIT_HINT;
    $("upload-hint").hidden = !(c.height > c.width * 1.05);
    $("read-btn").disabled = !LIVE;
    resetReading();
    if (!LIVE) showError("Uploads are off. No model server is connected. The examples show stored outputs.");
  }

  function turn() {
    if (!current || current.kind !== "upload") return;
    current.turns = (current.turns + 1) % 4;
    showUpload();
  }

  // ---------------- reading states ----------------
  function resetReading() {
    clearInterval(timer);
    $("reading").dataset.state = "empty";
    for (const id of ["reading-wait", "wait-why", "reading-error", "result", "mock-stamp", "stored-note", "callout", "verdicts"]) $(id).hidden = true;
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
      showError(offline ? "The model server cannot be reached. The examples still show their stored outputs." : e.message);
    } finally {
      $("read-btn").disabled = false;
    }
  }

  async function readLive(t0) {
    const body = JSON.stringify({ image_b64: current.dataUrl });
    showWait("Interpreting the image with both models…", t0, false);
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
        if (j.status === "resting") { setStatus("resting"); throw new Error("The demo has used today's GPU budget. The examples still show stored outputs. Try again tomorrow."); }
        throw new Error("Too many interpretations from your connection. Wait a minute and try again.");
      }
      if (r.status === 422) throw new Error("The server could not open that image. Use a JPEG or PNG under 8 MB.");
      if (!r.ok) throw new Error(`The model server returned ${r.status}. Try again, or open an example.`);
      setStatus("warm");
      return r.json();
    }
    throw new Error("The model did not start in 8 minutes. Try again later. The examples still show stored outputs.");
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
    if (resp.stored && resp.stored.generated_at) note = `Stored outputs, generated ${resp.stored.generated_at} with ${resp.stored.adapter} on ${resp.stored.gpu}.`;
    else if (resp.stored && resp.stored.source) note = `Real request path, stub model server (${resp.stored.source}).`;
    else if (resp.mock) note = "These placeholder outputs exercise the page. They are for layout checks only.";
    $("stored-note").textContent = note;
    $("stored-note").hidden = !note;
    const kind = item && item.kind;
    const recorded = item && !resp.mock && resp.stored && resp.stored.generated_at;
    const exampleNotes = {
      "mi-16532": "Glimmer-ECG reports the heart rate exactly but classifies the ECG as normal (NORM). Check MI and NORM together. The reference label is myocardial infarction.",
      "multi-10660": "The reference lists both MI and CD. Glimmer-ECG detects MI and misses the conduction disturbance.",
      "afib-15958": "Both models detect atrial fibrillation. Check the heart-rate estimates and the diagnosis lines to see where they differ.",
      "tachy-3246": "Glimmer-ECG detects sinus tachycardia but misses the MI label.",
    };
    const detail = CALLOUT[kind] || (recorded && exampleNotes[item.id]);
    $("callout").textContent = detail || "";
    $("callout").hidden = !detail;

    const ref = resp.reference;
    const truth = truthOf(ref);
    const base = resp.models.base, ecg = resp.models.ecg;
    const q = resp.request || {};
    $("ref-head").hidden = !ref;
    document.querySelector(".compare").classList.toggle("no-ref", !ref);
    renderVerdicts(base, ecg);

    const body = $("compare-body");
    body.replaceChildren();
    if (q.with_measurements !== false) {
      body.append(groupRow("Measurements"));
      body.append(rateRow(base, ecg, ref, q));
      body.append(pWaveRow(base, ecg, ref));
      body.append(numberRow("QRS", "QRS duration, ms", "qrs_duration_ms", base, ecg, ref));
      body.append(numberRow("Axis", "QRS axis, degrees", "qrs_axis_deg", base, ecg, ref));
    }
    body.append(groupRow("Rhythm"));
    for (const n of RHYTHMS) body.append(statementRow(n, base, ecg, truth));
    body.append(groupRow("Diagnostic class"));
    for (const n of SUPER) body.append(statementRow(n, base, ecg, truth));
    body.append(groupRow("Summary lines"));
    if (q.with_measurements === false) body.append(rateRow(base, ecg, ref, q));
    body.append(boxedRow(base, ecg, ref));
    if (base.latency_ms != null || ecg.latency_ms != null) body.append(timeRow(base, ecg));

    $("tally").textContent = tally(base, ecg, truth);
    $("raw-base").textContent = base.content || "(empty)";
    $("raw-ecg").textContent = ecg.content || "(empty)";
    renderHow(resp.request);
  }

  const MODEL_LABEL = { base: "Base", ecg: "Fine-tuned" };

  // The model's own "Unreadable: <cause>" line, shown as it wrote it, when it abstained.
  function renderVerdicts(base, ecg) {
    const box = $("verdicts");
    box.replaceChildren();
    for (const [key, m] of [["base", base], ["ecg", ecg]]) {
      if (!m.abstained) continue;
      box.append(el("p", { class: `verdict ${key}` },
        el("span", { class: "verdict-who", text: `${MODEL_LABEL[key]} model` }),
        el("span", { class: "visually-hidden", text: " answered " }),
        el("span", { class: "verdict-line", text: m.abstain_line || "Unreadable:" })));
    }
    box.hidden = !box.childElementCount;
  }

  function tally(base, ecg, truth) {
    const abstainers = [["base", base], ["fine-tuned", ecg]].filter(([, m]) => m.abstained).map(([label]) => label);
    const said = abstainers.length === 2 ? "Both models abstained because the image is unreadable."
      : abstainers.length ? `The ${abstainers[0]} model abstained because the image is unreadable.` : "";
    if (!truth) return ["No reference label for this image.", said].filter(Boolean).join(" ");
    const count = (m) => Object.keys(truth).filter((n) => m.statements[n] && m.statements[n].answer === truth[n]).length;
    const read = [["base", base], ["fine-tuned", ecg]].filter(([, m]) => !m.abstained).map(([label, m]) => `${label} ${count(m)} of 9`);
    return [read.length ? `Correct statements · ${read.join(", ")}.` : "", said].filter(Boolean).join(" ");
  }

  function groupRow(label) {
    return el("tr", { class: "group" }, el("th", { scope: "rowgroup", colspan: "4", text: label }));
  }

  function rowHead(code, name) {
    return el("th", { scope: "row" }, el("span", { class: "code", text: code }), el("span", { class: "name", text: name }));
  }

  // A cell for a model that abstained: no line to show, said once in words for screen readers.
  function abstainedCell(td) {
    td.append(el("span", { class: "muted", "aria-hidden": "true", text: "–" }), el("span", { class: "visually-hidden", text: "The model abstained from interpreting this image" }));
    return td;
  }

  function statementRow(n, base, ecg, truth) {
    const tr = el("tr", {}, rowHead(n, NAMES[n]));
    tr.append(ynCell(base, n, truth && truth[n], "base"));
    tr.append(ynCell(ecg, n, truth && truth[n], "ecg"));
    if (truth) tr.append(el("td", { class: "ref", "data-label": "Reference" }, el("span", { class: "yn", text: truth[n] ? "yes" : "no" })));
    return tr;
  }

  function ynCell(m, n, truth, cls) {
    const td = el("td", { class: cls, "data-label": MODEL_LABEL[cls] });
    const s = m.statements[n];
    if (m.abstained && (!s || s.answer == null)) return abstainedCell(td);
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

  const measure = (m, key) => (m.measurements ? m.measurements[key] : key === "heart_rate_bpm" ? m.heart_rate : null);
  const refMeasure = (ref, key) => (ref && ref.measurements ? ref.measurements[key] : null);
  const fmtNum = (v) => String(Math.round(v)).replace("-", "\u2212");

  function rateRow(base, ecg, ref, request) {
    const tr = el("tr", {}, rowHead("Rate", "Heart rate, bpm"));
    const asked = !request || request.with_heart_rate !== false;
    const refHr = ref && ref.heart_rate != null ? ref.heart_rate : null;
    for (const [m, cls] of [[base, "base"], [ecg, "ecg"]]) {
      const td = el("td", { class: cls, "data-label": MODEL_LABEL[cls] });
      const v = measure(m, "heart_rate_bpm");
      if (!asked) td.append(el("span", { class: "muted", text: "Not asked" }));
      else if (v == null && m.abstained) abstainedCell(td);
      else if (v == null) td.append(el("span", { class: "muted", text: "No line" }));
      else {
        const off = refHr != null ? Math.abs(v - refHr) : null;
        const miss = off != null && off > hrTolerance(refHr);
        td.append(el("span", { class: `num${miss ? " miss" : ""}`, text: fmtNum(v) }));
        if (off != null) td.append(el("span", { class: `delta${miss ? " miss" : ""}`, text: off === 0 ? "exact" : `off by ${Math.round(off)}${miss ? "" : ", within tolerance"}` }));
      }
      tr.append(td);
    }
    if (ref) tr.append(el("td", { class: "ref", "data-label": "Reference" }, el("span", { class: refHr != null ? "num" : "word", text: refHr != null ? fmtNum(refHr) : "Unavailable" })));
    return tr;
  }

  function pWaveRow(base, ecg, ref) {
    const tr = el("tr", {}, rowHead("P waves", "Present or absent"));
    const want = refMeasure(ref, "p_waves");
    for (const [m, cls] of [[base, "base"], [ecg, "ecg"]]) {
      const td = el("td", { class: cls, "data-label": MODEL_LABEL[cls] });
      const v = measure(m, "p_waves");
      if (v == null && m.abstained) abstainedCell(td);
      else if (v == null) td.append(el("span", { class: "muted", text: "No line" }));
      else {
        const miss = want != null && v !== want;
        const word = el("span", { class: `word${miss ? " miss" : ""}`, text: v });
        if (miss) word.append(el("span", { class: "visually-hidden", text: " (differs from reference)" }));
        td.append(word);
      }
      tr.append(td);
    }
    if (ref) tr.append(el("td", { class: "ref", "data-label": "Reference" }, el("span", { class: "word", text: want || "Unavailable" })));
    return tr;
  }

  function numberRow(code, name, key, base, ecg, ref) {
    const tr = el("tr", {}, rowHead(code, name));
    const want = refMeasure(ref, key);
    for (const [m, cls] of [[base, "base"], [ecg, "ecg"]]) {
      const td = el("td", { class: cls, "data-label": MODEL_LABEL[cls] });
      const v = measure(m, key);
      if (v == null && m.abstained) abstainedCell(td);
      else if (v == null) td.append(el("span", { class: "muted", text: "No line" }));
      else {
        td.append(el("span", { class: "num", text: fmtNum(v) }));
        if (want != null) {
          const off = Math.abs(v - want);
          td.append(el("span", { class: "delta", text: off === 0 ? "exact" : `off by ${Math.round(off)}` }));
        }
      }
      tr.append(td);
    }
    if (ref) tr.append(el("td", { class: "ref", "data-label": "Reference" }, el("span", { class: want != null ? "num" : "word", text: want != null ? fmtNum(want) : "Unavailable" })));
    return tr;
  }

  function boxedRow(base, ecg, ref) {
    const tr = el("tr", {}, rowHead("Boxed", "Classes present"));
    const refSet = ref ? SUPER.filter((c) => (ref.superclasses || []).includes(c)) : null;
    for (const [m, cls] of [[base, "base"], [ecg, "ecg"]]) {
      const td = el("td", { class: cls, "data-label": MODEL_LABEL[cls] });
      if (m.abstained) td.append(el("span", { class: "boxed", text: m.boxed == null ? "–" : m.boxed.join(", ") || "empty" }));
      else if (!m.boxed) td.append(el("span", { class: "muted", text: m.complete ? "–" : "Incomplete output" }));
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
    const tr = el("tr", { class: "time" }, el("th", { scope: "row" }, el("span", { class: "name", text: "Time to interpret" })));
    for (const [m, cls] of [[base, "base"], [ecg, "ecg"]]) {
      tr.append(el("td", { class: cls, "data-label": MODEL_LABEL[cls] }, el("span", { class: "lat", text: m.latency_ms != null ? `${(m.latency_ms / 1000).toFixed(1)} s` : "" })));
    }
    if (!document.querySelector(".compare").classList.contains("no-ref")) tr.append(el("td", { class: "ref" }));
    return tr;
  }

  function renderHow(q) {
    const dl = $("how");
    dl.replaceChildren();
    if (!q) return;
    const rows = [
      ["Models", `${q.base_model} as is and with Glimmer-ECG, our LoRA adapter${q.adapter ? ` (${q.adapter.replace(/@$/, "")})` : ""}`],
      ["Image", `resized to ${q.image_size.join(" \u00d7 ")} px, the training size. Uploads are turned upright and padded on white to that shape first.`],
      ["Output format", q.with_measurements
        ? "measurements first (heart rate, P waves, QRS duration, QRS axis), then the nine statements, then the classes"
        : "the nine statements, then the classes"],
      ["Answer route", q.answer_route
        ? `${q.answer_route}: the chat template opens the answer channel at once, so neither model writes reasoning first`
        : "free: each model may reason before it answers"],
      ["Decoding", `temperature ${q.temperature}, reasoning strength ${q.reasoning_effort}, up to ${q.max_tokens} tokens`],
      ["Seed", q.seed != null ? `${q.seed}, the first of the evaluation's seeds. At temperature 0 seeds 1 and 2 change few outputs (S 0.865, 0.865, 0.866).` : "none"],
      ["Probabilities", q.top_logprobs ? `top ${q.top_logprobs} alternatives at each yes/no word, as in the evaluation` : "exact yes/no tokens"],
      ["System message", q.system_message == null ? "none, as in training" : q.system_message],
      ["Request contract", q.contract_sha],
    ];
    for (const [k, v] of rows) dl.append(el("dt", { text: k }), el("dd", { text: v }));
    $("question-text").textContent = q.question;
  }

  // ---------------- wiring ----------------
  function wire() {
    $("read-btn").addEventListener("click", read);
    $("rotate-btn").addEventListener("click", turn);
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
      current = { kind: "upload", canvas: null, turns: 0, dataUrl: ex.display };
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
    if (!LIVE) document.body.classList.add("recorded-only");
    for (const a of document.querySelectorAll('a[href^="#todo"]')) {
      const p = a.closest("p");
      if (p && p.firstElementChild === a) p.hidden = true; else a.hidden = true;
    }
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
    else if (!LIVE) selectExample(data.gallery.find((g) => g.id === params.get("example")) || data.gallery[0], false);
  }

  init();
})();
