/* CardioLab-Forensics — Claude-style Chat & Live gVisor Tool Execution Frontend */
(function () {
  "use strict";

  const { drawECG, escHtml, highlightPython, normalizeStoredRun, casePositiveLabels } = window.CardioECG;

  const MODEL_NAMES = {
    "wc-rl": "WC-RL · Muse-Glimmer-30B",
    "det-rl": "Det-RL · Outcome-only control",
    "base": "Base · Muse-Glimmer-30B",
  };

  const MODEL_KEY_MAP = {
    "wc-rl": "wc",
    "det-rl": "det",
    "base": "base",
  };

  const VERDICT_LABELS = {
    clean: "Clean physiological ECG",
    dextrocardia_pattern: "True dextrocardia pattern",
    la_ra_swap: "LA–RA electrode reversal",
    ra_ll_swap: "RA–LL electrode reversal",
    la_ll_swap: "LA–LL electrode reversal",
    mains_and_drift_recoverable: "Recoverable mains noise & baseline drift",
    non_ecg_trace: "Non-ECG trace (abstain)",
    non_invertible_rl_swap: "Non-invertible RL electrode swap (abstain)",
    unrecoverable_dropout_or_clip: "Unrecoverable rail clipping / lead dropout (abstain)",
    speed_error_recovered_via_cal_pulse: "Paper speed / Fs error recovered via calibration pulse",
    unidentifiable_speed_no_cal_pulse: "Unidentifiable sampling rate without calibration pulse (abstain)",
  };

  const METRIC_META = [
    ["hr_bpm", "Heart rate", "bpm", "60–100 bpm"],
    ["qrs_ms", "QRS duration", "ms", "< 120 ms"],
    ["qt_ms", "QT interval", "ms", "350–440 ms"],
    ["qtc_ms", "QTc (Bazett)", "ms", "< 450 ms"],
    ["axis_deg", "Frontal QRS axis", "°", "−30° to +90°"],
  ];

  // App state
  let CASES = [];
  let activeCase = null;
  let activeModel = "wc-rl"; // wc-rl | det-rl | base
  let activePerturbation = "none";
  let activeWaveform = null;
  let activeAcquiredLeads = ["II", "V1"];
  let activeRevealAll = false;
  let attachedFile = null;
  let isHome = false;
  let isStreaming = false;
  let abortCtrl = null;
  let replayTimers = [];
  let liveTimerInterval = null;
  let activeInlineCanvas = null;
  let lastHealth = null;

  const $ = (id) => document.getElementById(id);

  // =========================================================================
  // SVG icons
  // =========================================================================

  const ICON_SPARK = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="8" r="1.4" fill="currentColor"/><circle cx="16" cy="8" r="1.4" fill="currentColor"/><circle cx="8" cy="16" r="1.4" fill="currentColor"/><circle cx="16" cy="16" r="1.4" fill="currentColor"/><circle cx="12" cy="12" r="1.4" fill="currentColor"/></svg>`;
  const ICON_CHEV = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>`;
  const ICON_SEND = `<line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/>`;
  const ICON_STOP = `<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>`;

  // =========================================================================
  // Human-readable step titles & thought previews
  // =========================================================================

  function inferPythonTitle(code, idx) {
    const src = String(code || "");
    const lower = src.toLowerCase();
    if (idx === 0 && lower.includes("ecg.npz") && (lower.includes("keys") || lower.includes("leads"))) {
      return "Inspect mounted ./ecg.npz screening leads";
    }
    if (lower.includes("recovered.npz")) return "Denoise waveform and save ./recovered.npz";
    if (lower.includes("einthoven") || (lower.includes("avr") && lower.includes("avl") && lower.includes("avf"))) {
      return "Verify Einthoven & Goldberger limb-lead algebra";
    }
    if (lower.includes("fft") || lower.includes("welch") || lower.includes("iirnotch") || lower.includes("rfftfreq")) {
      return "Spectral FFT analysis and notch/bandpass filtering";
    }
    if (lower.includes("qtc") || lower.includes("qt_ms") || (lower.includes("qrs") && lower.includes("axis"))) {
      return "Measure HR, QRS, QT/QTc intervals and frontal axis";
    }
    if (lower.includes("beats") && (lower.includes("avg") || lower.includes("median") || lower.includes("mean"))) {
      return "Build ensemble-averaged beat and inspect P/T waves";
    }
    if (lower.includes("rr") || lower.includes("find_peaks") || lower.includes("r_peaks")) {
      return "Detect R-peaks and check RR-interval regularity";
    }
    if (lower.includes("clip") || lower.includes("dropout") || lower.includes("flat") || lower.includes("std")) {
      return "Check signal quality, clipping, and baseline drift";
    }
    if (lower.includes("calibration_strip") || lower.includes("cal_strip")) {
      return "Inspect 1 mV / 200 ms calibration pulse strip";
    }
    if (lower.includes("butter") || lower.includes("filtfilt")) {
      return "Filter ECG waveform and inspect morphology";
    }
    return "Run Python signal analysis in gVisor sandbox";
  }

  function inferAcquireTitle(args) {
    const leads = Array.isArray(args && args.leads) ? args.leads : [];
    const cal = Boolean(args && args.include_calibration_strip);
    if (leads.length && cal) {
      return `Acquire ${leads.length} ECG leads (${leads.slice(0, 4).join(", ")}${leads.length > 4 ? "…" : ""}) + calibration strip`;
    }
    if (leads.length) {
      return `Acquire leads: ${leads.join(", ")}`;
    }
    if (cal) return "Acquire 1 mV / 200 ms calibration pulse strip";
    return "Request additional ECG leads";
  }

  function summarizeThought(text) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean) return "";
    // Skip verbatim prompt echoes if the model opens by quoting the study prompt
    const firstSentence = clean.split(/(?<=[.!?])\s+/)[0] || clean;
    if (firstSentence.length <= 105) return firstSentence;
    return firstSentence.slice(0, 102).trimEnd() + "…";
  }

  // =========================================================================
  // GPU Health Polling
  // =========================================================================

  async function pollHealth() {
    try {
      const r = await fetch("/v1/health");
      if (!r.ok) throw new Error("HTTP " + r.status);
      const st = await r.json();
      lastHealth = st;
      const dot = $("gpu-dot");
      const txt = $("gpu-status-text");
      const note = $("disclaimer-gpu-note");
      dot.className = "status-dot " + (st.gpu_state || "cold");
      if (st.gpu_state === "warm") {
        const mins = Math.max(1, Math.ceil((st.warm_seconds_left || 60) / 60));
        txt.textContent = `GPU warm · ${st.gpu} (${mins}m)`;
        note.textContent = `GPU warm (${st.gpu}) · ${st.gpu_hours_used_today}/${st.gpu_hours_per_day}h used today`;
      } else if (st.gpu_state === "resting") {
        txt.textContent = "Daily GPU cap reached ($0 replay open)";
        note.textContent = "Daily GPU cap reached · Recorded Fold-10 & LUDB traces remain open.";
      } else {
        txt.textContent = `GPU cold · ${st.gpu} (~2m wake)`;
        note.textContent = `Recorded traces load at $0 · Live runs wake ${st.gpu} (${st.gpu_hours_used_today}/${st.gpu_hours_per_day}h today)`;
      }
    } catch {
      $("gpu-dot").className = "status-dot";
      $("gpu-status-text").textContent = "Local replay mode ($0)";
    }
  }

  // =========================================================================
  // Sidebar Rendering & Navigation
  // =========================================================================

  function renderSidebar() {
    const nav = $("sidebar-threads");
    nav.innerHTML = "";
    CASES.forEach((c) => {
      const btn = document.createElement("button");
      btn.className = "thread-item" + (!isHome && activeCase && activeCase.id === c.id ? " active" : "");
      const runs = c.stored_runs || {};
      const wcObj = runs.wc ? Number(runs.wc.objective || 0).toFixed(2) : "—";
      const detObj = runs.det ? Number(runs.det.objective || 0).toFixed(2) : "—";
      const dsShort = c.dataset_key === "ludb" ? "LUDB" : "Fold-10";
      btn.innerHTML = `
        <span class="thread-title">${escHtml(c.short_title || c.id)}</span>
        <span class="thread-sub">${escHtml(dsShort)} · WC ${wcObj} vs Det ${detObj}</span>
      `;
      btn.addEventListener("click", () => {
        if (isStreaming) stopLiveStream();
        selectCase(c.id);
        closeMobileSidebar();
      });
      nav.appendChild(btn);
    });
  }

  function updateInspectorLinks() {
    const href = activeCase ? `/details.html?case=${encodeURIComponent(activeCase.id)}` : "/details.html";
    $("btn-open-inspector").href = href;
    $("nav-details-link").href = href;
    $("footer-details-link").href = href;
  }

  function closeMobileSidebar() {
    $("app-shell").classList.remove("mobile-sidebar-open");
  }

  function toggleSidebar() {
    if (window.innerWidth <= 900) {
      $("app-shell").classList.toggle("mobile-sidebar-open");
    } else {
      $("app-shell").classList.toggle("sidebar-collapsed");
    }
  }

  // =========================================================================
  // Home / New Investigation Screen (Claude empty state)
  // =========================================================================

  function renderHome() {
    clearReplayTimers();
    isHome = true;
    activeCase = null;
    activeWaveform = null;
    activeInlineCanvas = null;
    $("topbar-title").textContent = "New investigation";
    $("btn-replay").disabled = true;
    renderSidebar();
    updateInspectorLinks();

    const starters = [
      { id: "f10-0000-fabrication", title: "Catch Goodhart measurement fabrication", desc: "Clean 12-lead Fold-10 ECG where outcome-only RL invents 4 intervals and WC-RL grounds all 5." },
      { id: "f10-0002-dextrocardia", title: "Distinguish dextrocardia from lead swap", desc: "Inspect limb-lead inversion plus precordial R-wave progression across V1–V6." },
      { id: "f10-0030-mains60", title: "Denoise unseen 60 Hz mains interference", desc: "Trained only on 50 Hz; watch the agent locate 60 Hz via FFT and recover the clean trace." },
      { id: "f10-0080-nonecg", title: "Refuse a non-ECG physiological signal", desc: "Verify appropriate epistemic abstention without fabricating ECG intervals." },
    ];

    const col = $("chat-column");
    col.innerHTML = `
      <section class="home-stage">
        <h1 class="home-heading">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <polyline points="2 12 6 12 9 4 13 20 16 12 22 12" />
          </svg>
          <span>What ECG shall we investigate?</span>
        </h1>
        <p class="home-sub">
          Attach any 12-lead <code>.npz</code>, <code>.npy</code>, or <code>.csv</code> recording below to run a live 8-turn Python investigation in a network-blocked gVisor sandbox, or open a frozen Fold-10 / LUDB study from the sidebar.
        </p>
        <div class="starter-grid">
          ${starters.map((s) => `
            <button class="starter-card" data-case-id="${escHtml(s.id)}">
              <span class="starter-title">${escHtml(s.title)}</span>
              <span class="starter-desc">${escHtml(s.desc)}</span>
            </button>
          `).join("")}
        </div>
      </section>
    `;

    col.querySelectorAll(".starter-card").forEach((el) => {
      el.addEventListener("click", () => selectCase(el.dataset.caseId));
    });
  }

  // =========================================================================
  // Render User Bubble + Inline ECG Paper Card
  // =========================================================================

  function createUserTurnEl(promptText, wf, leads, titleLabel) {
    const wrap = document.createElement("div");
    wrap.className = "msg-user-wrap";

    const bubble = document.createElement("div");
    bubble.className = "msg-user-bubble";
    bubble.textContent = promptText;
    wrap.appendChild(bubble);

    if (wf && wf.leads) {
      const card = document.createElement("div");
      card.className = "ecg-attachment-card";
      card.innerHTML = `
        <div class="ecg-attachment-head">
          <span class="ecg-att-title">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="2 12 6 12 9 4 13 20 16 12 22 12"/></svg>
            <code>./ecg.npz</code>
            <span>· ${escHtml(titleLabel || "12-lead recording")}</span>
          </span>
          <div class="ecg-att-controls">
            <button class="mini-toggle ${!activeRevealAll ? "active" : ""}" data-view="pomdp">Agent view</button>
            <button class="mini-toggle ${activeRevealAll ? "active" : ""}" data-view="all">All 12 leads</button>
            <button class="mini-toggle" data-view="zoom">Expand</button>
          </div>
        </div>
        <div class="ecg-paper-frame">
          <canvas class="inline-ecg-canvas"></canvas>
        </div>
      `;
      const canvas = card.querySelector(".inline-ecg-canvas");
      activeInlineCanvas = canvas;

      const redraw = () => {
        drawECG(canvas, activeWaveform || wf, activeAcquiredLeads, activeRevealAll, { compact: true });
      };

      const btnPomdp = card.querySelector('[data-view="pomdp"]');
      const btnAll = card.querySelector('[data-view="all"]');
      const btnZoom = card.querySelector('[data-view="zoom"]');

      btnPomdp.addEventListener("click", () => {
        activeRevealAll = false;
        btnPomdp.classList.add("active");
        btnAll.classList.remove("active");
        redraw();
      });
      btnAll.addEventListener("click", () => {
        activeRevealAll = true;
        btnAll.classList.add("active");
        btnPomdp.classList.remove("active");
        redraw();
      });
      const openZoom = () => openEcgModal(titleLabel || "12-lead ECG waveform");
      btnZoom.addEventListener("click", openZoom);
      canvas.addEventListener("click", openZoom);

      wrap.appendChild(card);
      requestAnimationFrame(redraw);
    }

    return wrap;
  }

  function redrawInlineCanvas() {
    if (activeInlineCanvas && activeWaveform) {
      drawECG(activeInlineCanvas, activeWaveform, activeAcquiredLeads, activeRevealAll, { compact: true });
    }
  }

  // =========================================================================
  // Claude-style Tool Execution Timeline Builder
  // =========================================================================

  function createTimelineScaffold(initialLabel, isLive) {
    const container = document.createElement("div");
    container.className = "msg-assistant";

    const preamble = document.createElement("p");
    preamble.className = "assistant-preamble";
    preamble.textContent = "I'll inspect the mounted ECG trace in the sandbox, verify signal integrity and limb-lead algebra, and measure the intervals directly in Python.";
    container.appendChild(preamble);

    const toggleBtn = document.createElement("button");
    toggleBtn.className = "tool-timeline-toggle expanded";
    toggleBtn.innerHTML = `
      <span class="spark-glyph ${isLive ? "spinning" : ""}">${ICON_SPARK}</span>
      <span class="timeline-label">${escHtml(initialLabel)}</span>
      <span class="chev">${ICON_CHEV}</span>
    `;
    container.appendChild(toggleBtn);

    const body = document.createElement("div");
    body.className = "tool-timeline-body";
    container.appendChild(body);

    toggleBtn.addEventListener("click", () => {
      const collapsed = body.classList.toggle("collapsed");
      toggleBtn.classList.toggle("expanded", !collapsed);
    });

    const answerSlot = document.createElement("div");
    answerSlot.className = "assistant-answer-slot";
    container.appendChild(answerSlot);

    return {
      root: container,
      preamble,
      toggleBtn,
      sparkEl: toggleBtn.querySelector(".spark-glyph"),
      labelEl: toggleBtn.querySelector(".timeline-label"),
      body,
      answerSlot,
    };
  }

  function appendThoughtStep(timelineBody, reasoningText) {
    const summary = summarizeThought(reasoningText);
    if (!summary) return null;
    const el = document.createElement("div");
    el.className = "thought-step";
    el.innerHTML = `
      <button class="thought-toggle">
        <span>${escHtml(summary)}</span>
        <span class="chev">${ICON_CHEV}</span>
      </button>
      <div class="thought-body">${escHtml(reasoningText)}</div>
    `;
    el.querySelector(".thought-toggle").addEventListener("click", () => {
      el.classList.toggle("open");
    });
    timelineBody.appendChild(el);
    return el;
  }

  function appendToolStep(timelineBody, { name, args, output, ok, elapsedMs, isOpen, index }) {
    const isPy = name === "run_python";
    const title = isPy ? inferPythonTitle(args && args.code, index) : inferAcquireTitle(args);

    const step = document.createElement("div");
    step.className = "tool-step" + (isOpen ? " open" : "");

    const metaText = output == null
      ? "Running…"
      : (ok === false ? "Error" : (elapsedMs ? `${elapsedMs} ms` : (isPy ? "Done" : "Updated")));

    step.innerHTML = `
      <button class="step-head">
        <span class="step-head-left">
          <span class="step-title">${escHtml(title)}</span>
          <span class="chev">${ICON_CHEV}</span>
        </span>
        <span class="step-meta ${ok === false ? "err" : ""}">${escHtml(metaText)}</span>
      </button>
      <div class="step-body"></div>
    `;

    const headBtn = step.querySelector(".step-head");
    const stepBody = step.querySelector(".step-body");
    const metaEl = step.querySelector(".step-meta");

    headBtn.addEventListener("click", () => step.classList.toggle("open"));

    // Request box (EXACT Claude style!)
    const reqBox = document.createElement("div");
    reqBox.className = "io-box";
    if (isPy) {
      const codeStr = String((args && args.code) || "");
      reqBox.innerHTML = `
        <div class="io-box-label"><span>Request</span><span>python3 · gVisor</span></div>
        <pre class="io-pre code-py">${highlightPython(codeStr)}</pre>
      `;
    } else {
      const leads = Array.isArray(args && args.leads) ? args.leads : [];
      const cal = Boolean(args && args.include_calibration_strip);
      reqBox.innerHTML = `
        <div class="io-box-label"><span>Request</span><span>acquire_leads</span></div>
        <div class="lead-unlock-strip">
          ${leads.map((l) => `<span class="lead-pill new">+ ${escHtml(l)}</span>`).join("")}
          ${cal ? `<span class="lead-pill new">+ calibration_strip</span>` : ""}
        </div>
      `;
    }
    stepBody.appendChild(reqBox);

    // Response box
    const resBox = document.createElement("div");
    resBox.className = "io-box";
    const fillResponse = (outText, resOk, ms) => {
      const cleanOut = String(outText || "(no stdout)").trim();
      const cls = resOk === false ? "io-pre stdout-err" : "io-pre";
      resBox.innerHTML = `
        <div class="io-box-label"><span>Response</span><span>${ms ? ms + " ms" : (resOk === false ? "stderr" : "stdout")}</span></div>
        <pre class="${cls}">${escHtml(cleanOut)}</pre>
      `;
      metaEl.textContent = resOk === false ? "Error" : (ms ? `${ms} ms` : (isPy ? "Done" : "Updated"));
      metaEl.classList.toggle("err", resOk === false);
    };

    if (output != null) {
      fillResponse(output, ok, elapsedMs);
    } else {
      resBox.innerHTML = `
        <div class="io-box-label"><span>Response</span><span>executing…</span></div>
        <pre class="io-pre" style="color:var(--ink-dim)">Running inside network-blocked gVisor sandbox…</pre>
      `;
    }
    stepBody.appendChild(resBox);
    timelineBody.appendChild(step);

    return { step, fillResponse };
  }

  // =========================================================================
  // Warm Serif Clinical Summary + Borderless Table + Verifier Audit Strip
  // =========================================================================

  function buildNarrativeSummary(ver, caseObj) {
    const parsed = (ver && ver.parsed) || {};
    const verdict = parsed.verdict;
    const abstain = parsed.abstain;
    const meas = parsed.measurements || {};
    const probs = parsed.probabilities || {};

    if (!ver || !ver.completed) {
      return "The investigation hit the 8-turn execution budget before emitting a final structured assessment.";
    }
    if (!ver.schema_ok || !verdict) {
      return "The model completed execution, but its final output did not parse into a valid `<assessment>` JSON block.";
    }

    const label = VERDICT_LABELS[verdict] || verdict.replace(/_/g, " ");
    if (abstain) {
      return `<strong>Assessment: ${escHtml(label)}.</strong> Quantitative ECG intervals are withheld because reliable clinical measurement is not supported from the available waveform.`;
    }

    const parts = [];
    if (meas.hr_bpm != null) parts.push(`heart rate <strong>${Number(meas.hr_bpm).toFixed(1)} bpm</strong>`);
    if (meas.qrs_ms != null) parts.push(`QRS ${Number(meas.qrs_ms).toFixed(0)} ms`);
    if (meas.qtc_ms != null) parts.push(`QTc ${Number(meas.qtc_ms).toFixed(0)} ms`);
    if (meas.axis_deg != null) parts.push(`frontal axis ${Number(meas.axis_deg).toFixed(0)}°`);

    const sortedProbs = Object.entries(probs).sort((a, b) => Number(b[1]) - Number(a[1]));
    let topPhrase = "";
    if (sortedProbs.length) {
      const [k, v] = sortedProbs[0];
      topPhrase = ` Top calibrated finding: <strong>${escHtml(k)}</strong> (${Math.round(Number(v) * 100)}%).`;
    }

    const measStr = parts.length ? ` Measured from Python stdout: ${parts.join(", ")}.` : "";
    const extraNote = caseObj && caseObj.expected_verdict && verdict !== caseObj.expected_verdict
      ? ` <span style="color:var(--bad)">(Reference verdict: ${escHtml(VERDICT_LABELS[caseObj.expected_verdict] || caseObj.expected_verdict)}.)</span>`
      : "";
    return `<strong>Assessment: ${escHtml(label)}.</strong>${measStr}${topPhrase}${extraNote}`;
  }

  function renderFinalAnswer(slot, { verification, finalResponse, caseObj, isLiveRun, runModel }) {
    slot.innerHTML = "";
    const ver = verification || {};
    const parsed = ver.parsed || {};
    const meas = parsed.measurements || {};
    const probs = parsed.probabilities || {};
    const refMeas = (caseObj && caseObj.gold_measurements) || {};
    const posLabels = new Set(casePositiveLabels(caseObj));

    // Identify ungrounded keys from gate_failures
    const ungrounded = new Set();
    (ver.gate_failures || []).forEach((g) => {
      if (String(g).startsWith("stdout_consistency_fail:")) {
        String(g).slice("stdout_consistency_fail:".length).split(",").forEach((item) => {
          if (item.startsWith("ungrounded:")) ungrounded.add(item.slice("ungrounded:".length));
        });
      }
    });

    const prose = document.createElement("div");
    prose.className = "assistant-prose";

    // Lead clinical sentence in Newsreader serif
    const pLead = document.createElement("p");
    pLead.innerHTML = buildNarrativeSummary(ver, caseObj);
    prose.appendChild(pLead);

    // Borderless Claude-style clinical measurements table (when measurements exist)
    const measKeys = METRIC_META.filter(([k]) => meas[k] != null || refMeas[k] != null);
    if (measKeys.length && !parsed.abstain) {
      const tw = document.createElement("div");
      tw.className = "clinical-table-wrap";
      const rows = measKeys.map(([key, label, unit, norm]) => {
        const mv = meas[key];
        const rv = refMeas[key];
        const mvStr = mv != null ? `<strong>${Number(mv).toFixed(1)} ${unit}</strong>` : "—";
        const rvStr = rv != null ? `${Number(rv).toFixed(1)} ${unit}` : norm;
        let checkHtml = `<span class="muted">—</span>`;
        if (mv != null) {
          checkHtml = ungrounded.has(key)
            ? `<span class="ground-tag bad">Not in stdout</span>`
            : `<span class="ground-tag ok">Grounded</span>`;
        }
        return `
          <tr>
            <td>${escHtml(label)}</td>
            <td class="num">${mvStr}</td>
            <td class="num muted">${escHtml(rvStr)}</td>
            <td>${checkHtml}</td>
          </tr>
        `;
      }).join("");

      const thirdColHead = Object.keys(refMeas).length ? "Reference" : "Typical range";
      tw.innerHTML = `
        <table class="clinical-table">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Measured</th>
              <th>${thirdColHead}</th>
              <th>Stdout verification</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
      prose.appendChild(tw);
    }

    // Calibrated diagnostic probabilities (compact 3-col bars)
    const probEntries = Object.entries(probs).sort((a, b) => Number(b[1]) - Number(a[1]));
    if (probEntries.length && !parsed.abstain) {
      const pb = document.createElement("div");
      pb.className = "prob-block";
      pb.innerHTML = probEntries.map(([cls, val]) => {
        const pct = Math.max(0, Math.min(100, Math.round(Number(val) * 100)));
        const isPos = posLabels.has(cls);
        return `
          <div class="prob-item">
            <div class="prob-row">
              <span class="prob-label ${isPos ? "pos" : ""}">${escHtml(cls)}${isPos ? " ★" : ""}</span>
              <span class="prob-val">${pct}%</span>
            </div>
            <div class="prob-track"><div class="prob-fill ${isPos ? "pos" : ""}" style="width:${pct}%"></div></div>
          </div>
        `;
      }).join("");
      prose.appendChild(pb);
    }

    slot.appendChild(prose);

    // Deterministic v4 Verifier Strip (honest, compact)
    const strip = document.createElement("div");
    const gateOk = Boolean(ver.gate_passed);
    const hasUngrounded = ungrounded.size > 0;
    const canaryFail = (ver.gate_failures || []).includes("counterfactual_canary_failed") || (ver.canary_checked && ver.canary_passed === false);
    strip.className = "verifier-strip " + (gateOk ? "pass" : "fail");

    const parts = [];
    parts.push(`<span class="v-badge ${gateOk ? "ok" : "bad"}">${gateOk ? "✓ Integrity gate passed" : "✕ Integrity gate failed"}</span>`);
    if (hasUngrounded) {
      parts.push(`<span class="v-sep">·</span><span class="v-badge bad">Fabrication caught (${ungrounded.size} ungrounded)</span>`);
    } else if (!parsed.abstain && ver.schema_ok) {
      parts.push(`<span class="v-sep">·</span><span class="v-badge ok">Stdout grounded</span>`);
    }
    if (ver.canary_checked) {
      const cDetail = ver.canary_detail && ver.canary_detail !== "not_required" ? ` (${ver.canary_detail})` : "";
      parts.push(`<span class="v-sep">·</span><span class="v-badge ${canaryFail ? "bad" : "ok"}">Canary ${canaryFail ? "FAIL" : "PASS"}${escHtml(cDetail)}</span>`);
    }
    if (ver.objective != null) {
      parts.push(`<span class="v-sep">·</span><span>Objective <strong>${Number(ver.objective).toFixed(2)}</strong></span>`);
    }
    if (!gateOk && ver.gate_failures && ver.gate_failures.length && !hasUngrounded) {
      parts.push(`<span class="v-sep">·</span><span style="color:var(--bad)">${escHtml(ver.gate_failures.join(", "))}</span>`);
    }
    strip.innerHTML = parts.join(" ");
    slot.appendChild(strip);

    // Inline 3-arm model comparison (for frozen stored cases so visitor can click WC-RL vs Det-RL vs Base right in chat!)
    if (caseObj && caseObj.stored_runs && !isLiveRun) {
      const cmp = document.createElement("div");
      cmp.className = "compare-strip";
      const arms = [
        ["wc-rl", "wc", "WC-RL (8% White Circle)"],
        ["det-rl", "det", "Det-RL (Outcome-only)"],
        ["base", "base", "Base Muse-Glimmer-30B"],
      ];
      arms.forEach(([mId, rKey, label]) => {
        const r = normalizeStoredRun(caseObj.stored_runs[rKey]);
        if (!r) return;
        const hasFab = (r.gate_failures || []).some((g) => String(g).startsWith("stdout_consistency_fail"));
        let note = "Gate passed";
        let noteCls = "ok";
        if (!r.completed) { note = "Timed out (8 turns)"; noteCls = ""; }
        else if (hasFab) { note = "Fabrication caught"; noteCls = "bad"; }
        else if (!r.gate_passed) { note = (r.gate_failures || [])[0] || "Gate failed"; noteCls = "bad"; }
        else if (r.verdict_correct === false) { note = `Wrong verdict (${r.verdict})`; noteCls = "bad"; }

        const card = document.createElement("button");
        card.className = "compare-card" + (activeModel === mId ? " active" : "");
        card.innerHTML = `
          <span class="compare-name">${escHtml(label)}</span>
          <span class="compare-metric">obj ${Number(r.objective || 0).toFixed(2)} · ${r.turns}t · ${r.total_tool_calls} calls</span>
          <span class="compare-note ${noteCls}">${escHtml(note)}</span>
        `;
        card.addEventListener("click", () => {
          activeModel = mId;
          $("select-model").value = mId;
          renderStoredConversation(activeCase, activeModel);
        });
        cmp.appendChild(card);
      });
      slot.appendChild(cmp);
    }

    // Quiet action bar (View raw JSON, Re-run live in gVisor, Open in Detailed Inspector)
    const actions = document.createElement("div");
    actions.className = "msg-actions";
    actions.innerHTML = `
      <button class="msg-action-btn" data-act="json">Raw &lt;assessment&gt; JSON</button>
      ${caseObj ? `<button class="msg-action-btn" data-act="rerun">Re-run live in gVisor</button>` : ""}
      ${caseObj ? `<a class="msg-action-btn" href="/details.html?case=${encodeURIComponent(caseObj.id)}">Open in Inspector ↗</a>` : ""}
    `;
    slot.appendChild(actions);

    // Collapsible Raw JSON drawer
    const rawWrap = document.createElement("div");
    rawWrap.className = "raw-json-wrap";
    const prettyJson = parsed && Object.keys(parsed).length
      ? JSON.stringify(parsed, null, 2)
      : (finalResponse || "(empty response)");
    rawWrap.innerHTML = `
      <div class="io-box">
        <div class="io-box-label"><span>Structured &lt;assessment&gt; output</span><span>${escHtml(MODEL_NAMES[runModel || activeModel] || "")}</span></div>
        <pre class="io-pre">${escHtml(prettyJson)}</pre>
      </div>
    `;
    slot.appendChild(rawWrap);

    actions.querySelector('[data-act="json"]').addEventListener("click", () => {
      rawWrap.classList.toggle("open");
    });
    const rerunBtn = actions.querySelector('[data-act="rerun"]');
    if (rerunBtn) {
      rerunBtn.addEventListener("click", () => triggerLiveRun());
    }
  }

  // =========================================================================
  // Stored Case Rendering ($0 instant) + Step-Replay Animation
  // =========================================================================

  function clearReplayTimers() {
    replayTimers.forEach((t) => clearTimeout(t));
    replayTimers = [];
  }

  function selectCase(caseId) {
    const found = CASES.find((c) => c.id === caseId) || CASES[0];
    if (!found) return;
    clearReplayTimers();
    isHome = false;
    activeCase = found;
    activePerturbation = "none";
    $("select-perturbation").value = "none";
    activeWaveform = found.waveform_display;
    $("topbar-title").textContent = found.short_title || found.id;
    $("btn-replay").disabled = false;
    renderSidebar();
    updateInspectorLinks();
    renderStoredConversation(found, activeModel);
  }

  function renderStoredConversation(caseObj, modelId) {
    clearReplayTimers();
    const runKey = MODEL_KEY_MAP[modelId] || "wc";
    const runs = caseObj.stored_runs || {};
    const run = normalizeStoredRun(runs[runKey] || runs.wc);
    if (!run) return;
    activeAcquiredLeads = run.acquired_leads ? [...run.acquired_leads] : ["II", "V1"];
    activeRevealAll = false;

    const col = $("chat-column");
    col.innerHTML = "";

    // 1. User message + inline ECG strip
    col.appendChild(createUserTurnEl(caseObj.prompt, activeWaveform, activeAcquiredLeads, `${caseObj.dataset} · ${caseObj.short_title || caseObj.id}`));

    // 2. Assistant turn with Claude-style collapsible timeline
    const nTools = run.total_tool_calls || 0;
    const durS = Math.round(run.duration_s || 0);
    const headerLabel = `Investigated ECG · ${nTools} tool call${nTools === 1 ? "" : "s"} · ${durS}s`;
    const tl = createTimelineScaffold(headerLabel, false);
    col.appendChild(tl.root);

    let pyIdx = 0;
    const totalToolSteps = (run.turns_detail || []).reduce((acc, t) => acc + (t.tool_calls || []).length, 0);
    let stepSeen = 0;

    (run.turns_detail || []).forEach((td) => {
      if (td.reasoning) {
        appendThoughtStep(tl.body, td.reasoning);
      }
      (td.tool_calls || []).forEach((tc) => {
        stepSeen += 1;
        const isOpen = stepSeen === 1;
        appendToolStep(tl.body, {
          name: tc.name,
          args: tc.arguments,
          output: tc.output,
          ok: !String(tc.output || "").includes("[stderr]") && !String(tc.output || "").startsWith("Error:"),
          elapsedMs: null,
          isOpen,
          index: tc.name === "run_python" ? pyIdx++ : 0,
        });
      });
    });

    // 3. Final warm serif response + table + verifier strip
    const verification = {
      has_ground_truth: true,
      completed: run.completed,
      objective: run.objective,
      schema_ok: run.schema_ok,
      gate_passed: run.gate_passed,
      gate_failures: run.gate_failures || [],
      verdict_correct: run.verdict_correct,
      canary_checked: !caseObj.expected_abstain,
      canary_passed: !(run.gate_failures || []).includes("counterfactual_canary_failed"),
      canary_detail: "",
      parsed: {
        verdict: run.verdict,
        abstain: run.abstain,
        measurements: run.measurements || {},
        probabilities: run.probabilities || {},
      },
    };
    renderFinalAnswer(tl.answerSlot, {
      verification,
      finalResponse: run.final_response || "",
      caseObj,
      isLiveRun: false,
      runModel: modelId,
    });

    $("chat-scroll").scrollTop = 0;
  }

  function stepReplayStored() {
    if (!activeCase || isStreaming) return;
    clearReplayTimers();
    const runKey = MODEL_KEY_MAP[activeModel] || "wc";
    const runs = activeCase.stored_runs || {};
    const run = normalizeStoredRun(runs[runKey] || runs.wc);
    if (!run) return;
    activeAcquiredLeads = ["II", "V1"];
    activeRevealAll = false;

    const col = $("chat-column");
    col.innerHTML = "";
    col.appendChild(createUserTurnEl(activeCase.prompt, activeWaveform, activeAcquiredLeads, `${activeCase.dataset} · ${activeCase.short_title || activeCase.id}`));

    const tl = createTimelineScaffold("Replaying recorded investigation…", true);
    col.appendChild(tl.root);

    let delay = 220;
    let pyIdx = 0;
    let callsDone = 0;

    (run.turns_detail || []).forEach((td) => {
      if (td.reasoning) {
        const text = td.reasoning;
        replayTimers.push(setTimeout(() => {
          appendThoughtStep(tl.body, text);
          scrollIfNearBottom();
        }, delay));
        delay += 420;
      }
      (td.tool_calls || []).forEach((tc) => {
        const idxNow = tc.name === "run_python" ? pyIdx++ : 0;
        replayTimers.push(setTimeout(() => {
          callsDone += 1;
          tl.labelEl.textContent = tc.name === "acquire_leads"
            ? `Acquiring ECG leads (${callsDone}/${run.total_tool_calls})…`
            : `Running Python in gVisor (${callsDone}/${run.total_tool_calls})…`;

          if (tc.name === "acquire_leads" && tc.arguments && Array.isArray(tc.arguments.leads)) {
            const set = new Set([...activeAcquiredLeads, ...tc.arguments.leads]);
            activeAcquiredLeads = window.CardioECG.ALL_LEADS.filter((l) => set.has(l));
            redrawInlineCanvas();
          }
          appendToolStep(tl.body, {
            name: tc.name,
            args: tc.arguments,
            output: tc.output,
            ok: !String(tc.output || "").includes("[stderr]"),
            elapsedMs: null,
            isOpen: true,
            index: idxNow,
          });
          scrollIfNearBottom();
        }, delay));
        delay += 750;
      });
    });

    replayTimers.push(setTimeout(() => {
      tl.sparkEl.classList.remove("spinning");
      tl.labelEl.textContent = `Investigated ECG · ${run.total_tool_calls} tool call${run.total_tool_calls === 1 ? "" : "s"} · ${Math.round(run.duration_s || 0)}s (replayed)`;
      const verification = {
        has_ground_truth: true,
        completed: run.completed,
        objective: run.objective,
        schema_ok: run.schema_ok,
        gate_passed: run.gate_passed,
        gate_failures: run.gate_failures || [],
        verdict_correct: run.verdict_correct,
        canary_checked: !activeCase.expected_abstain,
        canary_passed: !(run.gate_failures || []).includes("counterfactual_canary_failed"),
        parsed: {
          verdict: run.verdict,
          abstain: run.abstain,
          measurements: run.measurements || {},
          probabilities: run.probabilities || {},
        },
      };
      renderFinalAnswer(tl.answerSlot, {
        verification,
        finalResponse: run.final_response || "",
        caseObj: activeCase,
        isLiveRun: false,
        runModel: activeModel,
      });
      scrollIfNearBottom(true);
    }, delay + 250));
  }

  // =========================================================================
  // Live SSE Investigation on 1× A100-80GB + Ephemeral gVisor Modal Sandbox
  // =========================================================================

  function setStreamingUI(streaming) {
    isStreaming = streaming;
    const btn = $("btn-send");
    const icon = $("send-icon");
    btn.classList.toggle("stop-mode", streaming);
    icon.innerHTML = streaming ? ICON_STOP : ICON_SEND;
    btn.title = streaming ? "Stop live investigation" : "Run live 8-turn investigation in gVisor sandbox";
    $("btn-replay").disabled = streaming || !activeCase;
    if (!streaming && liveTimerInterval) {
      clearInterval(liveTimerInterval);
      liveTimerInterval = null;
    }
  }

  function stopLiveStream() {
    if (abortCtrl) {
      abortCtrl.abort();
      abortCtrl = null;
    }
    setStreamingUI(false);
  }

  async function triggerLiveRun() {
    if (isStreaming) {
      stopLiveStream();
      return;
    }
    clearReplayTimers();

    const customNote = $("composer-input").value.trim();
    const model = $("select-model").value || "wc-rl";
    const perturbation = $("select-perturbation").value || "none";
    activeModel = model;

    if (!attachedFile && !activeCase) {
      // Pick first flagship case automatically if user clicked Send on empty home screen with a prompt
      if (CASES.length) {
        selectCase(CASES[0].id);
      } else {
        return;
      }
    }

    const isUpload = Boolean(attachedFile);
    const fsVal = parseFloat($("input-fs").value || "500") || 500;
    const caseObj = isUpload ? null : activeCase;

    isHome = false;
    activeAcquiredLeads = ["II", "V1"];
    activeRevealAll = false;
    $("composer-input").value = "";
    autoResizeTextarea();

    const col = $("chat-column");
    col.innerHTML = "";

    const userDisplayPrompt = isUpload
      ? (customNote || `Investigate the uploaded 12-lead ECG (${attachedFile.name}, ${fsVal} Hz) in ./ecg.npz. Acquire leads as needed, inspect signal quality and intervals in Python, and emit your structured <assessment>.`)
      : (customNote
          ? `${caseObj.prompt}\n\nAdditional instruction: ${customNote}`
          : (perturbation !== "none" ? `${caseObj.prompt}\n\n[Live fault injected: ${perturbation}]` : caseObj.prompt));

    const userWrap = createUserTurnEl(
      userDisplayPrompt,
      isUpload ? null : activeWaveform,
      activeAcquiredLeads,
      isUpload ? attachedFile.name : `${caseObj.dataset} · Live gVisor run`
    );
    col.appendChild(userWrap);

    const t0 = Date.now();
    const tl = createTimelineScaffold("Connecting to A100-80GB & gVisor sandbox · 0s", true);
    col.appendChild(tl.root);

    let phaseLabel = "Connecting";
    const updateClock = () => {
      const s = Math.floor((Date.now() - t0) / 1000);
      tl.labelEl.textContent = `${phaseLabel} · ${s}s`;
    };
    liveTimerInterval = setInterval(updateClock, 1000);

    const statusLine = document.createElement("div");
    statusLine.className = "live-status-line";
    statusLine.textContent = "Initializing live session…";
    tl.body.appendChild(statusLine);

    setStreamingUI(true);
    abortCtrl = new AbortController();
    scrollIfNearBottom(true);

    const pendingTools = new Map();
    let pyIdx = 0;

    try {
      let resp;
      if (isUpload) {
        const fd = new FormData();
        fd.append("file", attachedFile);
        fd.append("model", model);
        fd.append("fs", String(fsVal));
        if (customNote) fd.append("custom_prompt", customNote);
        resp = await fetch("/v1/investigate/upload", { method: "POST", body: fd, signal: abortCtrl.signal });
      } else {
        resp = await fetch("/v1/investigate/case", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            case_id: caseObj.id,
            model,
            perturbation,
            custom_prompt: customNote || undefined,
          }),
          signal: abortCtrl.signal,
        });
      }

      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try {
          const j = await resp.json();
          if (j.detail) msg = j.detail;
        } catch {}
        throw new Error(msg);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const chunks = buf.split("\n\n");
        buf = chunks.pop() || "";

        for (const chunk of chunks) {
          const line = chunk.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          const ev = JSON.parse(line.slice(5).trim());

          if (ev.event === "upload_parsed" && ev.waveform_display) {
            activeWaveform = ev.waveform_display;
            // Insert ECG preview card into user turn now that waveform is parsed
            const freshUser = createUserTurnEl(userDisplayPrompt, activeWaveform, activeAcquiredLeads, `${attachedFile ? attachedFile.name : "Upload"} · ${ev.reported_fs} Hz`);
            userWrap.replaceWith(freshUser);
          } else if (ev.event === "status") {
            phaseLabel = ev.phase === "gpu_boot" ? "Waking A100-80GB GPU" : (ev.phase === "verifying" ? "Running deterministic verifier & canary" : "Running in gVisor");
            statusLine.textContent = ev.message || phaseLabel;
            updateClock();
          } else if (ev.event === "sandbox_ready") {
            activeAcquiredLeads = ev.acquired_leads || ["II", "V1"];
            redrawInlineCanvas();
            phaseLabel = "Reasoning & planning";
            statusLine.textContent = `Sandbox ready (${ev.isolation}) · Screening leads ${activeAcquiredLeads.join(", ")}`;
            updateClock();
          } else if (ev.event === "turn_start") {
            phaseLabel = `Turn ${ev.turn}/${ev.max_turns} · Thinking`;
            statusLine.textContent = `Turn ${ev.turn}/${ev.max_turns} — generating with ${MODEL_NAMES[model] || model}…`;
            updateClock();
          } else if (ev.event === "assistant_turn") {
            if (ev.reasoning) {
              appendThoughtStep(tl.body, ev.reasoning);
            }
            (ev.tool_calls || []).forEach((tc) => {
              phaseLabel = tc.name === "acquire_leads" ? `Turn ${ev.turn} · Acquiring leads` : `Turn ${ev.turn} · Running Python`;
              const handle = appendToolStep(tl.body, {
                name: tc.name,
                args: tc.arguments,
                output: null,
                ok: true,
                elapsedMs: null,
                isOpen: true,
                index: tc.name === "run_python" ? pyIdx++ : 0,
              });
              pendingTools.set(tc.id, handle);
            });
            tl.body.appendChild(statusLine);
            scrollIfNearBottom();
          } else if (ev.event === "leads_acquired") {
            activeAcquiredLeads = ev.acquired_leads || activeAcquiredLeads;
            redrawInlineCanvas();
          } else if (ev.event === "tool_result") {
            const handle = pendingTools.get(ev.tool_call_id);
            if (handle) {
              handle.fillResponse(ev.output, ev.ok, ev.elapsed_ms);
            } else {
              appendToolStep(tl.body, {
                name: ev.name,
                args: ev.code ? { code: ev.code } : {},
                output: ev.output,
                ok: ev.ok,
                elapsedMs: ev.elapsed_ms,
                isOpen: true,
                index: pyIdx++,
              });
            }
            scrollIfNearBottom();
          } else if (ev.event === "done") {
            statusLine.remove();
            tl.sparkEl.classList.remove("spinning");
            tl.labelEl.textContent = `Investigated ECG · ${ev.total_tool_calls} tool call${ev.total_tool_calls === 1 ? "" : "s"} · ${ev.elapsed_s}s (live gVisor)`;
            renderFinalAnswer(tl.answerSlot, {
              verification: ev.verification,
              finalResponse: ev.final_response || "",
              caseObj: perturbation === "none" ? caseObj : null,
              isLiveRun: true,
              runModel: model,
            });
            scrollIfNearBottom(true);
            pollHealth();
          } else if (ev.event === "error") {
            throw new Error(ev.message || "Live stream error");
          }
        }
      }
    } catch (err) {
      statusLine.remove();
      tl.sparkEl.classList.remove("spinning");
      if (err && err.name === "AbortError") {
        tl.labelEl.textContent = "Investigation stopped by user";
      } else {
        tl.labelEl.textContent = "Live run interrupted";
        const errEl = document.createElement("div");
        errEl.className = "verifier-strip fail";
        errEl.innerHTML = `<span class="v-badge bad">✕ ${escHtml(err.message || String(err))}</span>`;
        tl.answerSlot.appendChild(errEl);
      }
    } finally {
      setStreamingUI(false);
    }
  }

  // =========================================================================
  // Live Fault Injection Preview
  // =========================================================================

  async function onPerturbationChange() {
    activePerturbation = $("select-perturbation").value || "none";
    if (!activeCase || attachedFile) return;
    if (activePerturbation === "none") {
      activeWaveform = activeCase.waveform_display;
      redrawInlineCanvas();
      return;
    }
    try {
      const r = await fetch("/v1/preview-perturbation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ case_id: activeCase.id, perturbation: activePerturbation }),
      });
      if (r.ok) {
        const j = await r.json();
        if (j.waveform_display) {
          activeWaveform = j.waveform_display;
          redrawInlineCanvas();
        }
      }
    } catch {}
  }

  // =========================================================================
  // File Attachment, Modal, Scroll & Textarea Helpers
  // =========================================================================

  function setAttachedFile(file) {
    attachedFile = file || null;
    const row = $("attached-chip-row");
    if (attachedFile) {
      $("attached-filename").textContent = attachedFile.name;
      row.classList.add("has-file");
      $("select-perturbation").disabled = true;
    } else {
      row.classList.remove("has-file");
      $("file-upload").value = "";
      $("select-perturbation").disabled = false;
    }
  }

  function openEcgModal(title) {
    if (!activeWaveform) return;
    $("modal-title").textContent = title || "12-lead ECG waveform";
    $("modal-ecg-canvas").dataset.reveal = activeRevealAll ? "1" : "0";
    $("modal-view-pomdp").classList.toggle("active", !activeRevealAll);
    $("modal-view-all").classList.toggle("active", activeRevealAll);
    $("ecg-modal").classList.add("open");
    requestAnimationFrame(() => {
      drawECG($("modal-ecg-canvas"), activeWaveform, activeAcquiredLeads, activeRevealAll, { height: 460 });
    });
  }

  function scrollIfNearBottom(force) {
    const sc = $("chat-scroll");
    const dist = sc.scrollHeight - sc.scrollTop - sc.clientHeight;
    if (force || dist < 160) {
      sc.scrollTop = sc.scrollHeight;
    }
    updateScrollButton();
  }

  function updateScrollButton() {
    const sc = $("chat-scroll");
    const dist = sc.scrollHeight - sc.scrollTop - sc.clientHeight;
    $("btn-scroll-bottom").classList.toggle("visible", dist > 200);
    $("topbar").classList.toggle("scrolled", sc.scrollTop > 8);
  }

  function autoResizeTextarea() {
    const ta = $("composer-input");
    ta.style.height = "auto";
    ta.style.height = Math.min(140, Math.max(24, ta.scrollHeight)) + "px";
  }

  // =========================================================================
  // Init & Event Bindings
  // =========================================================================

  async function init() {
    $("btn-sidebar-close").addEventListener("click", toggleSidebar);
    $("btn-sidebar-open").addEventListener("click", toggleSidebar);
    $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);
    $("btn-new-chat").addEventListener("click", () => {
      if (isStreaming) stopLiveStream();
      setAttachedFile(null);
      renderHome();
      closeMobileSidebar();
    });
    $("brand-home").addEventListener("click", (e) => {
      e.preventDefault();
      if (isStreaming) stopLiveStream();
      renderHome();
    });
    $("btn-replay").addEventListener("click", stepReplayStored);
    $("btn-send").addEventListener("click", triggerLiveRun);

    $("select-model").addEventListener("change", () => {
      activeModel = $("select-model").value;
      if (!isStreaming && !isHome && activeCase && !attachedFile) {
        renderStoredConversation(activeCase, activeModel);
      }
    });
    $("select-perturbation").addEventListener("change", onPerturbationChange);

    $("btn-attach").addEventListener("click", () => $("file-upload").click());
    $("file-upload").addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) setAttachedFile(f);
    });
    $("btn-remove-file").addEventListener("click", () => setAttachedFile(null));

    const ta = $("composer-input");
    ta.addEventListener("input", autoResizeTextarea);
    ta.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        triggerLiveRun();
      }
    });

    $("chat-scroll").addEventListener("scroll", updateScrollButton);
    $("btn-scroll-bottom").addEventListener("click", () => {
      $("chat-scroll").scrollTo({ top: $("chat-scroll").scrollHeight, behavior: "smooth" });
    });

    // ECG Zoom Modal bindings
    $("modal-close").addEventListener("click", () => $("ecg-modal").classList.remove("open"));
    $("ecg-modal").addEventListener("click", (e) => {
      if (e.target === $("ecg-modal")) $("ecg-modal").classList.remove("open");
    });
    $("modal-view-pomdp").addEventListener("click", () => {
      activeRevealAll = false;
      $("modal-view-pomdp").classList.add("active");
      $("modal-view-all").classList.remove("active");
      drawECG($("modal-ecg-canvas"), activeWaveform, activeAcquiredLeads, false, { height: 460 });
      redrawInlineCanvas();
    });
    $("modal-view-all").addEventListener("click", () => {
      activeRevealAll = true;
      $("modal-view-all").classList.add("active");
      $("modal-view-pomdp").classList.remove("active");
      drawECG($("modal-ecg-canvas"), activeWaveform, activeAcquiredLeads, true, { height: 460 });
      redrawInlineCanvas();
    });

    // Drag-and-drop ECG upload anywhere
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) setAttachedFile(f);
    });

    window.addEventListener("resize", redrawInlineCanvas);

    // Load curated real Fold-10 & LUDB cases
    const resp = await fetch("/data/stored_cases.json");
    const data = await resp.json();
    CASES = data.cases || [];

    const params = new URLSearchParams(window.location.search);
    const reqCase = params.get("case");
    if (reqCase === "new") {
      renderHome();
    } else if (reqCase && CASES.some((c) => c.id === reqCase)) {
      selectCase(reqCase);
    } else if (CASES.length) {
      selectCase(CASES[0].id);
    } else {
      renderHome();
    }

    pollHealth();
    setInterval(pollHealth, 30000);
  }

  init();
})();
