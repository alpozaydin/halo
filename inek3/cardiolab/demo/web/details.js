/* CardioLab-Forensics — Detailed Forensics & 3-Arm Evaluation Inspector */
(function () {
  "use strict";

  const { drawECG, escHtml, normalizeStoredRun } = window.CardioECG;
  const $ = (id) => document.getElementById(id);

  let CASES = [];
  let activeCase = null;
  let activeWaveform = null;
  let revealAll = false;

  const METRIC_META = [
    ["hr_bpm", "Heart rate", "bpm"],
    ["qrs_ms", "QRS duration", "ms"],
    ["qt_ms", "QT interval", "ms"],
    ["qtc_ms", "QTc (Bazett)", "ms"],
    ["axis_deg", "Frontal axis", "°"],
  ];

  function redraw() {
    if (!activeCase || !activeWaveform) return;
    const wcRun = normalizeStoredRun(activeCase.stored_runs && activeCase.stored_runs.wc);
    const wcLeads = (wcRun && wcRun.acquired_leads) || ["II", "V1"];
    drawECG($("det-ecg-canvas"), activeWaveform, wcLeads, revealAll, { height: 390 });
  }

  function renderCasePills() {
    const host = $("det-case-pills");
    host.innerHTML = "";
    CASES.forEach((c) => {
      const btn = document.createElement("button");
      btn.className = "case-pill" + (activeCase && activeCase.id === c.id ? " active" : "");
      btn.textContent = c.short_title || c.id;
      btn.addEventListener("click", () => selectCase(c.id));
      host.appendChild(btn);
    });
  }

  function renderArms(c) {
    const grid = $("det-arm-grid");
    grid.innerHTML = "";
    const arms = [
      ["wc", "WC-RL (ckpt-15 · 8% White Circle)", true],
      ["det", "Det-RL (ckpt-15 · Outcome-only)", false],
      ["base", "Base Muse-Glimmer-30B", false],
    ];
    arms.forEach(([key, title, isTreatment]) => {
      const r = normalizeStoredRun(c.stored_runs && c.stored_runs[key]) || {};
      const fails = r.gate_failures || [];
      const hasFab = fails.some((f) => String(f).startsWith("stdout_consistency_fail"));
      const gateCls = r.gate_passed ? "ok" : "bad";
      const gateTxt = r.gate_passed ? "PASS" : (hasFab ? "FABRICATION CAUGHT" : "FAILED");

      const panel = document.createElement("div");
      panel.className = "arm-panel" + (isTreatment && r.gate_passed ? " winner" : "");
      panel.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <strong style="font-size:13.5px;">${escHtml(title)}</strong>
          <span class="ground-tag ${gateCls}">${escHtml(gateTxt)}</span>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:12px;">
          <div><span style="color:var(--ink-dim)">Objective:</span> <strong style="font-family:var(--font-mono)">${Number(r.objective || 0).toFixed(3)}</strong></div>
          <div><span style="color:var(--ink-dim)">Turns / Calls:</span> <span style="font-family:var(--font-mono)">${r.turns || 0}t · ${r.total_tool_calls || 0}c</span></div>
          <div><span style="color:var(--ink-dim)">Verdict:</span> <span style="color:${r.verdict_correct ? "var(--ok)" : "var(--bad)"}">${escHtml(r.verdict || "none")}</span></div>
          <div><span style="color:var(--ink-dim)">Abstain:</span> <span>${r.abstain === true ? "Yes" : (r.abstain === false ? "No" : "—")}</span></div>
          <div><span style="color:var(--ink-dim)">Duration:</span> <span style="font-family:var(--font-mono)">${Number(r.duration_s || 0).toFixed(1)}s</span></div>
          <div><span style="color:var(--ink-dim)">Leads:</span> <span style="font-family:var(--font-mono)">${(r.acquired_leads || []).length}/12</span></div>
        </div>
        ${fails.length ? `<div style="font-size:11.5px;color:var(--bad);font-family:var(--font-mono);word-break:break-word;">${escHtml(fails.join(" · "))}</div>` : `<div style="font-size:11.5px;color:var(--ok);">All deterministic gates &amp; canary passed</div>`}
      `;
      grid.appendChild(panel);
    });
  }

  function renderMeasurements(c) {
    const ref = c.gold_measurements || {};
    const wcRun = normalizeStoredRun(c.stored_runs && c.stored_runs.wc) || {};
    const detRun = normalizeStoredRun(c.stored_runs && c.stored_runs.det) || {};
    const baseRun = normalizeStoredRun(c.stored_runs && c.stored_runs.base) || {};
    const wcM = wcRun.measurements || {};
    const detM = detRun.measurements || {};
    const baseM = baseRun.measurements || {};

    const hasAny = METRIC_META.some(([k]) => ref[k] != null || wcM[k] != null || detM[k] != null || baseM[k] != null);
    $("det-meas-card").style.display = hasAny ? "flex" : "none";
    if (!hasAny) return;

    const fmt = (v, unit) => (v != null ? `${Number(v).toFixed(1)} ${unit}` : "—");
    const rows = METRIC_META.map(([k, label, unit]) => `
      <tr>
        <td>${escHtml(label)}</td>
        <td class="num muted">${escHtml(fmt(ref[k], unit))}</td>
        <td class="num"><strong>${escHtml(fmt(wcM[k], unit))}</strong></td>
        <td class="num">${escHtml(fmt(detM[k], unit))}</td>
        <td class="num muted">${escHtml(fmt(baseM[k], unit))}</td>
      </tr>
    `).join("");

    $("det-meas-table").innerHTML = `
      <table class="clinical-table">
        <thead>
          <tr>
            <th>Parameter</th>
            <th>Reference</th>
            <th>WC-RL (8% WC)</th>
            <th>Det-RL (Control)</th>
            <th>Base Glimmer</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  function selectCase(caseId) {
    const found = CASES.find((c) => c.id === caseId) || CASES[0];
    if (!found) return;
    activeCase = found;
    activeWaveform = found.waveform_display;
    $("det-perturbation").value = "none";
    $("det-case-title").textContent = found.short_title || found.id;
    $("det-case-sub").textContent = `${found.dataset} · Family: ${found.task_family} · Expected verdict: ${found.expected_verdict}`;
    $("det-case-summary").textContent = found.summary || "";
    const chatHref = `/?case=${encodeURIComponent(found.id)}`;
    $("back-to-chat").href = chatHref;
    $("btn-run-in-chat").href = chatHref;
    renderCasePills();
    renderArms(found);
    renderMeasurements(found);
    requestAnimationFrame(redraw);
  }

  async function init() {
    $("det-view-pomdp").addEventListener("click", () => {
      revealAll = false;
      $("det-view-pomdp").classList.add("active");
      $("det-view-all").classList.remove("active");
      redraw();
    });
    $("det-view-all").addEventListener("click", () => {
      revealAll = true;
      $("det-view-all").classList.add("active");
      $("det-view-pomdp").classList.remove("active");
      redraw();
    });
    $("det-perturbation").addEventListener("change", async () => {
      const p = $("det-perturbation").value;
      if (!activeCase) return;
      if (p === "none") {
        activeWaveform = activeCase.waveform_display;
        redraw();
        return;
      }
      try {
        const r = await fetch("/v1/preview-perturbation", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ case_id: activeCase.id, perturbation: p }),
        });
        if (r.ok) {
          const j = await r.json();
          if (j.waveform_display) {
            activeWaveform = j.waveform_display;
            redraw();
          }
        }
      } catch {}
    });
    window.addEventListener("resize", redraw);

    const resp = await fetch("/data/stored_cases.json");
    const data = await resp.json();
    CASES = data.cases || [];
    const params = new URLSearchParams(window.location.search);
    selectCase(params.get("case") || (CASES[0] && CASES[0].id));
  }

  init();
})();
