/* Shared HiDPI 12-lead ECG millimeter-grid oscilloscope renderer */
(function (global) {
  "use strict";

  const LEAD_GRID = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
  ];

  const ALL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];

  function drawECG(canvas, wf, acquiredLeads, revealAll, opts) {
    if (!canvas || !wf || !wf.leads) return;
    const options = opts || {};
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(320, Math.round(rect.width || options.fallbackWidth || 680));
    const cssH = Math.round(options.height || (options.compact ? 248 : 340));

    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.height = cssH + "px";

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Classic clinical thermal ECG paper (crisp contrast inside dark Claude chat, like Claude's inline matplotlib plots)
    ctx.fillStyle = "#FFFDF9";
    ctx.fillRect(0, 0, cssW, cssH);

    const headerH = options.compact ? 22 : 28;
    const padX = 12;
    const padB = 10;
    const plotW = cssW - padX * 2;
    const plotH = cssH - headerH - padB;

    // Millimeter grid (fine 1 mm + bold 5 mm)
    const mm = Math.max(4.5, Math.min(8, plotW / 128));
    ctx.lineWidth = 0.6;
    ctx.strokeStyle = "#F6E2DF";
    ctx.beginPath();
    for (let x = padX; x <= cssW - padX + 0.5; x += mm) {
      ctx.moveTo(x, headerH);
      ctx.lineTo(x, cssH - padB);
    }
    for (let y = headerH; y <= cssH - padB + 0.5; y += mm) {
      ctx.moveTo(padX, y);
      ctx.lineTo(cssW - padX, y);
    }
    ctx.stroke();

    ctx.lineWidth = 0.85;
    ctx.strokeStyle = "#EAC3BD";
    ctx.beginPath();
    for (let x = padX; x <= cssW - padX + 0.5; x += mm * 5) {
      ctx.moveTo(x, headerH);
      ctx.lineTo(x, cssH - padB);
    }
    for (let y = headerH; y <= cssH - padB + 0.5; y += mm * 5) {
      ctx.moveTo(padX, y);
      ctx.lineTo(cssW - padX, y);
    }
    ctx.stroke();

    const acqSet = new Set(acquiredLeads || ["II", "V1"]);
    const acqList = (acquiredLeads || ["II", "V1"]).join(", ");

    // Top paper metadata strip
    ctx.fillStyle = "#57534E";
    ctx.font = (options.compact ? "10px" : "10.5px") + " 'JetBrains Mono', ui-monospace, monospace";
    ctx.textBaseline = "middle";
    const leftText = revealAll
      ? "All 12 leads revealed (reference view)"
      : `Agent POMDP view: ${acqList} (${acqSet.size}/12 leads)`;
    ctx.fillText(leftText, padX, headerH / 2 + 1);
    const rightText = `25 mm/s · 10 mm/mV · ${wf.fs_hz || 100} Hz display`;
    const rw = ctx.measureText(rightText).width;
    if (cssW - padX - rw > padX + 220) {
      ctx.fillText(rightText, cssW - padX - rw, headerH / 2 + 1);
    }

    const colW = plotW / 4;
    const rowH = plotH / 3;
    const mvScale = rowH * 0.27;

    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 4; c++) {
        const lead = LEAD_GRID[r][c];
        const x0 = padX + c * colW;
        const y0 = headerH + r * rowH;
        const midY = y0 + rowH * 0.56;
        const unlocked = revealAll || acqSet.has(lead);
        const isScreening = lead === "II" || lead === "V1";

        // Subtle cell divider
        ctx.strokeStyle = "rgba(210, 168, 162, 0.45)";
        ctx.lineWidth = 0.7;
        ctx.strokeRect(x0, y0, colW, rowH);

        if (!unlocked) {
          ctx.fillStyle = "rgba(250, 247, 243, 0.78)";
          ctx.fillRect(x0 + 1, y0 + 1, colW - 2, rowH - 2);
          ctx.fillStyle = "#A8A29E";
          ctx.font = "600 10.5px 'JetBrains Mono', ui-monospace, monospace";
          ctx.fillText(lead, x0 + 6, y0 + 12);
          ctx.font = "10px 'Inter', -apple-system, sans-serif";
          ctx.fillStyle = "#B5AFA8";
          ctx.fillText("Not acquired", x0 + 6, midY);
          continue;
        }

        // Lead label
        ctx.fillStyle = acqSet.has(lead) ? (isScreening ? "#C45534" : "#1C1917") : "#78716C";
        ctx.font = "700 10.5px 'JetBrains Mono', ui-monospace, monospace";
        ctx.fillText(lead, x0 + 6, y0 + 12);

        const samples = wf.leads[lead] || [];
        if (!samples.length) continue;

        // 1 mV calibration pulse on first column
        const traceX0 = x0 + (c === 0 ? 18 : 6);
        const traceW = colW - (c === 0 ? 24 : 12);
        if (c === 0) {
          ctx.strokeStyle = "#78716C";
          ctx.lineWidth = 0.9;
          ctx.beginPath();
          ctx.moveTo(x0 + 4, midY);
          ctx.lineTo(x0 + 7, midY);
          ctx.lineTo(x0 + 7, midY - mvScale);
          ctx.lineTo(x0 + 13, midY - mvScale);
          ctx.lineTo(x0 + 13, midY);
          ctx.lineTo(x0 + 16, midY);
          ctx.stroke();
        }

        // Clip trace inside cell so huge noise/dropout spikes stay crisp
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0 + 1, y0 + 1, colW - 2, rowH - 2);
        ctx.clip();

        ctx.strokeStyle = acqSet.has(lead) ? "#18181B" : "#9CA3AF";
        ctx.lineWidth = options.compact ? 1.1 : 1.25;
        ctx.lineJoin = "round";
        ctx.beginPath();
        const n = Math.min(samples.length, 320);
        for (let i = 0; i < n; i++) {
          const px = traceX0 + (i / Math.max(1, n - 1)) * traceW;
          const v = Math.max(-2.6, Math.min(2.6, samples[i]));
          const py = midY - v * mvScale;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // Deterministic lightweight Python syntax highlighter (safe HTML escaping first!)
  function escHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  const PY_KW = new Set([
    "import", "from", "as", "def", "return", "if", "elif", "else", "for", "in",
    "while", "try", "except", "finally", "with", "lambda", "and", "or", "not",
    "is", "None", "True", "False", "pass", "break", "continue", "class", "raise",
  ]);

  function highlightPython(code) {
    const src = String(code || "");
    const out = [];
    let i = 0;
    const n = src.length;
    while (i < n) {
      const ch = src[i];
      // Comment
      if (ch === "#") {
        let j = i;
        while (j < n && src[j] !== "\n") j++;
        out.push('<span class="tok-com">' + escHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }
      // String literal (single or double, including f/r prefix handled simply)
      if (ch === "'" || ch === '"') {
        const q = ch;
        let j = i + 1;
        while (j < n) {
          if (src[j] === "\\" && j + 1 < n) { j += 2; continue; }
          if (src[j] === q) { j++; break; }
          if (src[j] === "\n") break;
          j++;
        }
        out.push('<span class="tok-str">' + escHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }
      // Number
      if ((ch >= "0" && ch <= "9") && (i === 0 || !/[A-Za-z0-9_]/.test(src[i - 1]))) {
        let j = i;
        while (j < n && /[0-9.eE+-]/.test(src[j])) {
          if ((src[j] === "+" || src[j] === "-") && src[j - 1] !== "e" && src[j - 1] !== "E") break;
          j++;
        }
        out.push('<span class="tok-num">' + escHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }
      // Identifier / keyword
      if (/[A-Za-z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(src[j])) j++;
        const word = src.slice(i, j);
        if (PY_KW.has(word)) {
          out.push('<span class="tok-kw">' + escHtml(word) + "</span>");
        } else if (word === "print" || word === "len" || word === "range" || word === "float" || word === "int" || word === "list" || word === "dict" || word === "abs" || word === "round") {
          out.push('<span class="tok-bi">' + escHtml(word) + "</span>");
        } else {
          out.push(escHtml(word));
        }
        i = j;
        continue;
      }
      out.push(escHtml(ch));
      i++;
    }
    return out.join("");
  }

  function parseAssessmentJson(finalResponse) {
    const s = String(finalResponse || "");
    const m = s.match(/<assessment>([\s\S]*?)<\/assessment>/i);
    if (!m) return null;
    try {
      return JSON.parse(m[1].trim());
    } catch {
      return null;
    }
  }

  function normalizeStoredRun(run) {
    if (!run) return null;
    const steps = Array.isArray(run.steps) ? run.steps : [];
    const toolOutById = new Map();
    const acqSet = new Set(["II", "V1"]);
    steps.forEach((st) => {
      if (st.type === "tool") {
        if (st.tool_call_id) toolOutById.set(st.tool_call_id, st.content || "");
        if (st.name === "acquire_leads") {
          try {
            const obj = JSON.parse(st.content || "{}");
            if (Array.isArray(obj.acquired_leads)) {
              obj.acquired_leads.forEach((l) => acqSet.add(l));
            }
          } catch {}
        }
      }
    });

    const turnsDetail = [];
    steps.forEach((st) => {
      if (st.type !== "assistant") return;
      const tcs = (st.tool_calls || []).map((tc) => {
        if (tc.name === "acquire_leads" && tc.arguments && Array.isArray(tc.arguments.leads)) {
          tc.arguments.leads.forEach((l) => acqSet.add(l));
        }
        return {
          id: tc.id || "",
          name: tc.name || "",
          arguments: tc.arguments || {},
          output: toolOutById.get(tc.id) ?? "",
        };
      });
      turnsDetail.push({
        turn: Number(st.turn || turnsDetail.length + 1),
        reasoning: st.reasoning || "",
        content: st.content || "",
        tool_calls: tcs,
      });
    });

    const parsed = parseAssessmentJson(run.final_response);
    return {
      ...run,
      parsed,
      verdict: parsed ? parsed.verdict : null,
      abstain: parsed ? parsed.abstain : null,
      measurements: (parsed && parsed.measurements) || {},
      probabilities: (parsed && parsed.probabilities) || {},
      schema_ok: Boolean(parsed && parsed.verdict),
      total_tool_calls: Number(run.valid_tool_calls || turnsDetail.reduce((a, t) => a + t.tool_calls.length, 0)),
      duration_s: Number(run.latency_s || 0),
      acquired_leads: ALL_LEADS.filter((l) => acqSet.has(l)),
      turns_detail: turnsDetail,
    };
  }

  function casePositiveLabels(c) {
    const t = (c && c.gold_diag_targets) || {};
    return Object.keys(t).filter((k) => Number(t[k]) > 0);
  }

  global.CardioECG = {
    LEAD_GRID,
    ALL_LEADS,
    drawECG,
    escHtml,
    highlightPython,
    parseAssessmentJson,
    normalizeStoredRun,
    casePositiveLabels,
  };
})(window);
