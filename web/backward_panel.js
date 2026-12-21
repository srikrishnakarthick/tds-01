(function () {
  const KERNEL_LEVELS_KM = [10, 20, 30, 40, 50, 60, 70];
  const KERNEL_COLORS = [
    "#1d4ed8", "#ea580c", "#16a34a", "#dc2626",
    "#7c3aed", "#854d0e", "#be185d"
  ];

  function pickNum(obj, keys, fallback = null) {
    if (!obj || typeof obj !== "object") return fallback;
    for (const k of keys) {
      const v = obj[k];
      if (typeof v === "number" && Number.isFinite(v)) return v;
    }
    return fallback;
  }

  function pickArr(obj, keys) {
    if (!obj || typeof obj !== "object") return null;
    for (const k of keys) {
      if (Array.isArray(obj[k]) && obj[k].length > 0) return obj[k];
    }
    return null;
  }

  function closureStats(truth, ret) {
    if (!Array.isArray(truth) || !Array.isArray(ret) || truth.length === 0) return null;
    const n = Math.min(truth.length, ret.length);
    let sumD = 0, sumD2 = 0, sumT = 0, sumR = 0;
    const rel = [];
    for (let i = 0; i < n; i++) {
      const t = Number(truth[i]), r = Number(ret[i]);
      const d = r - t;
      sumD += d; sumD2 += d * d; sumT += t; sumR += r;
      rel.push((Math.abs(d) / Math.max(Math.abs(t), 1e-30)) * 100.0);
    }
    const meanT = sumT / n, meanR = sumR / n;
    let cov = 0, varT = 0, varR = 0;
    for (let i = 0; i < n; i++) {
      const dt = Number(truth[i]) - meanT;
      const dr = Number(ret[i]) - meanR;
      cov += dt * dr; varT += dt * dt; varR += dr * dr;
    }
    rel.sort((a, b) => a - b);
    return {
      bias: sumD / n,
      rmse: Math.sqrt(sumD2 / n),
      r: (varT > 0 && varR > 0) ? cov / Math.sqrt(varT * varR) : NaN,
      medPct: rel[Math.floor(n / 2)]
    };
  }

  function rmsDiff(meas, fit) {
    if (!Array.isArray(meas) || !Array.isArray(fit) || meas.length === 0) return null;
    const n = Math.min(meas.length, fit.length);
    let s = 0;
    for (let i = 0; i < n; i++) {
      const d = Number(meas[i]) - Number(fit[i]);
      s += d * d;
    }
    return Math.sqrt(s / n);
  }

  function niceTicks(minV, maxV, targetCount = 6) {
    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return [0, 1];
    if (Math.abs(maxV - minV) < 1e-12) return [minV];
    const span = maxV - minV;
    const raw = span / Math.max(1, targetCount);
    const pow10 = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / pow10;
    const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * pow10;
    const start = Math.ceil(minV / step) * step;
    const ticks = [];
    for (let v = start; v <= maxV + step * 1e-9; v += step) {
      ticks.push(Number(v.toPrecision(10)));
      if (ticks.length > 40) break;
    }
    return ticks.length ? ticks : [minV, maxV];
  }

  function fmtTick(v) {
    const av = Math.abs(v);
    if (av === 0) return "0";
    if (av >= 1e4 || av < 1e-2) return v.toExponential(1);
    if (av >= 100) return v.toFixed(0);
    if (av >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }

  function renderLegend(elId, items) {
    const el = document.getElementById(elId);
    if (!el) return;
    el.innerHTML = items.map((it) => {
      const cls = it.dash ? "dashed" : (it.dot ? "dotted" : "");
      return `<span class="bwd-legend-item"><span class="bwd-legend-swatch ${cls}" style="color:${it.color};"></span>${it.label}</span>`;
    }).join("");
  }

  function prepCanvas(canvas, heightPx) {
    if (!canvas) return null;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 420;
    const h = heightPx || canvas.clientHeight || 280;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawFramedAxes(ctx, pad, pw, ph, xTicks, yTicks, xMin, xMax, yMin, yMax, xLabel, yLabel) {
    const xOf = (x) => pad.l + ((x - xMin) / Math.max(1e-12, xMax - xMin)) * pw;
    const yOf = (y) => pad.t + (1 - (y - yMin) / Math.max(1e-12, yMax - yMin)) * ph;

    ctx.fillStyle = "#fcfdfe";
    ctx.fillRect(pad.l, pad.t, pw, ph);

    ctx.save();
    ctx.strokeStyle = "#eef2f6";
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    for (let i = 0; i < xTicks.length - 1; i++) {
      const px = xOf(0.5 * (xTicks[i] + xTicks[i + 1]));
      if (px > pad.l && px < pad.l + pw) { ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); }
    }
    for (let i = 0; i < yTicks.length - 1; i++) {
      const py = yOf(0.5 * (yTicks[i] + yTicks[i + 1]));
      if (py > pad.t && py < pad.t + ph) { ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); }
    }
    ctx.stroke();

    ctx.strokeStyle = "#dbe4ee";
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    for (const xt of xTicks) {
      const px = xOf(xt);
      if (px >= pad.l && px <= pad.l + pw) { ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); }
    }
    for (const yt of yTicks) {
      const py = yOf(yt);
      if (py >= pad.t && py <= pad.t + ph) { ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); }
    }
    ctx.stroke();

    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (const xt of xTicks) {
      const px = xOf(xt);
      if (px >= pad.l && px <= pad.l + pw) {
        ctx.moveTo(px, pad.t + ph); ctx.lineTo(px, pad.t + ph - 6);
        ctx.moveTo(px, pad.t);       ctx.lineTo(px, pad.t + 6);
      }
    }
    for (const yt of yTicks) {
      const py = yOf(yt);
      if (py >= pad.t && py <= pad.t + ph) {
        ctx.moveTo(pad.l, py);       ctx.lineTo(pad.l + 6, py);
        ctx.moveTo(pad.l + pw, py);  ctx.lineTo(pad.l + pw - 6, py);
      }
    }
    ctx.stroke();

    ctx.fillStyle = "#1e293b";
    ctx.font = "10.5px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const yt of yTicks) {
      const py = yOf(yt);
      if (py >= pad.t - 2 && py <= pad.t + ph + 2) ctx.fillText(fmtTick(yt), pad.l - 7, py);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const xt of xTicks) {
      const px = xOf(xt);
      if (px >= pad.l - 2 && px <= pad.l + pw + 2) ctx.fillText(fmtTick(xt), px, pad.t + ph + 6);
    }

    ctx.font = "600 11.5px system-ui, sans-serif";
    ctx.fillStyle = "#0f172a";
    ctx.fillText(xLabel, pad.l + pw / 2, pad.t + ph + 26);

    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
    ctx.restore();

    return { xOf, yOf };
  }

  function drawDeltaVmrProfile(canvas, altKm, truthArr, retArr) {
    const g = prepCanvas(canvas, 280);
    if (!g) return;
    const { ctx, w, h } = g;
    if (!Array.isArray(altKm) || !Array.isArray(truthArr) || !Array.isArray(retArr)) return;
    const n = Math.min(altKm.length, truthArr.length, retArr.length);
    if (n < 2) return;

    const delta = [];
    let maxAbs = 0;
    for (let i = 0; i < n; i++) {
      const d = Number(retArr[i]) - Number(truthArr[i]);
      delta.push(d);
      if (Number.isFinite(d)) maxAbs = Math.max(maxAbs, Math.abs(d));
    }
    const bound = maxAbs > 0 ? maxAbs * 1.15 : 1e-7;
    const xTicks = niceTicks(-bound, bound, 5);
    const yTicks = [0, 10, 20, 30, 40, 50, 60, 70];
    const pad = { l: 64, r: 18, t: 10, b: 44 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);

    const { xOf, yOf } = drawFramedAxes(
      ctx, pad, pw, ph, xTicks, yTicks, -bound, bound, 0, 70,
      "Retrieved minus Truth O3 VMR (ppm)",
      "Altitude (km)"
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();

    ctx.fillStyle = "rgba(180, 83, 9, 0.14)";
    ctx.beginPath();
    ctx.moveTo(xOf(0), yOf(Number(altKm[0])));
    for (let i = 0; i < n; i++) ctx.lineTo(xOf(delta[i]), yOf(Number(altKm[i])));
    ctx.lineTo(xOf(0), yOf(Number(altKm[n - 1])));
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xOf(0), pad.t);
    ctx.lineTo(xOf(0), pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "#b45309";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const px = xOf(delta[i]), py = yOf(Number(altKm[i]));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawAltitudeProfile(canvas, altKm, seriesList, xLabel, bandArr, bandColor) {
    const g = prepCanvas(canvas, 300);
    if (!g) return;
    const { ctx, w, h } = g;
    const valid = seriesList.filter((s) => Array.isArray(s.ys) && s.ys.length > 1);
    if (!valid.length || !Array.isArray(altKm) || altKm.length !== valid[0].ys.length) return;

    const n = altKm.length;
    let xMin = 0, xMax = 0;
    for (const s of valid) {
      for (let i = 0; i < n; i++) {
        const v = Number(s.ys[i]);
        if (Number.isFinite(v) && v > xMax) xMax = v;
      }
    }
    if (Array.isArray(bandArr) && bandArr.length === n) {
      for (let i = 0; i < n; i++) {
        const hi = Number(valid[0].ys[i]) * (1 + Number(bandArr[i] || 0));
        if (Number.isFinite(hi) && hi > xMax) xMax = hi;
      }
    }
    xMax = xMax > 0 ? xMax * 1.12 : 1;

    const yMin = 0, yMax = Math.max(70, Math.ceil(Math.max(...altKm.map(Number)) / 10) * 10);
    const xTicks = niceTicks(xMin, xMax, 5);
    const yTicks = [0, 10, 20, 30, 40, 50, 60, 70];
    const pad = { l: 64, r: 18, t: 10, b: 44 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);

    const { xOf, yOf } = drawFramedAxes(ctx, pad, pw, ph, xTicks, yTicks, xMin, xMax, yMin, yMax, xLabel, "Altitude (km)");

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();

    if (Array.isArray(bandArr) && bandArr.length === n) {
      ctx.fillStyle = bandColor || "rgba(22, 163, 74, 0.16)";
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const m = Number(valid[0].ys[i]);
        const sig = Math.max(0, Number(bandArr[i] || 0));
        ctx[i === 0 ? "moveTo" : "lineTo"](xOf(Math.min(xMax, m * (1 + sig))), yOf(Number(altKm[i])));
      }
      for (let i = n - 1; i >= 0; i--) {
        const m = Number(valid[0].ys[i]);
        const sig = Math.max(0, Number(bandArr[i] || 0));
        ctx.lineTo(xOf(Math.max(0, m * (1 - sig))), yOf(Number(altKm[i])));
      }
      ctx.closePath();
      ctx.fill();
    }

    for (const s of valid) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      if (s.dash) ctx.setLineDash(s.dash);
      else ctx.setLineDash([]);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xOf(Number(s.ys[i])), py = yOf(Number(altKm[i]));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawKernelLevels(canvas, altKm, avgKernel, avgDiag) {
    const g = prepCanvas(canvas, 280);
    if (!g) return;
    const { ctx, w, h } = g;
    if (!Array.isArray(altKm) || altKm.length < 2) return;

    const rows = [];
    if (Array.isArray(avgKernel) && avgKernel.length === altKm.length) {
      for (const targetKm of KERNEL_LEVELS_KM) {
        let bestIdx = 0, bestDiff = Infinity;
        for (let i = 0; i < altKm.length; i++) {
          const diff = Math.abs(Number(altKm[i]) - targetKm);
          if (diff < bestDiff) { bestDiff = diff; bestIdx = i; }
        }
        const row = avgKernel[bestIdx];
        if (Array.isArray(row) && row.length === altKm.length) {
          const cleaned = row.map((v) => {
            const nv = Number(v);
            return (!Number.isFinite(nv) || nv < 0.02) ? 0 : nv;
          });
          rows.push({ label: `${targetKm} km`, row: cleaned, color: KERNEL_COLORS[rows.length % KERNEL_COLORS.length] });
        }
      }
    }

    renderLegend("bwd-leg-ak", rows.map((r) => ({ label: r.label, color: r.color })));

    const yTicks = [0, 10, 20, 30, 40, 50, 60, 70];
    const pad = { l: 64, r: 18, t: 10, b: 44 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);

    if (rows.length > 0) {
      let xMax = 0.2;
      for (const r of rows) for (const v of r.row) if (v > xMax) xMax = v;
      xMax *= 1.1;
      const xTicks = niceTicks(0, xMax, 5);
      const { xOf, yOf } = drawFramedAxes(ctx, pad, pw, ph, xTicks, yTicks, 0, xMax, 0, 70, "Kernel Row Weight A_ij (≥ 0.02)", "Altitude (km)");
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t, pw, ph);
      ctx.clip();
      for (const r of rows) {
        ctx.strokeStyle = r.color;
        ctx.lineWidth = 1.9;
        ctx.beginPath();
        for (let i = 0; i < altKm.length; i++) {
          const px = xOf(r.row[i]), py = yOf(Number(altKm[i]));
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.restore();
    } else if (Array.isArray(avgDiag) && avgDiag.length === altKm.length) {
      const xMax = Math.max(0.2, ...avgDiag.map(Number)) * 1.1;
      const xTicks = niceTicks(0, xMax, 5);
      const { xOf, yOf } = drawFramedAxes(ctx, pad, pw, ph, xTicks, yTicks, 0, xMax, 0, 70, "AK Diagonal (A_ii)", "Altitude (km)");
      ctx.strokeStyle = "#7c3aed";
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      for (let i = 0; i < altKm.length; i++) {
        const px = xOf(Number(avgDiag[i])), py = yOf(Number(altKm[i]));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  }

  function ensureStructure() {
    const box = document.getElementById("backward-box");
    if (!box) return;
    const titleEl = box.querySelector(".bwd-title");
    if (titleEl) titleEl.textContent = "Backward Model";

    let kpis = box.querySelector(".bwd-kpis");
    if (!kpis) {
      kpis = document.createElement("div");
      kpis.className = "bwd-kpis";
      const header = box.querySelector(".bwd-header");
      if (header) header.insertAdjacentElement("afterend", kpis);
    }
    kpis.innerHTML = `
      <div class="bwd-kpi"><span class="bwd-kpi-label">Final J</span><strong id="bwd-j">—</strong><span class="bwd-kpi-sub">MAP cost function</span></div>
      <div class="bwd-kpi"><span class="bwd-kpi-label">ITERS</span><strong id="bwd-iters">—</strong><span class="bwd-kpi-sub">LM iterations</span></div>
      <div class="bwd-kpi"><span class="bwd-kpi-label">DFS</span><strong id="bwd-dfs">—</strong><span class="bwd-kpi-sub">Degrees of freedom for signal</span></div>
      <div class="bwd-kpi"><span class="bwd-kpi-label">J / DFS</span><strong id="bwd-ratio">—</strong><span class="bwd-kpi-sub">Reduced cost ratio (&gt;100 flagged)</span></div>`;

    let strip = box.querySelector(".bwd-closure-strip");
    if (!strip) {
      strip = document.createElement("div");
      strip.className = "bwd-closure-strip";
      kpis.insertAdjacentElement("afterend", strip);
    }
    strip.id = "bwd-closure-strip";

    const gridTop = box.querySelector(".bwd-grid-top");
    const gridBot = box.querySelector(".bwd-grid-bottom");
    if (gridTop) {
      gridTop.innerHTML = `
        <div class="bwd-card">
          <div class="bwd-card-title">O<sub>3</sub> VMR vs. Altitude</div>
          <div id="bwd-leg-vmr" class="bwd-legend-bar"></div>
          <canvas id="bwd-vmr-alt-canvas" style="width:100%;height:300px;display:block;"></canvas>
        </div>
        <div class="bwd-card">
          <div class="bwd-card-title">O<sub>3</sub> Number Density n vs. Altitude</div>
          <div id="bwd-leg-nd" class="bwd-legend-bar"></div>
          <canvas id="bwd-nd-alt-canvas" style="width:100%;height:300px;display:block;"></canvas>
        </div>`;
    }
    if (gridBot) {
      gridBot.innerHTML = `
        <div class="bwd-card">
          <div class="bwd-card-title">Averaging Kernel Rows by Altitude Level</div>
          <div id="bwd-leg-ak" class="bwd-legend-bar"></div>
          <canvas id="bwd-ak-levels-canvas" style="width:100%;height:280px;display:block;"></canvas>
        </div>
        <div class="bwd-card">
          <div class="bwd-card-title">O<sub>3</sub> Volume Mixing Ratio Difference (&Delta;VMR = Retrieved &minus; Truth)</div>
          <div id="bwd-leg-dvmr" class="bwd-legend-bar"></div>
          <canvas id="bwd-dvmr-alt-canvas" style="width:100%;height:280px;display:block;"></canvas>
        </div>`;
    }

    let note = box.querySelector(".bwd-footer-note");
    if (!note) {
      note = document.createElement("div");
      note.className = "bwd-footer-note";
      box.appendChild(note);
    }
    note.id = "bwd-footer-note";
  }

  async function initBackwardPanel() {
    ensureStructure();
    const params = new URLSearchParams(window.location.search);
    const idStr = String(Number(params.get("id") ?? 0)).padStart(4, "0");

    const statusEl = document.getElementById("bwd-status");
    const readoutEl = document.getElementById("bwd-readout");
    const jEl = document.getElementById("bwd-j");
    const dfsEl = document.getElementById("bwd-dfs");
    const itersEl = document.getElementById("bwd-iters");
    const ratioEl = document.getElementById("bwd-ratio");
    const noteEl = document.getElementById("bwd-footer-note");

    try {
      const res = await fetch(`../web_data/backward/bwd_${idStr}.json`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();

      const jFinal = pickNum(d, ["cost_final", "final_j", "J", "j_final", "cost"]);
      const dfs = pickNum(d, ["dfs", "DFS", "degrees_of_freedom"]);
      const iters = pickNum(d, ["iterations", "iters", "n_iter"]);
      const ratio = (jFinal !== null && dfs && dfs > 0) ? jFinal / dfs : null;
      const isOutlier = ratio !== null && ratio > 100;

      if (jEl) jEl.textContent = jFinal !== null ? jFinal.toFixed(4) : "—";
      if (dfsEl) dfsEl.textContent = dfs !== null ? dfs.toFixed(3) : "—";
      if (itersEl) itersEl.textContent = iters !== null ? String(iters) : "—";
      if (ratioEl) ratioEl.textContent = ratio !== null ? `${ratio.toFixed(1)}×` : "—";

      if (statusEl) {
        statusEl.textContent = isOutlier ? `Event #${idStr} · HIGH J` : `Event #${idStr} · OK`;
        statusEl.classList.toggle("is-warn", Boolean(isOutlier));
      }
      if (readoutEl) readoutEl.textContent = `web_data/backward/bwd_${idStr}.json`;

      const altKm = pickArr(d, ["shell_mid_km", "alt_km"]);
      const vmrRet = pickArr(d, ["o3_vmr_retrieved"]);
      const vmrPri = pickArr(d, ["o3_vmr_prior"]);
      const vmrTru = pickArr(d, ["o3_vmr_truth"]);
      const sigma = pickArr(d, ["sigma_frac_1s"]);
      const ndRet = pickArr(d, ["o3_nd_retrieved"]);
      const ndTru = pickArr(d, ["o3_nd_truth"]);
      const akDiag = pickArr(d, ["avg_kernel_diag"]);
      const avgKernel = pickArr(d, ["avg_kernel"]);

      const vmrSeries = [
        { label: "Retrieved", ys: vmrRet, color: "#16a34a", width: 2.3 },
        { label: "Truth",     ys: vmrTru, color: "#0f172a", width: 1.7, dash: [4, 2] },
        { label: "Prior",     ys: vmrPri, color: "#64748b", width: 1.4, dot: true, dash: [2, 3] }
      ];
      renderLegend("bwd-leg-vmr", vmrSeries);
      drawAltitudeProfile(document.getElementById("bwd-vmr-alt-canvas"), altKm, vmrSeries, "O3 VMR (ppm)", sigma, "rgba(22, 163, 74, 0.16)");

      const ndSeries = [
        { label: "Retrieved n", ys: ndRet, color: "#0284c7", width: 2.3 },
        { label: "Truth n",     ys: ndTru, color: "#0f172a", width: 1.6, dash: [4, 2] }
      ];
      renderLegend("bwd-leg-nd", ndSeries);
      drawAltitudeProfile(document.getElementById("bwd-nd-alt-canvas"), altKm, ndSeries, "O3 Number Density n (cm-3)", null, null);

      drawKernelLevels(document.getElementById("bwd-ak-levels-canvas"), altKm, avgKernel, akDiag);

      renderLegend("bwd-leg-dvmr", [
        { label: "Retrieved minus Truth O3 VMR", color: "#b45309" },
        { label: "Zero difference reference", color: "#94a3b8", dash: [4, 4] }
      ]);
      drawDeltaVmrProfile(document.getElementById("bwd-dvmr-alt-canvas"), altKm, vmrTru, vmrRet);

      const vmrSt = closureStats(vmrTru, vmrRet);
      const ndSt  = closureStats(ndTru, ndRet);
      const hhRms = rmsDiff(d.i_hh_meas_ua, d.i_hh_fit_ua);
      const huRms = rmsDiff(d.i_hu_meas_ua, d.i_hu_fit_ua);

      const isProfileOutlier = vmrSt && Number.isFinite(vmrSt.r) && vmrSt.r < 0.92;
      const stripEl = document.getElementById("bwd-closure-strip");
      if (stripEl) {
        const flagCls = isOutlier ? "is-warn" : (isProfileOutlier ? "is-warn" : "is-ok");
        const flagTxt = isOutlier
          ? `Cost outlier (J/DFS ${ratio.toFixed(1)}×)`
          : (isProfileOutlier ? `Low-DFS profile outlier (r=${vmrSt.r.toFixed(3)})` : "Tight closure");
        stripEl.innerHTML = [
          vmrSt ? `<span class="bwd-closure-item">VMR r: <strong>${vmrSt.r.toFixed(4)}</strong></span>` : "",
          vmrSt ? `<span class="bwd-closure-item">Median Rel Err: <strong>${vmrSt.medPct.toFixed(2)}%</strong></span>` : "",
          vmrSt ? `<span class="bwd-closure-item">RMSE: <strong>${vmrSt.rmse.toExponential(2)}</strong> ppm</span>` : "",
          ndSt  ? `<span class="bwd-closure-item">Number Density r: <strong>${ndSt.r.toFixed(4)}</strong></span>` : "",
          (hhRms !== null && huRms !== null)
            ? `<span class="bwd-closure-item">Fit RMS (I_HH / I_Hu): <strong>${hhRms.toFixed(4)}</strong> / <strong>${huRms.toFixed(4)}</strong> µA</span>`
            : "",
          `<span class="bwd-closure-flag ${flagCls}">${flagTxt}</span>`
        ].filter(Boolean).join("");
      }

      if (noteEl) {
        noteEl.innerHTML =
          `<strong>Prior</strong> = synthetic Gaussian stratospheric O<sub>3</sub> prior (x<sub>a</sub>, peaked at 32 km) used to regularize the Optimal Estimation retrieval before assimilating measurements.`;
      }
    } catch (err) {
      if (statusEl) {
        statusEl.textContent = `Event #${idStr} · Missing`;
        statusEl.classList.remove("is-warn");
      }
      if (noteEl) noteEl.textContent = `Could not load web_data/backward/bwd_${idStr}.json (${err.message}).`;
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initBackwardPanel);
  } else {
    initBackwardPanel();
  }
})();
