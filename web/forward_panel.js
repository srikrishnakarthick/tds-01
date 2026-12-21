(function () {
  // Digitized Fig. 1B (Bhavana et al., 2022) for live Fore / Aft / Total readout
  const BH_ALPHA = [-90,-80,-70,-60,-50,-40,-30,-20,-10,0,10,20,30,40,50,60,70,80,90];
  const BH_FORE  = [0.52,0.72,0.89,0.96,1.00,0.98,0.94,0.85,0.69,0.50,0.30,0.12,0.01,0,0,0,0,0,0];
  const BH_AFT   = [0,0,0,0,0,0,0,0.10,0.28,0.47,0.66,0.84,0.93,0.98,1.00,0.98,0.91,0.76,0.55];
  function interp1D(x, xs, ys) {
    if (x <= xs[0]) return 0;
    if (x >= xs[xs.length - 1]) return 0;
    for (let i = 0; i < xs.length - 1; i++) {
      if (x >= xs[i] && x <= xs[i + 1]) {
        const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
        return ys[i] + t * (ys[i + 1] - ys[i]);
      }
    }
    return 0;
  }

  let fwdData = null;
  let lastWallMs = performance.now();

  // Independent per-box playback state (latest command always wins)
  const boxes = {
    b1: { name: "Box 1 (Space 3D)", playing: false, speed: 1, t: 0, initialized: false },
    b2: { name: "Box 2 (Geodesic)", playing: false, speed: 1, t: 0, initialized: false },
    b3: { name: "Box 3 (2D Map)",   playing: false, speed: 1, t: 0, initialized: false },
    b4: { name: "Box 4 (Regional)", playing: false, speed: 1, t: 0, initialized: false },
    b5: { name: "Box 5 (Forward)",  playing: false, speed: 1, t: 0, initialized: false }
  };

  function getSpan() {
    const s0 = typeof baseStartSec !== "undefined" ? baseStartSec : 0;
    const s1 = typeof baseEndSec !== "undefined" ? baseEndSec : 75;
    return { s0, s1, span: Math.max(1e-6, s1 - s0) };
  }

  function advanceTime(st, dtSec) {
    const { s0, s1, span } = getSpan();
    if (!st.initialized) {
      st.t = typeof simTimeSec !== "undefined" ? simTimeSec : s0;
      st.initialized = true;
    }
    if (st.playing) {
      st.t += dtSec * st.speed;
      if (st.t > s1) st.t = s0 + ((st.t - s0) % span);
    }
  }

  // --- Global Top Control Bar (Run All / Pause All / Reset All) ---
  function injectGlobalBar() {
    if (document.getElementById("global-playback-bar")) return;
    const bar = document.createElement("div");
    bar.id = "global-playback-bar";
    bar.style.cssText =
      "position:sticky;top:0;z-index:100;display:flex;align-items:center;justify-content:space-between;" +
      "flex-wrap:wrap;gap:10px;padding:8px 16px;background:#0f172a;color:#f8fafc;" +
      "border-bottom:2px solid #334155;font-family:system-ui,sans-serif;font-size:0.84rem;";

    bar.innerHTML = `
      <div style="font-weight:700;letter-spacing:0.01em;">Master Playback Controls</div>
      <div style="display:flex;align-items:center;gap:8px;">
        <button id="global-toggle-all" type="button" style="padding:5px 12px;border:none;border-radius:6px;background:#22c55e;color:#052e16;font-weight:700;cursor:pointer;">▶ Run All</button>
        <button id="global-reset-all" type="button" style="padding:5px 12px;border:1px solid #64748b;border-radius:6px;background:#1e293b;color:#f8fafc;font-weight:600;cursor:pointer;">↺ Reset All</button>
        <select id="global-speed-all" style="padding:4px 8px;border:1px solid #64748b;border-radius:6px;background:#1e293b;color:#f8fafc;font-weight:600;cursor:pointer;">
          <option value="0.5">0.5×</option>
          <option value="1" selected>1×</option>
          <option value="2">2×</option>
          <option value="5">5×</option>
          <option value="10">10×</option>
        </select>
      </div>
    `;
    document.body.insertBefore(bar, document.body.firstChild);

    // Master commands override every box immediately (latest command wins)
    const toggleAllBtn = document.getElementById("global-toggle-all");
    toggleAllBtn.addEventListener("click", () => {
      const anyPaused = Object.values(boxes).some((b) => !b.playing);
      Object.values(boxes).forEach((b) => { b.playing = anyPaused; });
      toggleAllBtn.textContent = anyPaused ? "⏸ Pause All" : "▶ Run All";
      toggleAllBtn.style.background = anyPaused ? "#f59e0b" : "#22c55e";
      toggleAllBtn.style.color = anyPaused ? "#451a03" : "#052e16";
      syncAllBoxButtons();
    });
    document.getElementById("global-reset-all").addEventListener("click", () => {
      const { s0 } = getSpan();
      Object.values(boxes).forEach((b) => { b.t = s0; b.initialized = true; });
      if (typeof simTimeSec !== "undefined") simTimeSec = s0;
      renderAllBoxes();
    });
    document.getElementById("global-speed-all").addEventListener("change", (e) => {
      const val = Number(e.target.value);
      Object.values(boxes).forEach((b) => { b.speed = val; });
      syncAllBoxButtons();
    });
  }

  // --- Wire each box's own Play/Pause & Speed buttons independently ---
  function wireBoxControls(containerSelector, boxKey, isBox5) {
    const root = document.querySelector(containerSelector);
    if (!root) return;

    // For Box 5, inject its controls if missing
    if (isBox5 && !document.getElementById("fwd-play-btn")) {
      const header = root.firstElementChild;
      if (header) {
        const controls = document.createElement("div");
        controls.style.cssText = "display:flex;align-items:center;gap:8px;";
        controls.innerHTML =
          `<button id="fwd-play-btn" type="button" class="sync-play-btn" style="padding:4px 10px;font-size:0.78rem;font-weight:600;border:1px solid #cbd5e1;border-radius:6px;background:#ffffff;color:#0f172a;cursor:pointer;">▶ Play</button>` +
          `<select id="fwd-speed-sel" class="sync-speed-sel" style="padding:4px 6px;font-size:0.78rem;border:1px solid #cbd5e1;border-radius:6px;background:#ffffff;color:#0f172a;cursor:pointer;">` +
          `<option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="5">5×</option><option value="10">10×</option></select>`;
        const readout = document.getElementById("fwd-readout");
        if (readout) header.insertBefore(controls, readout);
        else header.appendChild(controls);
      }
    }

    // Intercept play/pause button clicks in capture phase so event.js's global toggle cannot interfere
    const playBtn = root.querySelector(".sync-play-btn, #btn-play");
    if (playBtn && !playBtn.dataset.indepWired) {
      playBtn.dataset.indepWired = "1";
      playBtn.dataset.boxKey = boxKey;
      playBtn.addEventListener("click", (e) => {
        e.stopImmediatePropagation();
        e.preventDefault();
        boxes[boxKey].playing = !boxes[boxKey].playing;
        syncAllBoxButtons();
      }, true);
    }

    // Intercept speed select changes in capture phase so only this box changes speed
    const spdSel = root.querySelector(".sync-speed-sel, #speed-select");
    if (spdSel && !spdSel.dataset.indepWired) {
      spdSel.dataset.indepWired = "1";
      spdSel.dataset.boxKey = boxKey;
      spdSel.addEventListener("change", (e) => {
        e.stopImmediatePropagation();
        boxes[boxKey].speed = Number(e.target.value);
        syncAllBoxButtons();
      }, true);
    }
  }

  function syncAllBoxButtons() {
    document.querySelectorAll("[data-box-key]").forEach((el) => {
      const st = boxes[el.dataset.boxKey];
      if (!st) return;
      if (el.tagName === "BUTTON") {
        el.textContent = st.playing ? "⏸ Pause" : "▶ Play";
      } else if (el.tagName === "SELECT") {
        el.value = String(st.speed);
      }
    });
  }

  // --- Shared Canvas Helpers ---
  function resizeCanvas(canvas, ctx) {
    if (!canvas || !ctx) return { w: 0, h: 0 };
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 300;
    const h = canvas.clientHeight || 240;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h };
  }

  function drawSubLabel(ctx, base, sub, x, y, opts) {
    const o = opts || {};
    ctx.save();
    ctx.translate(x, y);
    if (o.rotate) ctx.rotate(o.rotate);
    ctx.fillStyle = o.color || "#0f172a";
    const mainFont = o.font || "12px system-ui, sans-serif";
    const subFont = o.subFont || "9px system-ui, sans-serif";
    ctx.font = mainFont;
    const wBase = ctx.measureText(base).width;
    ctx.font = subFont;
    const wSub = ctx.measureText(sub).width;
    const wTail = o.tail ? (() => { ctx.font = mainFont; return ctx.measureText(o.tail).width; })() : 0;
    let curX = -(wBase + wSub + wTail) / 2;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = mainFont; ctx.fillText(base, curX, 0); curX += wBase;
    ctx.font = subFont;  ctx.fillText(sub, curX, 4);  curX += wSub;
    if (o.tail) { ctx.font = mainFont; ctx.fillText(o.tail, curX, 0); }
    ctx.restore();
  }

  function drawPubGrid(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf) {
    ctx.save();
    ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 0.6; ctx.beginPath();
    for (const x of (xMin || [])) { const px = xOf(x); if (px > pad.l && px < pad.l + pw) { ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); } }
    for (const y of (yMin || [])) { const py = yOf(y); if (py > pad.t && py < pad.t + ph) { ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); } }
    ctx.stroke();

    ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 0.9; ctx.beginPath();
    for (const x of (xMaj || [])) { const px = xOf(x); if (px > pad.l && px < pad.l + pw) { ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); } }
    for (const y of (yMaj || [])) { const py = yOf(y); if (py > pad.t && py < pad.t + ph) { ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); } }
    ctx.stroke();
    ctx.restore();
  }

  function drawPubFrame(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf) {
    ctx.save();
    ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.8; ctx.strokeRect(pad.l, pad.t, pw, ph);
    const tMaj = 5, tMin = 3;
    ctx.lineWidth = 1.2; ctx.beginPath();
    for (const x of (xMaj || [])) { const px = xOf(x); if (px >= pad.l && px <= pad.l + pw) { ctx.moveTo(px, pad.t + ph); ctx.lineTo(px, pad.t + ph - tMaj); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + tMaj); } }
    for (const x of (xMin || [])) { const px = xOf(x); if (px > pad.l && px < pad.l + pw) { ctx.moveTo(px, pad.t + ph); ctx.lineTo(px, pad.t + ph - tMin); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + tMin); } }
    for (const y of (yMaj || [])) { const py = yOf(y); if (py >= pad.t && py <= pad.t + ph) { ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + tMaj, py); ctx.moveTo(pad.l + pw, py); ctx.lineTo(pad.l + pw - tMaj, py); } }
    for (const y of (yMin || [])) { const py = yOf(y); if (py > pad.t && py < pad.t + ph) { ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + tMin, py); ctx.moveTo(pad.l + pw, py); ctx.lineTo(pad.l + pw - tMin, py); } }
    ctx.stroke();
    ctx.restore();
  }

  window.drawPubGrid = drawPubGrid;
  window.drawPubFrame = drawPubFrame;

  // --- Box 1 Satellite Altitude ---
  function updateBox1Altitude(s) {
    if (!s || !s.r_s) return;
    const eqR = typeof EARTH_R !== "undefined" ? EARTH_R : 6378.137;
    const flat = typeof FLATTENING !== "undefined" ? FLATTENING : 1 / 298.257223563;
    const x = s.r_s[0], y = s.r_s[1], z = s.r_s[2];
    const r = Math.hypot(x, y, z);
    const sinLat = z / Math.max(1e-9, r);
    const altKm = r - eqR * (1.0 - flat * sinLat * sinLat);

    const rsEl = document.getElementById("kpi-rs");
    if (rsEl) rsEl.textContent = `${altKm.toFixed(1)} km`;

    const vBox = document.getElementById("viewer-box");
    if (vBox) {
      let badge = document.getElementById("live-sat-alt-badge");
      if (!badge) {
        badge = document.createElement("div");
        badge.id = "live-sat-alt-badge";
        badge.style.cssText =
          "position:absolute;top:52px;right:14px;background:rgba(15,23,42,0.86);color:#f8fafc;" +
          "border:1px solid #334155;border-radius:6px;padding:4px 10px;font-size:0.76rem;" +
          "font-weight:600;font-variant-numeric:tabular-nums;z-index:20;pointer-events:none;";
        if (getComputedStyle(vBox).position === "static") vBox.style.position = "relative";
        vBox.appendChild(badge);
      }
      badge.textContent = `Sat Alt: ${altKm.toFixed(1)} km`;
    }
  }

  // --- Box 4 Styling Overlay ---
  function overlayBox4Styling() {
    const tsC = document.getElementById("chart-timeseries");
    if (tsC && typeof eventFractionSeries !== "undefined" && eventFractionSeries && eventFractionSeries.length > 1) {
      const ctx = tsC.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const w = tsC.width / dpr, h = tsC.height / dpr;
      const pad = { l: 48, r: 52, t: 10, b: 40 };
      const pw = Math.max(10, w - pad.l - pad.r), ph = Math.max(10, h - pad.t - pad.b);
      const tMax = Math.max(1e-6, eventFractionSeries[eventFractionSeries.length - 1].elapsed);
      const tStep = (() => { const r = tMax / 5; const p = Math.pow(10, Math.floor(Math.log10(Math.max(1e-6, r)))); const m = r / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p; })();
      const xOf = (t) => pad.l + (t / tMax) * pw, yOf = (p) => pad.t + (1 - p) * ph;
      const xMaj = [], xMin = [];
      for (let tv = 0; tv <= tMax; tv += tStep) xMaj.push(tv);
      for (let tv = 0; tv <= tMax; tv += tStep / 4) xMin.push(tv);
      const yMaj = [0, 0.25, 0.5, 0.75, 1];
      const yMin = []; for (let i = 0; i <= 16; i++) yMin.push(i / 16);
      drawPubFrame(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);
    }

    const shC = document.getElementById("chart-shells");
    if (shC) {
      const ctx = shC.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const w = shC.width / dpr, h = shC.height / dpr;
      const pad = { l: 48, r: 16, t: 10, b: 40 };
      const pw = Math.max(10, w - pad.l - pad.r), ph = Math.max(10, h - pad.t - pad.b);
      const xOf = (v) => pad.l + (v / 100) * pw, yOf = (alt) => pad.t + (1 - alt / 70) * ph;
      const xMaj = [0, 25, 50, 75, 100];
      const xMin = []; for (let v = 0; v <= 100; v += 12.5) xMin.push(v);
      const yMaj = [0, 20, 40, 60];
      const yMin = []; for (let alt = 0; alt <= 70; alt += 5) yMin.push(alt);
      ctx.save(); ctx.globalCompositeOperation = "destination-over";
      drawPubGrid(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);
      ctx.restore();
      drawPubFrame(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);
    }

    const brC = document.getElementById("chart-breakdown");
    if (brC) {
      const ctx = brC.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const w = brC.width / dpr, h = brC.height / dpr;
      const pad = { l: 46, r: 12, t: 10, b: 56 };
      const pw = Math.max(10, w - pad.l - pad.r), ph = Math.max(10, h - pad.t - pad.b);
      const xOf = (v) => pad.l + v * pw, yOf = (v) => pad.t + (1 - v / 100) * ph;
      const yMaj = [0, 25, 50, 75, 100];
      const yMin = []; for (let v = 0; v <= 100; v += 12.5) yMin.push(v);
      ctx.save(); ctx.globalCompositeOperation = "destination-over";
      drawPubGrid(ctx, pad, pw, ph, [], [], yMaj, yMin, xOf, yOf);
      ctx.restore();
      drawPubFrame(ctx, pad, pw, ph, [], [], yMaj, yMin, xOf, yOf);
    }
  }

  // --- Box 5 Forward Model Rendering ---
  function drawCurrentCurve(canvas, ctx, tArr, yArr, elapsed, color, subText) {
    if (!canvas || !ctx || !tArr || !yArr || tArr.length < 2) return;
    const { w, h } = resizeCanvas(canvas, ctx);
    ctx.clearRect(0, 0, w, h);
    const pad = { l: 54, r: 16, t: 12, b: 40 };
    const pw = Math.max(10, w - pad.l - pad.r), ph = Math.max(10, h - pad.t - pad.b);
    const tMax = Math.max(1e-6, tArr[tArr.length - 1]);
    let yMax = 0;
    for (let i = 0; i < yArr.length; i++) if (yArr[i] > yMax) yMax = yArr[i];
    yMax = yMax > 0 ? yMax * 1.12 : 1;
    const xOf = (t) => pad.l + (t / tMax) * pw, yOf = (v) => pad.t + (1 - v / yMax) * ph;
    const tStep = (() => { const r = tMax / 5; const p = Math.pow(10, Math.floor(Math.log10(Math.max(1e-6, r)))); const m = r / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p; })();
    const xMaj = [], xMin = [];
    for (let tv = 0; tv <= tMax; tv += tStep) xMaj.push(tv);
    for (let tv = 0; tv <= tMax; tv += tStep / 4) xMin.push(tv);
    const yMaj = [0, yMax * 0.25, yMax * 0.5, yMax * 0.75, yMax];
    const yMin = []; for (let i = 0; i <= 16; i++) yMin.push((yMax * i) / 16);

    drawPubGrid(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i < tArr.length; i++) {
      const px = xOf(tArr[i]), py = yOf(yArr[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke(); ctx.restore();

    const cx = xOf(Math.max(0, Math.min(tMax, elapsed)));
    ctx.save(); ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke(); ctx.restore();

    drawPubFrame(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);

    ctx.fillStyle = "#1e293b"; ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) { const v = (yMax * i) / 4; ctx.fillText(v.toFixed(v < 1 ? 2 : 1), pad.l - 6, yOf(v)); }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let tv = 0; tv <= tMax; tv += tStep) ctx.fillText(String(tv), xOf(tv), pad.t + ph + 6);
    ctx.font = "12px system-ui, sans-serif"; ctx.fillText("Elapsed Event Time (s)", pad.l + pw / 2, h - 15);
    drawSubLabel(ctx, "I", subText, 14, pad.t + ph / 2, { rotate: -Math.PI / 2, tail: " (µA)" });
  }

  function drawVoxelCurve(canvas, _tArr, meanArr, devArr, _elapsed, color, fillRgba, xLabel) {
    if (!canvas || !meanArr || meanArr.length < 2) return;
    const ctx = canvas.getContext("2d");
    const { w, h } = resizeCanvas(canvas, ctx);
    ctx.clearRect(0, 0, w, h);
    const pad = { l: 50, r: 16, t: 12, b: 40 };
    const pw = Math.max(10, w - pad.l - pad.r), ph = Math.max(10, h - pad.t - pad.b);

    const n = meanArr.length;
    const altMax = 70;
    let xMax = 0;
    for (let i = 0; i < n; i++) {
      const hi = meanArr[i] + (devArr && devArr[i] ? devArr[i] : 0);
      if (hi > xMax) xMax = hi;
    }
    xMax = xMax > 0 ? xMax * 1.15 : 1;

    const xOf = (v) => pad.l + (v / xMax) * pw;
    const yOf = (alt) => pad.t + (1 - alt / altMax) * ph;
    const altOf = (i) => ((i + 0.5) / n) * altMax;

    const xMaj = [0, xMax * 0.25, xMax * 0.5, xMax * 0.75, xMax];
    const xMin = []; for (let i = 0; i <= 16; i++) xMin.push((xMax * i) / 16);
    const yMaj = [0, 10, 20, 30, 40, 50, 60, 70];
    const yMin = []; for (let a = 0; a <= 70; a += 5) yMin.push(a);

    drawPubGrid(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);

    if (devArr && devArr.length === n) {
      ctx.save();
      ctx.fillStyle = fillRgba;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xOf(meanArr[i] + devArr[i]), py = yOf(altOf(i));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (let i = n - 1; i >= 0; i--) {
        ctx.lineTo(xOf(Math.max(0, meanArr[i] - devArr[i])), yOf(altOf(i)));
      }
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const px = xOf(meanArr[i]), py = yOf(altOf(i));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    drawPubFrame(ctx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);

    ctx.fillStyle = "#1e293b";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const a of yMaj) ctx.fillText(String(a), pad.l - 6, yOf(a));

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const v = (xMax * i) / 4;
      ctx.fillText(v.toFixed(v < 1 ? 2 : 1), xOf(v), pad.t + ph + 6);
    }

    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText(xLabel, pad.l + pw / 2, h - 15);
    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Altitude (km)", 0, 0);
    ctx.restore();
  }

  function renderForward(elapsed) {
    if (!fwdData) return;
    const specCanvas = document.getElementById("fwd-spec-canvas");
    const ihhCanvas = document.getElementById("fwd-ihh-canvas");
    const ihuCanvas = document.getElementById("fwd-ihu-canvas");
    if (!specCanvas || !ihhCanvas || !ihuCanvas) return;

    const specCtx = specCanvas.getContext("2d");
    const ihhCtx = ihhCanvas.getContext("2d");
    const ihuCtx = ihuCanvas.getContext("2d");
    const tArr = fwdData.t_elapsed || [];
    if (tArr.length === 0) return;

    let idx = 0, best = Infinity;
    for (let i = 0; i < tArr.length; i++) {
      const d = Math.abs(tArr[i] - elapsed);
      if (d < best) { best = d; idx = i; }
    }

    const rEl = document.getElementById("fwd-readout");
    if (rEl) {
      const ihh = fwdData.I_HH_uA ? fwdData.I_HH_uA[idx] : 0;
      const ihu = fwdData.I_Hu_uA ? fwdData.I_Hu_uA[idx] : 0;
      const aVal = fwdData.alpha_deg ? Number(fwdData.alpha_deg[idx]) : 0;
      const gFore = interp1D(aVal, BH_ALPHA, BH_FORE);
      const gAft  = interp1D(aVal, BH_ALPHA, BH_AFT);
      let activeCase = "Both (Crossover)";
      if (aVal <= -30) activeCase = "Fore Only";
      else if (aVal >= 30) activeCase = "Aft Only";
      const vmr = fwdData.o3_vmr_mean_ppm ? Number(fwdData.o3_vmr_mean_ppm[idx]) : NaN;
      const vmrDev = fwdData.o3_vmr_max_dev_ppm ? Number(fwdData.o3_vmr_max_dev_ppm[idx]) : NaN;
      const nd = fwdData.o3_nd_mean_1e12 ? Number(fwdData.o3_nd_mean_1e12[idx]) : NaN;
      const ndDev = fwdData.o3_nd_max_dev_1e12 ? Number(fwdData.o3_nd_max_dev_1e12[idx]) : NaN;
      let lstStr = "—";
      if (fwdData.centroid_lon_deg) {
        const tSec = (fwdData.t_start_sec || 0) + elapsed;
        const d = new Date(tSec * 1000);
        const utcHr = d.getUTCHours() + d.getUTCMinutes() / 60 + d.getUTCSeconds() / 3600;
        const lon = Number(fwdData.centroid_lon_deg[idx]);
        const localHr = ((utcHr + lon / 15.0) % 24 + 24) % 24;
        const h24 = Math.floor(localHr);
        const m = Math.floor((localHr - h24) * 60);
        const ampm = h24 >= 12 ? "PM" : "AM";
        const h12 = h24 % 12 === 0 ? 12 : h24 % 12;
        lstStr = `${h12}:${String(m).padStart(2, "0")} ${ampm}`;
      }
      rEl.innerHTML =
        `t: ${elapsed.toFixed(1)} s &middot; ` +
        `I<sub>HH</sub>: ${Number(ihh).toFixed(3)} &mu;A &middot; ` +
        `I<sub>Hu</sub>: ${Number(ihu).toFixed(3)} &mu;A &middot; ` +
        `&alpha;: ${aVal.toFixed(1)}&deg; &middot; ` +
        `g<sub>fore</sub>: ${gFore.toFixed(3)} &middot; ` +
        `g<sub>aft</sub>: ${gAft.toFixed(3)} &middot; ` +
        `<strong>${activeCase}</strong>` +
        `<br><span style="color:#0284c7;font-weight:600;">3D Voxel:</span> ` +
        `O<sub>3</sub> VMR: ${isNaN(vmr) ? "—" : vmr.toFixed(3)} &plusmn; ${isNaN(vmrDev) ? "—" : vmrDev.toFixed(3)} ppm &middot; ` +
        `n: ${isNaN(nd) ? "—" : nd.toFixed(3)} &plusmn; ${isNaN(ndDev) ? "—" : ndDev.toFixed(3)} &times;10<sup>12</sup> cm<sup>-3</sup> &middot; ` +
        `Local Time: ${lstStr}`;
    }

    {
      const { w, h } = resizeCanvas(specCanvas, specCtx);
      specCtx.clearRect(0, 0, w, h);
      const pad = { l: 50, r: 16, t: 12, b: 40 };
      const pw = Math.max(10, w - pad.l - pad.r), ph = Math.max(10, h - pad.t - pad.b);
      const wl = fwdData.wl_nm || [];
      const E = (fwdData.E_spec && fwdData.E_spec[idx]) || [];
      const Etoa = fwdData.E_toa || [];
      const wlMin = wl.length ? wl[0] : 200, wlMax = wl.length ? wl[wl.length - 1] : 400;
      let yMax = 0;
      for (let i = 0; i < E.length; i++) if (E[i] > yMax) yMax = E[i];
      for (let i = 0; i < Etoa.length; i++) if (Etoa[i] > yMax) yMax = Etoa[i];
      yMax = yMax > 0 ? yMax * 1.12 : 1;

      const xOf = (lv) => pad.l + ((lv - wlMin) / Math.max(1, wlMax - wlMin)) * pw;
      const yOf = (v) => pad.t + (1 - v / yMax) * ph;
      const xMaj = [], xMin = [];
      for (let lv = Math.ceil(wlMin / 50) * 50; lv <= wlMax; lv += 50) xMaj.push(lv);
      for (let lv = Math.ceil(wlMin / 10) * 10; lv <= wlMax; lv += 10) xMin.push(lv);
      const yMaj = [0, yMax * 0.25, yMax * 0.5, yMax * 0.75, yMax];
      const yMin = []; for (let i = 0; i <= 16; i++) yMin.push((yMax * i) / 16);

      drawPubGrid(specCtx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);

      if (wl.length > 1 && Etoa.length === wl.length) {
        specCtx.save(); specCtx.strokeStyle = "#334155"; specCtx.lineWidth = 1.6; specCtx.setLineDash([5, 3]);
        specCtx.beginPath();
        for (let i = 0; i < wl.length; i++) { const px = xOf(wl[i]), py = yOf(Etoa[i]); if (i === 0) specCtx.moveTo(px, py); else specCtx.lineTo(px, py); }
        specCtx.stroke(); specCtx.restore();
      }
      if (wl.length > 1 && E.length === wl.length) {
        specCtx.save(); specCtx.strokeStyle = "#7c3aed"; specCtx.lineWidth = 2; specCtx.beginPath();
        for (let i = 0; i < wl.length; i++) { const px = xOf(wl[i]), py = yOf(E[i]); if (i === 0) specCtx.moveTo(px, py); else specCtx.lineTo(px, py); }
        specCtx.stroke(); specCtx.restore();
      }

      drawPubFrame(specCtx, pad, pw, ph, xMaj, xMin, yMaj, yMin, xOf, yOf);

      specCtx.fillStyle = "#1e293b"; specCtx.font = "11px system-ui, sans-serif";
      specCtx.textAlign = "right"; specCtx.textBaseline = "middle";
      for (let i = 0; i <= 4; i++) specCtx.fillText((yMax * (i / 4)).toFixed(2), pad.l - 6, yOf((yMax * i) / 4));
      specCtx.textAlign = "center"; specCtx.textBaseline = "top";
      for (const lv of xMaj) specCtx.fillText(String(lv), xOf(lv), pad.t + ph + 6);
      specCtx.font = "12px system-ui, sans-serif"; specCtx.fillText("Wavelength (nm)", pad.l + pw / 2, h - 15);
      specCtx.save(); specCtx.translate(14, pad.t + ph / 2); specCtx.rotate(-Math.PI / 2);
      specCtx.textAlign = "center"; specCtx.textBaseline = "middle"; specCtx.fillText("E (W/m²/nm)", 0, 0); specCtx.restore();
    }

    drawCurrentCurve(ihhCanvas, ihhCtx, tArr, fwdData.I_HH_uA, elapsed, "#0284c7", "HH");
    drawCurrentCurve(ihuCanvas, ihuCtx, tArr, fwdData.I_Hu_uA, elapsed, "#f97316", "Hu");
    drawVoxelCurve(
      document.getElementById("fwd-o3-vmr-canvas"),
      tArr,
      fwdData.o3_vmr_mean_ppm,
      fwdData.o3_vmr_max_dev_ppm,
      elapsed,
      "#16a34a",
      "rgba(22, 163, 74, 0.18)",
      "O3 VMR (ppm)"
    );
    drawVoxelCurve(
      document.getElementById("fwd-o3-nd-canvas"),
      tArr,
      fwdData.o3_nd_mean_1e12,
      fwdData.o3_nd_max_dev_1e12,
      elapsed,
      "#0d9488",
      "rgba(13, 148, 136, 0.18)",
      "n (1e12 cm-3)"
    );
  }

  function renderAllBoxes() {
    if (typeof sampleEventAt !== "function") return;
    const { s0 } = getSpan();

    // Box 1: Space 3D view (update only Box 1's own time)
    const s1 = sampleEventAt(boxes.b1.t);
    if (s1 && typeof getHeliocentric === "function" && typeof satGroup !== "undefined" && satGroup) {
      const { rEarth, rSc } = getHeliocentric(s1);
      if (typeof earthTiltGroup !== "undefined" && earthTiltGroup) earthTiltGroup.position.copy(rEarth);
      if (typeof earthSpinGroup !== "undefined" && earthSpinGroup && typeof computeGmstRad === "function") {
        earthSpinGroup.rotation.y = computeGmstRad(boxes.b1.t);
      }
      satGroup.position.copy(rSc);
      satGroup.lookAt(0, 0, 0);

      // Keep the solar occultation cone & ray locked to the satellite
      const toSun = rSc.clone().negate();
      const distSun = toSun.length();
      const uHat = toSun.clone().normalize();
      if (typeof coneMesh !== "undefined" && coneMesh) {
        coneMesh.position.copy(rSc);
        coneMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), uHat);
        coneMesh.scale.set(SUN_R, distSun, SUN_R);
      }
      if (typeof rayLine !== "undefined" && rayLine) {
        rayLine.geometry.dispose();
        rayLine.geometry = new THREE.BufferGeometry().setFromPoints([rSc, new THREE.Vector3(0, 0, 0)]);
      }

      const utcEl = document.getElementById("kpi-utc");
      if (utcEl && typeof formatUtc === "function") utcEl.textContent = formatUtc(boxes.b1.t);
      const htpEl = document.getElementById("kpi-htp");
      if (htpEl) htpEl.textContent = `${s1.h_tp.toFixed(2)} km`;
      updateBox1Altitude(s1);
    }

    // Box 2: Geodesic Limb 3D view
    const s2 = sampleEventAt(boxes.b2.t);
    if (s2 && typeof updateGeoScene === "function") updateGeoScene(s2);

    // Box 3: 2D Equirectangular Map
    const s3 = sampleEventAt(boxes.b3.t);
    if (s3 && typeof updateMapCanvas === "function") updateMapCanvas(s3);

    // Box 4: Regional Contribution Charts
    const s4 = sampleEventAt(boxes.b4.t);
    if (s4 && typeof updateCharts === "function") {
      updateCharts(s4);
      overlayBox4Styling();
    }

    // Box 5: Forward Model Charts
    renderForward(Math.max(0, boxes.b5.t - s0));
  }

  async function initIndependentPlayback() {
    injectGlobalBar();
    wireBoxControls("#viewer-box", "b1", false);
    wireBoxControls("#geo-box", "b2", false);
    wireBoxControls("#map-box", "b3", false);
    wireBoxControls("#charts-box", "b4", false);
    wireBoxControls("#forward-box", "b5", true);
    syncAllBoxButtons();

    // Prevent event.js's global clock from fighting our independent per-box clocks
    if (typeof isPlaying !== "undefined") isPlaying = false;

    const params = new URLSearchParams(window.location.search);
    const padded = String(Number(params.get("id") ?? 0)).padStart(4, "0");
    try {
      const res = await fetch(`../web_data/forward/fwd_${padded}.json`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      fwdData = await res.json();
    } catch (e) {
      const rEl = document.getElementById("fwd-readout");
      if (rEl) rEl.textContent = `Forward data not found (web_data/forward/fwd_${padded}.json)`;
    }

    lastWallMs = performance.now();
    function tick(nowMs) {
      const dt = Math.min(0.1, (nowMs - lastWallMs) / 1000.0);
      lastWallMs = nowMs;

      // Advance each box independently
      Object.values(boxes).forEach((b) => advanceTime(b, dt));
      renderAllBoxes();

      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initIndependentPlayback);
  } else {
    initIndependentPlayback();
  }
})();
