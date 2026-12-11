const EPOCH_MS = Date.parse("2027-01-15T10:31:00.000Z");
const EARTH_R = 6378.137;
const ATM_R = 6448.137;

let eventsIndex = [];
let currentEvent = null;
let currentStepIdx = 0;
let isPlaying = false;
let animFrameId = null;
let playAnchorWallMs = 0;
let playAnchorSimSec = 0;
let mapView = { lat: 0, lon: 0, scale: 1.0, centered: false };
let mapRevision = 1;

// Three.js scene globals (true 1:1 km scale, fixed ECI TOD Earth)
let scene, camera, renderer, controls;
let earthGroup, earthMesh, atmMesh, scMesh, tpMesh, rayLine, orbitLine;

function getThemeColors() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  return isLight
    ? {
        font: "#1e293b",
        grid: "#e2e8f0",
        land: "#cbd5e1",
        ocean: "#f8fafc",
        country: "#94a3b8",
        coast: "#64748b",
        allTracks: "rgba(100, 116, 139, 0.25)",
        legendBg: "rgba(255, 255, 255, 0.86)",
        cursor: "#0f172a",
        earthWire: 0x1d4ed8,
        atmWire: 0x0284c7
      }
    : {
        font: "#cbd5e1",
        grid: "#1e293b",
        land: "#1e293b",
        ocean: "#0b0f17",
        country: "#334155",
        coast: "#475569",
        allTracks: "rgba(148, 163, 184, 0.22)",
        legendBg: "rgba(15, 23, 42, 0.82)",
        cursor: "#ffffff",
        earthWire: 0x2563eb,
        atmWire: 0x38bdf8
      };
}

function classifyRegion(lat, lon) {
  if (lat <= -60) return "Antarctica";
  if (lat > -60 && lat <= -45) return "Southern Ocean";
  if (lat >= 66) return "Arctic Ocean";

  if (lat >= -56 && lat <= 13 && lon >= -82 && lon <= -34) {
    if (lat < -5 && lon < -76) return "Pacific Ocean";
    if (lat > 8 && lon > -60) return "Atlantic Ocean";
    return "South America";
  }
  if (lat > 13 && lat <= 72 && lon >= -168 && lon <= -52) {
    if (lat < 30 && lon < -115) return "Pacific Ocean";
    if (lat < 30 && lon > -78) return "Atlantic Ocean";
    return "North America";
  }
  if (lat >= -35 && lat <= 37 && lon >= -18 && lon <= 52) {
    if (lat > 30 && lon < -6) return "Atlantic Ocean";
    if (lat < 11 && lon > 42 && lat > -12) return "Indian Ocean";
    if (lat < -10 && lon > 41 && lon < 51 && lat > -26) return "Africa";
    if (lat < -10 && lon > 40) return "Indian Ocean";
    return "Africa";
  }
  if (lat > 36 && lat <= 71 && lon >= -10 && lon <= 60) return "Europe";
  if (lat >= 5 && lat <= 77 && lon > 26 && lon <= 180) {
    if (lat < 22 && lon >= 55 && lon <= 100 && !(lat > 7 && lon >= 72 && lon <= 86)) return "Indian Ocean";
    if (lat < 18 && lon > 125) return "Pacific Ocean";
    return "Asia";
  }
  if (lat >= -47 && lat <= -10 && lon >= 112 && lon <= 179) return "Oceania";

  if (lon >= 20 && lon < 147 && lat < 25) return "Indian Ocean";
  if ((lon >= 147 && lon <= 180) || (lon >= -180 && lon < -70)) return "Pacific Ocean";
  return "Atlantic Ocean";
}

function classifyEventRegion(ev) {
  if (!ev.centroid_track || ev.centroid_track.length === 0) return "Pacific Ocean";
  const mid = ev.centroid_track[Math.floor(ev.centroid_track.length / 2)];
  return classifyRegion(mid[0], mid[1]);
}

function formatUtc(tSec) {
  const d = new Date(EPOCH_MS + tSec * 1000);
  return d.toISOString().replace("T", " ").replace("Z", " UTC");
}

function unwrapRing(poly) {
  if (!poly || poly.length === 0) return { lats: [], lons: [] };
  const lats = [];
  const lons = [];
  let prevLon = poly[0][1];
  for (let i = 0; i <= poly.length; i++) {
    const pt = poly[i % poly.length];
    let lon = pt[1];
    while (lon - prevLon > 180) lon -= 360;
    while (lon - prevLon < -180) lon += 360;
    prevLon = lon;
    lats.push(pt[0]);
    lons.push(lon);
  }
  return { lats, lons };
}

function initThreeScene() {
  const container = document.getElementById("three-container");
  const w = container.clientWidth || 400;
  const h = container.clientHeight || 300;

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(40, w / h, 100, 400000);
  camera.position.set(22000, 14000, 26000);

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(window.devicePixelRatio);
  container.appendChild(renderer.domElement);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  // Fixed ECI TOD WGS-84 Earth (a = 6378.137 km, b = 6356.752 km)
  earthGroup = new THREE.Group();
  const earthGeo = new THREE.SphereGeometry(EARTH_R, 40, 28);
  earthGeo.scale(1, 1 - 1 / 298.257223563, 1);
  earthMesh = new THREE.Mesh(
    earthGeo,
    new THREE.MeshBasicMaterial({ color: 0x2563eb, wireframe: true, transparent: true, opacity: 0.38 })
  );
  earthGroup.add(earthMesh);

  // ECI Celestial Equator ring
  const eqPts = [];
  for (let i = 0; i <= 72; i++) {
    const a = (i / 72) * Math.PI * 2;
    eqPts.push(new THREE.Vector3(EARTH_R * Math.cos(a), 0, -EARTH_R * Math.sin(a)));
  }
  earthGroup.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(eqPts),
    new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 })
  ));
  scene.add(earthGroup);

  // Fixed 70 km Atmospheric Shell (6448.137 km)
  const atmGeo = new THREE.SphereGeometry(ATM_R, 36, 24);
  atmGeo.scale(1, 1 - 1 / 298.257223563, 1);
  atmMesh = new THREE.Mesh(
    atmGeo,
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.14 })
  );
  scene.add(atmMesh);

  // Spacecraft trajectory arc across event
  orbitLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x94a3b8 })
  );
  scene.add(orbitLine);

  // Spacecraft marker (exact 1:1 km position r_s)
  scMesh = new THREE.Mesh(
    new THREE.SphereGeometry(180, 14, 14),
    new THREE.MeshBasicMaterial({ color: 0xfacc15 })
  );
  scene.add(scMesh);

  // Tangent point marker
  tpMesh = new THREE.Mesh(
    new THREE.SphereGeometry(110, 12, 12),
    new THREE.MeshBasicMaterial({ color: 0xf97316 })
  );
  scene.add(tpMesh);

  // Chief ray line (Spacecraft -> Tangent Point -> Sunward direction)
  rayLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0xfde047 })
  );
  scene.add(rayLine);

  window.addEventListener("resize", () => {
    const nw = container.clientWidth;
    const nh = container.clientHeight;
    if (nw > 0 && nh > 0) {
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    }
  });

  (function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  })();
}

function updateThreeOrbitTrack() {
  if (!currentEvent) return;
  const toThree = (v) => new THREE.Vector3(v[0], v[2], -v[1]);
  const pts = currentEvent.steps.map((s) => toThree(s.r_s));
  orbitLine.geometry.dispose();
  orbitLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
}

function updateThreeGeometry(step) {
  const theme = getThemeColors();
  earthMesh.material.color.setHex(theme.earthWire);
  atmMesh.material.color.setHex(theme.atmWire);

  // Earth stays fixed in ECI TOD; spacecraft and chief ray evolve around Earth
  const toThree = (v) => new THREE.Vector3(v[0], v[2], -v[1]);
  const rS = toThree(step.r_s);
  const rSun = toThree(step.r_sun);
  const uHat = rSun.clone().sub(rS).normalize();
  const sTp = -rS.dot(uHat);
  const rTp = rS.clone().addScaledVector(uHat, sTp);

  scMesh.position.copy(rS);
  tpMesh.position.copy(rTp);

  const farPt = rS.clone().addScaledVector(uHat, sTp + 9000);
  rayLine.geometry.dispose();
  rayLine.geometry = new THREE.BufferGeometry().setFromPoints([rS, farPt]);

  if (document.getElementById("toggle-follow-sc").checked) {
    controls.target.lerp(rTp, 0.3);
  }
}

function renderEventList() {
  const listEl = document.getElementById("event-list");
  const regimeVal = document.getElementById("regime-filter").value;
  const regionVal = document.getElementById("region-filter").value;
  const searchVal = document.getElementById("search-input").value.trim();

  const filtered = eventsIndex.filter((ev) => {
    if (regimeVal !== "ALL" && ev.regime !== regimeVal) return false;
    if (regionVal !== "ALL" && ev.region !== regionVal) return false;
    if (searchVal !== "" && String(ev.event_id) !== searchVal) return false;
    return true;
  });

  document.getElementById("kpi-events").textContent = `${filtered.length} /${eventsIndex.length}`;
  listEl.innerHTML = "";
  filtered.forEach((ev) => {
    const div = document.createElement("div");
    div.className = "event-item" + (currentEvent && currentEvent.event_id === ev.event_id ? " active" : "");
    div.innerHTML = `
      <div>
        <strong>#${String(ev.event_id).padStart(4, "0")}</strong>
        <span style="color:var(--muted);margin-left:5px;">${ev.duration_sec.toFixed(1)}s · ${ev.region}</span>
      </div>
      <span class="badge badge-${ev.regime}">${ev.regime}</span>
    `;
    div.onclick = () => loadEvent(ev.event_id);
    listEl.appendChild(div);
  });
}

function buildAllTracksTrace(theme) {
  const lats = [];
  const lons = [];
  eventsIndex.forEach((ev) => {
    ev.centroid_track.forEach((pt, idx) => {
      if (idx > 0 && Math.abs(pt[1] - ev.centroid_track[idx - 1][1]) > 180) {
        lats.push(null);
        lons.push(null);
      }
      lats.push(pt[0]);
      lons.push(pt[1]);
    });
    lats.push(null);
    lons.push(null);
  });
  return {
    type: "scattergeo",
    mode: "lines",
    lat: lats,
    lon: lons,
    line: { width: 0.7, color: theme.allTracks },
    hoverinfo: "skip",
    name: "All 660 Tracks"
  };
}

function renderStaticEventCharts() {
  const theme = getThemeColors();
  const steps = currentEvent.steps;
  const ts = steps.map((s) => s.t - currentEvent.t_start_sec);

  const traceUnatt = { x: ts, y: steps.map((s) => s.p_unatt), name: "Φ_unatt", stackgroup: "one", line: { width: 0.5, color: "#facc15" } };
  const traceAtm = { x: ts, y: steps.map((s) => s.p_atm), name: "Φ_atm", stackgroup: "one", line: { width: 0.5, color: "#38bdf8" } };
  const traceBlk = { x: ts, y: steps.map((s) => s.p_block), name: "Φ_blocked", stackgroup: "one", line: { width: 0.5, color: "#ef4444" } };
  const traceHtp = {
    x: ts,
    y: steps.map((s) => s.h_tp),
    name: "h_TP (km)",
    yaxis: "y2",
    type: "scatter",
    mode: "lines",
    line: { color: theme.cursor, width: 2, dash: "dot" }
  };

  Plotly.newPlot("partition-plot", [traceBlk, traceAtm, traceUnatt, traceHtp], {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { color: theme.font, size: 10.5 },
    margin: { l: 44, r: 46, t: 38, b: 42 },
    xaxis: {
      title: { text: "Elapsed Event Time (s)", standoff: 8 },
      gridcolor: theme.grid
    },
    yaxis: {
      title: { text: "Beam Fraction Φ", standoff: 6 },
      range: [0, 1.02],
      gridcolor: theme.grid
    },
    yaxis2: {
      title: { text: "h_TP (km)", standoff: 6 },
      overlaying: "y",
      side: "right",
      showgrid: false
    },
    legend: { orientation: "h", x: 0.5, xanchor: "center", y: 1.18 },
    shapes: [{
      type: "line",
      x0: ts[currentStepIdx],
      x1: ts[currentStepIdx],
      y0: 0,
      y1: 1,
      line: { color: theme.cursor, width: 1.6 }
    }]
  }, { responsive: true, displayModeBar: false });
}

function updateStepVisuals(idx) {
  if (!currentEvent) return;
  const theme = getThemeColors();
  currentStepIdx = Math.max(0, Math.min(idx, currentEvent.steps.length - 1));
  const step = currentEvent.steps[currentStepIdx];
  const liveRsKm = Math.hypot(step.r_s[0], step.r_s[1], step.r_s[2]);

  document.getElementById("time-slider").value = currentStepIdx;
  document.getElementById("step-counter").textContent = `${currentStepIdx + 1} / ${currentEvent.steps.length}`; document.getElementById("kpi-utc").textContent = formatUtc(step.t); document.getElementById("kpi-htp").textContent = `${step.h_tp.toFixed(2)} km`;
  document.getElementById("kpi-rs").textContent = `${liveRsKm.toFixed(1)} km`; document.getElementById("kpi-phi").textContent = `${(step.p_unatt * 100).toFixed(1)}% / ${(step.p_atm * 100).toFixed(1)}\% /${(step.p_block * 100).toFixed(1)}%`;
  document.getElementById("kpi-cent").textContent = `${step.c_lat.toFixed(2)}°,${step.c_lon.toFixed(2)}°`;

  const meta = eventsIndex.find((e) => e.event_id === currentEvent.event_id);
  document.getElementById("event-meta").innerHTML = `
    <span>Regime: <strong>${currentEvent.regime}</strong></span>
    <span>Region: <strong>${meta ? meta.region : "—"}</strong></span>
    <span>Live h<sub>TP</sub>: <strong>${step.h_tp.toFixed(2)} km</strong></span>
    <span>Live R<sub>s</sub>: <strong>${liveRsKm.toFixed(1)} km</strong></span>
  `;

  // 1. Ground Footprint Map
  const showAll = document.getElementById("toggle-all-tracks").checked;
  const traces = [];
  if (showAll) traces.push(buildAllTracksTrace(theme));

  traces.push({
    type: "scattergeo",
    mode: "lines",
    lat: currentEvent.steps.map((s) => s.c_lat),
    lon: currentEvent.steps.map((s) => s.c_lon),
    line: { width: 2.2, color: "#38bdf8" },
    name: "Centroid Track"
  });

  const ring = unwrapRing(step.poly);
  traces.push({
    type: "scattergeo",
    mode: "lines",
    lat: ring.lats,
    lon: ring.lons,
    fill: "toself",
    fillcolor: "rgba(249, 115, 22, 0.30)",
    line: { width: 2, color: "#f97316" },
    name: "Footprint ∂G(t)"
  });

  traces.push({
    type: "scattergeo",
    mode: "markers",
    lat: [step.c_lat],
    lon: [step.c_lon],
    marker: { size: 8, color: "#facc15", line: { color: "#0b0f17", width: 1.5 } },
    name: "Centroid P_geom(t)"
  });

  const geoLayout = {
    projection: { type: "equirectangular", scale: mapView.scale },
    showland: true,
    landcolor: theme.land,
    showocean: true,
    oceancolor: theme.ocean,
    showcountries: true,
    countrycolor: theme.country,
    coastlinecolor: theme.coast,
    bgcolor: "transparent"
  };

  if (mapView.centered) {
    geoLayout.center = { lat: mapView.lat, lon: mapView.lon };
  }

  Plotly.react("map-plot", traces, {
    paper_bgcolor: "transparent",
    uirevision: mapRevision,
    geo: geoLayout,
    font: { color: theme.font, size: 10 },
    margin: { l: 2, r: 2, t: 2, b: 2 },
    legend: { orientation: "h", y: 0.02, bgcolor: theme.legendBg }
  }, {
    responsive: true,
    scrollZoom: true,
    displayModeBar: false
  });

  // 3. Partition Time Cursor
  const relT = step.t - currentEvent.t_start_sec;
  Plotly.relayout("partition-plot", {
    "shapes[0].x0": relT,
    "shapes[0].x1": relT
  });

  // 4. 70-Shell Slant Path & Cumulative Shell Fraction (clean non-overlapping labels)
  const alts = Array.from({ length: 70 }, (_, m) => m + 1);
  Plotly.react("shell-plot", [
    {
      x: step.s_ds,
      y: alts,
      name: "Slant Path ⟨Δs_m(t)⟩ (km)",
      type: "scatter",
      mode: "lines",
      line: { color: "#38bdf8", width: 2.3 }
    },
    {
      x: step.s_phi,
      y: alts,
      name: "Cumulative Fraction Φ_m(t)",
      xaxis: "x2",
      type: "scatter",
      mode: "lines",
      line: { color: "#10b981", width: 2.2, dash: "dash" }
    }
  ], {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { color: theme.font, size: 10.5 },
    margin: { l: 52, r: 16, t: 68, b: 48 },
    xaxis: {
      title: { text: "Disk-Averaged Slant Path ⟨Δs_m(t)⟩ (km)", standoff: 10 },
      gridcolor: theme.grid
    },
    xaxis2: {
      title: { text: "Cumulative Shell Fraction Φ_m(t)", standoff: 6 },
      overlaying: "x",
      side: "top",
      range: [0, 1.05],
      showgrid: false
    },
    yaxis: {
      title: { text: "Shell Top Altitude h_m (km)", standoff: 6 },
      range: [0, 71],
      gridcolor: theme.grid
    },
    legend: { orientation: "h", x: 0.5, xanchor: "center", y: 1.34 }
  }, { responsive: true, displayModeBar: false });

  // 5. Cumulative Shell Fraction Φ_m (%) & Instantaneous Beam Budget Breakdown
  const shellPhiPct = step.s_phi.map((val) => val * 100.0);
  const terrainBlocked = (step.h_tp > 0 && step.h_tp <= 8.85) ? step.p_block : 0.0;
  const earthBlocked = Math.max(0, step.p_block - terrainBlocked);

  Plotly.react("breakdown-plot", [
    {
      x: shellPhiPct,
      y: alts,
      name: "Φ_m(t) (%)",
      type: "bar",
      orientation: "h",
      marker: { color: "#38bdf8" }
    },
    {
      x: ["Unattenuated", "Atmosphere", "Earth Blk", "Terrain Blk"],
      y: [
        step.p_unatt * 100,
        step.p_atm * 100,
        earthBlocked * 100,
        terrainBlocked * 100
      ],
      xaxis: "x2",
      yaxis: "y2",
      type: "bar",
      showlegend: false,
      marker: { color: ["#facc15", "#38bdf8", "#ef4444", "#f97316"] }
    }
  ], {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { color: theme.font, size: 10.5 },
    margin: { l: 48, r: 14, t: 24, b: 44 },
    grid: { rows: 1, columns: 2, pattern: "independent" },
    xaxis: { domain: [0, 0.52], title: { text: "Shell Fraction Φ_m(t) (%)", standoff: 10 }, range: [0, 105], gridcolor: theme.grid },
    yaxis: { domain: [0, 1], title: { text: "Shell h_m (km)", standoff: 6 }, range: [0, 71], gridcolor: theme.grid },
    xaxis2: { domain: [0.62, 1.0], tickangle: -20 },
    yaxis2: { domain: [0, 1], title: { text: "Beam (%)", standoff: 4 }, range: [0, 105], gridcolor: theme.grid },
    showlegend: false
  }, { responsive: true, displayModeBar: false });

  updateThreeGeometry(step);
}

function stopPlayback() {
  isPlaying = false;
  if (animFrameId !== null) {
    cancelAnimationFrame(animFrameId);
    animFrameId = null;
  }
  document.getElementById("btn-play").textContent = "▶ Play";
}

function startRealTimePlayback() {
  if (!currentEvent || currentEvent.steps.length < 2) return;
  if (currentStepIdx >= currentEvent.steps.length - 1) {
    currentStepIdx = 0;
  }
  isPlaying = true;
  document.getElementById("btn-play").textContent = "⏸ Pause";
  playAnchorWallMs = performance.now();
  playAnchorSimSec = currentEvent.steps[currentStepIdx].t;

  const tick = (nowMs) => {
    if (!isPlaying || !currentEvent) return;
    const elapsedSec = (nowMs - playAnchorWallMs) / 1000.0;
    const targetSimSec = playAnchorSimSec + elapsedSec;
    const lastSimSec = currentEvent.steps[currentEvent.steps.length - 1].t;

    if (targetSimSec >= lastSimSec) {
      updateStepVisuals(currentEvent.steps.length - 1);
      stopPlayback();
      return;
    }

    let nextIdx = currentStepIdx;
    while (
      nextIdx + 1 < currentEvent.steps.length &&
      currentEvent.steps[nextIdx + 1].t <= targetSimSec
    ) {
      nextIdx++;
    }
    if (nextIdx !== currentStepIdx) {
      updateStepVisuals(nextIdx);
    }
    animFrameId = requestAnimationFrame(tick);
  };

  animFrameId = requestAnimationFrame(tick);
}

async function loadEvent(eventId) {
  stopPlayback();
  const padded = String(eventId).padStart(4, "0");
  const res = await fetch(`web_data/events/occ_${padded}.json`);
  currentEvent = await res.json();

  const slider = document.getElementById("time-slider");
  slider.max = currentEvent.steps.length - 1;
  currentStepIdx = Math.floor(currentEvent.steps.length / 2);

  const midStep = currentEvent.steps[currentStepIdx];
  mapView = { lat: midStep.c_lat, lon: midStep.c_lon, scale: 3.0, centered: true };
  mapRevision++;

  renderEventList();
  updateThreeOrbitTrack();
  renderStaticEventCharts();
  updateStepVisuals(currentStepIdx);
}

async function init() {
  document.documentElement.setAttribute("data-theme", "light");
  document.getElementById("btn-theme").textContent = "🌙 Dark";
  initThreeScene();
  const res = await fetch("web_data/events_index.json");
  eventsIndex = await res.json();
  eventsIndex.forEach((ev) => {
    ev.region = classifyEventRegion(ev);
  });

  document.getElementById("regime-filter").onchange = renderEventList;
  document.getElementById("region-filter").onchange = renderEventList;
  document.getElementById("search-input").oninput = renderEventList;
  document.getElementById("toggle-all-tracks").onchange = () => updateStepVisuals(currentStepIdx);

  document.getElementById("btn-zoom-in").onclick = () => {
    if (!currentEvent) return;
    const st = currentEvent.steps[currentStepIdx];
    if (!mapView.centered) {
      mapView.lat = st.c_lat;
      mapView.lon = st.c_lon;
      mapView.centered = true;
    }
    mapView.scale = Math.min(20.0, mapView.scale * 1.6);
    mapRevision++;
    updateStepVisuals(currentStepIdx);
  };

  document.getElementById("btn-zoom-out").onclick = () => {
    mapView.scale = Math.max(1.0, mapView.scale / 1.6);
    if (mapView.scale <= 1.05) mapView.centered = false;
    mapRevision++;
    updateStepVisuals(currentStepIdx);
  };

  document.getElementById("btn-focus-map").onclick = () => {
    if (!currentEvent) return;
    const st = currentEvent.steps[currentStepIdx];
    mapView = { lat: st.c_lat, lon: st.c_lon, scale: 4.5, centered: true };
    mapRevision++;
    updateStepVisuals(currentStepIdx);
  };

  document.getElementById("btn-reset-map").onclick = () => {
    mapView = { lat: 0, lon: 0, scale: 1.0, centered: false };
    mapRevision++;
    updateStepVisuals(currentStepIdx);
  };

  document.getElementById("btn-reset-3d").onclick = () => {
    camera.position.set(22000, 14000, 26000);
    controls.target.set(0, 0, 0);
  };

  document.getElementById("btn-theme").onclick = () => {
    const html = document.documentElement;
    const nextTheme = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", nextTheme);
    document.getElementById("btn-theme").textContent = nextTheme === "dark" ? "☀ Light" : "🌙 Dark";
    if (currentEvent) {
      renderStaticEventCharts();
      updateStepVisuals(currentStepIdx);
    }
  };

  document.getElementById("time-slider").oninput = (e) => {
    stopPlayback();
    updateStepVisuals(Number(e.target.value));
  };
  document.getElementById("btn-prev").onclick = () => {
    stopPlayback();
    updateStepVisuals(currentStepIdx - 1);
  };
  document.getElementById("btn-next").onclick = () => {
    stopPlayback();
    updateStepVisuals(currentStepIdx + 1);
  };
  document.getElementById("btn-play").onclick = () => {
    if (isPlaying) stopPlayback();
    else startRealTimePlayback();
  };

  renderEventList();
  await loadEvent(330);
}

init();
