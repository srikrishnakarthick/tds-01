const EPOCH_MS = Date.parse("2027-01-15T10:31:00.000Z");
const EPOCH_JD = 2461420.9381944445;
const MU_SUN = 1.32712440018e11; // km^3 / s^2
const EARTH_R = 6378.137;
const FLATTENING = 1 / 298.257223563;
const SUN_R = 695700.0;

let currentEvent = null;
let simTimeSec = 0;
let baseStartSec = 0;
let baseEndSec = 75;
let isPlaying = false;
let speedMult = 1;
let lastWallMs = 0;
let trackEarth = true;
let activeView = "earth"; // "system" | "earth" | "occ"

let scene, camera, renderer, controls;
let earthTiltGroup, earthSpinGroup, sunMesh, sunLight, satGroup;
let earthOrbitLine, localOrbitLine, coneMesh, rayLine;

const camVel = { zoom: 0, yaw: 0, pitch: 0, roll: 0, panX: 0, panY: 0 };

function toThree(v) {
  return new THREE.Vector3(v[0], v[2], -v[1]);
}

function lerp(a, b, f) {
  return a + (b - a) * f;
}

function lerpVec3(a, b, f) {
  return [lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)];
}

function formatUtc(tSec) {
  return new Date(EPOCH_MS + tSec * 1000).toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

function computeGmstRad(tSec) {
  const jd = EPOCH_JD + tSec / 86400.0;
  const gmstDeg = ((280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360.0 + 360.0) % 360.0;
  return (gmstDeg * Math.PI) / 180.0;
}

function sampleEventAt(tSec) {
  if (!currentEvent || !currentEvent.steps || currentEvent.steps.length === 0) return null;
  const steps = currentEvent.steps;
  if (tSec <= steps[0].t) return steps[0];
  const last = steps[steps.length - 1];
  if (tSec >= last.t) return last;

  let lo = 0;
  let hi = steps.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (steps[mid].t <= tSec) lo = mid;
    else hi = mid;
  }
  const s0 = steps[lo];
  const s1 = steps[hi];
  const f = (tSec - s0.t) / Math.max(1e-9, s1.t - s0.t);
  const s_phi = (Array.isArray(s0.s_phi) && Array.isArray(s1.s_phi))
    ? s0.s_phi.map((v, i) => lerp(v, s1.s_phi[i] ?? v, f))
    : undefined;

  return {
    t: tSec,
    r_s: lerpVec3(s0.r_s, s1.r_s, f),
    r_sun: lerpVec3(s0.r_sun, s1.r_sun, f),
    h_tp: lerp(s0.h_tp, s1.h_tp, f),
    p_unatt: typeof s0.p_unatt === "number" ? lerp(s0.p_unatt, s1.p_unatt ?? s0.p_unatt, f) : undefined,
    p_atm: typeof s0.p_atm === "number" ? lerp(s0.p_atm, s1.p_atm ?? s0.p_atm, f) : undefined,
    p_block: typeof s0.p_block === "number" ? lerp(s0.p_block, s1.p_block ?? s0.p_block, f) : undefined,
    phi_terrain: typeof s0.phi_terrain === "number" ? lerp(s0.phi_terrain, s1.phi_terrain ?? s0.phi_terrain, f) : undefined,
    s_phi,
    poly: Array.isArray(s0.poly) ? s0.poly : undefined
  };
}

function getHeliocentric(sample) {
  const rEarth = toThree(sample.r_sun).multiplyScalar(-1);
  const rScGeo = toThree(sample.r_s);
  const rSc = rEarth.clone().add(rScGeo);
  return { rEarth, rSc, rScGeo };
}

function buildSatelliteMesh() {
  const group = new THREE.Group();
  const bus = new THREE.Mesh(
    new THREE.BoxGeometry(260, 260, 260),
    new THREE.MeshBasicMaterial({ color: 0xfacc15 })
  );
  const panelGeo = new THREE.BoxGeometry(520, 200, 20);
  const panelMat = new THREE.MeshBasicMaterial({ color: 0x0284c7 });
  const leftWing = new THREE.Mesh(panelGeo, panelMat);
  leftWing.position.set(-410, 0, 0);
  const rightWing = new THREE.Mesh(panelGeo, panelMat);
  rightWing.position.set(410, 0, 0);
  group.add(bus, leftWing, rightWing);
  return group;
}

function resizeRenderer() {
  const container = document.getElementById("three-container");
  if (!container || !renderer || !camera) return;
  const nw = container.clientWidth;
  const nh = container.clientHeight;
  if (nw > 0 && nh > 0) {
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
  }
}

function initThreeScene() {
  const container = document.getElementById("three-container");
  const w = container.clientWidth || 1000;
  const h = container.clientHeight || 620;

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(42, w / h, 200, 8e8);

  renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(window.devicePixelRatio);
  container.appendChild(renderer.domElement);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.rotateSpeed = 0.55;
  controls.zoomSpeed = 0.85;
  controls.panSpeed = 0.7;
  controls.autoRotate = false;
  controls.maxDistance = 6e8;
  controls.minDistance = 200;

  sunLight = new THREE.DirectionalLight(0xffffff, 2.7);
  scene.add(sunLight);
  scene.add(sunLight.target);
  scene.add(new THREE.AmbientLight(0x1e293b, 0.35));

  sunMesh = new THREE.Mesh(
    new THREE.SphereGeometry(SUN_R, 40, 28),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b })
  );
  scene.add(sunMesh);

  earthOrbitLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x475569 })
  );
  scene.add(earthOrbitLine);

  localOrbitLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x64748b })
  );
  scene.add(localOrbitLine);

  earthTiltGroup = new THREE.Group();
  // Axial obliquity (~23.44 deg) relative to the ecliptic pole (+Y in Three.js)
  earthTiltGroup.rotation.z = -(23.4393 * Math.PI) / 180.0;
  scene.add(earthTiltGroup);

  earthTiltGroup.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -EARTH_R * 1.45, 0),
      new THREE.Vector3(0, EARTH_R * 1.45, 0)
    ]),
    new THREE.LineBasicMaterial({ color: 0xef4444 })
  ));

  earthSpinGroup = new THREE.Group();
  const earthGeo = new THREE.SphereGeometry(EARTH_R, 64, 48);
  earthGeo.scale(1, 1 - FLATTENING, 1);
  earthSpinGroup.add(new THREE.Mesh(
    earthGeo,
    new THREE.MeshLambertMaterial({ color: 0x1d4ed8 })
  ));

  const wireGeo = new THREE.SphereGeometry(EARTH_R + 8, 24, 18);
  wireGeo.scale(1, 1 - FLATTENING, 1);
  earthSpinGroup.add(new THREE.Mesh(
    wireGeo,
    new THREE.MeshBasicMaterial({ color: 0x93c5fd, wireframe: true, transparent: true, opacity: 0.22 })
  ));

  const merPts = [];
  for (let i = 0; i <= 64; i++) {
    const lat = -Math.PI / 2 + (i / 64) * Math.PI;
    merPts.push(new THREE.Vector3(
      (EARTH_R + 18) * Math.cos(lat),
      (EARTH_R + 18) * (1 - FLATTENING) * Math.sin(lat),
      0
    ));
  }
  earthSpinGroup.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(merPts),
    new THREE.LineBasicMaterial({ color: 0xfef08a })
  ));
  earthTiltGroup.add(earthSpinGroup);

  satGroup = buildSatelliteMesh();
  scene.add(satGroup);

  // Single clean unshaded translucent viewing cone (Sun photosphere -> satellite)
  const coneGeo = new THREE.ConeGeometry(1, 1, 48, 1, true);
  coneGeo.translate(0, -0.5, 0);
  coneMesh = new THREE.Mesh(
    coneGeo,
    new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
      depthWrite: false
    })
  );
  scene.add(coneMesh);

  rayLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0xfde047, transparent: true, opacity: 0.7 })
  );
  scene.add(rayLine);


  window.addEventListener("resize", resizeRenderer);
  document.addEventListener("fullscreenchange", () => {
    const btn = document.getElementById("btn-fullscreen");
    if (btn) btn.textContent = document.fullscreenElement ? "✕ Exit Fullscreen" : "⛶ Fullscreen";
    resizeRenderer();
  });
}

function buildOrbitLines() {
  if (!currentEvent || currentEvent.steps.length < 2) return;
  const s0 = currentEvent.steps[0];
  const s1 = currentEvent.steps[currentEvent.steps.length - 1];
  const r0 = getHeliocentric(s0).rEarth;
  const r1 = getHeliocentric(s1).rEarth;
  const vel = r1.clone().sub(r0).divideScalar(Math.max(1e-6, s1.t - s0.t));

  const localPts = [];
  for (let dt = -21600; dt <= 21600; dt += 180) {
    localPts.push(r0.clone().addScaledVector(vel, dt));
  }
  localOrbitLine.geometry.dispose();
  localOrbitLine.geometry = new THREE.BufferGeometry().setFromPoints(localPts);

  const hVec = r0.clone().cross(vel);
  const eVec = vel.clone().cross(hVec).divideScalar(MU_SUN).sub(r0.clone().normalize());
  const e = Math.min(0.95, eVec.length());
  const p = hVec.lengthSq() / MU_SUN;

  const pDir = e > 1e-6 ? eVec.clone().normalize() : r0.clone().normalize();
  const nDir = hVec.clone().normalize();
  const qDir = nDir.clone().cross(pDir).normalize();

  const orbPts = [];
  for (let i = 0; i <= 720; i++) {
    const nu = (i / 720) * Math.PI * 2;
    const rad = p / (1 + e * Math.cos(nu));
    orbPts.push(
      pDir.clone().multiplyScalar(rad * Math.cos(nu))
        .add(qDir.clone().multiplyScalar(rad * Math.sin(nu)))
    );
  }
  earthOrbitLine.geometry.dispose();
  earthOrbitLine.geometry = new THREE.BufferGeometry().setFromPoints(orbPts);
}

function applyCameraVelocity(dt) {
  const offset = camera.position.clone().sub(controls.target);
  const dist = offset.length();

  if (camVel.zoom !== 0) {
    const factor = Math.exp(camVel.zoom * dt * 1.4);
    offset.setLength(Math.max(controls.minDistance, Math.min(controls.maxDistance, dist * factor)));
    camera.position.copy(controls.target).add(offset);
  }
  if (camVel.yaw !== 0) {
    const qYaw = new THREE.Quaternion().setFromAxisAngle(camera.up.clone().normalize(), camVel.yaw * dt * 1.2);
    offset.applyQuaternion(qYaw);
    camera.position.copy(controls.target).add(offset);
  }
  if (camVel.pitch !== 0) {
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0).normalize();
    const qPitch = new THREE.Quaternion().setFromAxisAngle(right, camVel.pitch * dt * 1.2);
    offset.applyQuaternion(qPitch);
    camera.up.applyQuaternion(qPitch).normalize();
    camera.position.copy(controls.target).add(offset);
  }
  if (camVel.roll !== 0) {
    const fwd = offset.clone().negate().normalize();
    const qRoll = new THREE.Quaternion().setFromAxisAngle(fwd, camVel.roll * dt * 1.2);
    camera.up.applyQuaternion(qRoll).normalize();
  }
  if (camVel.panX !== 0 || camVel.panY !== 0) {
    const panScale = dist * 0.65 * dt;
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0).multiplyScalar(camVel.panX * panScale);
    const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1).multiplyScalar(camVel.panY * panScale);
    const shift = right.add(up);
    camera.position.add(shift);
    controls.target.add(shift);
  }
}

function bindHoldButton(id, key, val) {
  const el = document.getElementById(id);
  if (!el) return;
  const start = () => { camVel[key] = val; };
  const stop = () => { if (camVel[key] === val) camVel[key] = 0; };
  el.addEventListener("mousedown", start);
  el.addEventListener("touchstart", (e) => { e.preventDefault(); start(); });
  window.addEventListener("mouseup", stop);
  el.addEventListener("mouseleave", stop);
  el.addEventListener("touchend", stop);
}

function updateScene(tSec) {
  const s = sampleEventAt(tSec);
  if (!s) return;
  const { rEarth, rSc, rScGeo } = getHeliocentric(s);

  const prevPos = earthTiltGroup.position.clone();
  earthTiltGroup.position.copy(rEarth);
  earthSpinGroup.rotation.y = computeGmstRad(tSec);

  const sunDir = rEarth.clone().normalize();
  sunLight.position.copy(rEarth.clone().addScaledVector(sunDir, -50000));
  sunLight.target.position.copy(rEarth);
  sunLight.target.updateMatrixWorld();

  if (trackEarth && prevPos.lengthSq() > 0) {
    const delta = rEarth.clone().sub(prevPos);
    controls.target.add(delta);
    camera.position.add(delta);
  }

  satGroup.position.copy(rSc);
  satGroup.lookAt(0, 0, 0);

  const toSun = rSc.clone().negate();
  const distSun = toSun.length();
  const uHat = toSun.clone().normalize();

  coneMesh.position.copy(rSc);
  coneMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), uHat);
  coneMesh.scale.set(SUN_R, distSun, SUN_R);
  rayLine.geometry.dispose();
  rayLine.geometry = new THREE.BufferGeometry().setFromPoints([rSc, new THREE.Vector3(0, 0, 0)]);

  const utcEl = document.getElementById("kpi-utc");
  if (utcEl) utcEl.textContent = formatUtc(tSec);
  const rsEl = document.getElementById("kpi-rs");
  if (rsEl) rsEl.textContent = `${rScGeo.length().toFixed(1)} km`;
  const htpEl = document.getElementById("kpi-htp");
  if (htpEl) htpEl.textContent = `${s.h_tp.toFixed(2)} km`;
  updateGeoScene(s);
  updateMapCanvas(s);
  updateCharts(s);
}

function setSunEarthSatelliteView() {
  activeView = "system";
  trackEarth = false;
  earthOrbitLine.visible = true;
  localOrbitLine.visible = false;
  camera.up.set(0, 1, 0);
  camera.near = 500000;
  camera.updateProjectionMatrix();
  controls.target.set(0, 0, 0);
  camera.position.set(0, 2.2e8, 3.3e8);
  updateScene(simTimeSec);
}

function setEarthSatelliteView() {
  activeView = "earth";
  trackEarth = true;
  earthOrbitLine.visible = false;
  localOrbitLine.visible = true;
  camera.up.set(0, 1, 0);
  camera.near = 200;
  camera.updateProjectionMatrix();
  const s = sampleEventAt(simTimeSec);
  const pos = s ? getHeliocentric(s).rEarth : new THREE.Vector3();
  const sunward = pos.clone().negate().normalize();
  const side = new THREE.Vector3(-sunward.z, 0, sunward.x).normalize();
  const camOffset = side.multiplyScalar(26000).addScaledVector(sunward, 4000).add(new THREE.Vector3(0, 9000, 0));
  controls.target.copy(pos);
  camera.position.copy(pos.clone().add(camOffset));
  updateScene(simTimeSec);
}

function applyOccultationCamera(s) {
  if (!s) return;
  const steps = currentEvent && currentEvent.steps ? currentEvent.steps : [s];
  const sMid = steps[Math.floor(steps.length / 2)] || s;
  const { rEarth, rSc, rScGeo } = getHeliocentric(sMid);
  const uHat = rSc.clone().negate().normalize(); // S/C -> Sun direction
  const rTp = rEarth.clone().add(rScGeo).addScaledVector(uHat, -rScGeo.dot(uHat));

  const side = new THREE.Vector3(0, 1, 0).cross(uHat);
  if (side.lengthSq() < 1e-4) side.set(1, 0, 0);
  side.normalize();

  // Slightly wider fixed heliocentric frame centered near the occultation region (rTp)
  // so Earth moves past the tangent point while the Sun stays anchored in place
  const camPos = rSc.clone()
    .addScaledVector(uHat, -21000)
    .addScaledVector(side, -14000)
    .add(new THREE.Vector3(0, 3500, 0));
  const target = rTp.clone()
    .addScaledVector(uHat, 4500)
    .addScaledVector(side, -1500);

  camera.position.copy(camPos);
  controls.target.copy(target);
}

function setOccultationView() {
  activeView = "occ";
  trackEarth = false;
  earthOrbitLine.visible = false;
  localOrbitLine.visible = true;
  camera.up.set(0, 1, 0);
  camera.near = 200;
  camera.updateProjectionMatrix();
  applyOccultationCamera(sampleEventAt(simTimeSec));
  updateScene(simTimeSec);
}

function animate(nowMs) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.1, (nowMs - lastWallMs) / 1000.0);
  lastWallMs = nowMs;

  if (isPlaying) {
    simTimeSec += dt * speedMult;
    const span = Math.max(1e-6, baseEndSec - baseStartSec);
    if (simTimeSec > baseEndSec) {
      simTimeSec = baseStartSec + ((simTimeSec - baseStartSec) % span);
    }
    updateScene(simTimeSec);
  }

  applyCameraVelocity(dt);
  controls.update();
  renderer.render(scene, camera);
  if (geoRenderer && geoScene && geoCamera) {
    geoControls.update();
    geoRenderer.render(geoScene, geoCamera);
  }
}

async function init() {
  const params = new URLSearchParams(window.location.search);
  const eventId = Number(params.get("id") ?? 0);
  const padded = String(eventId).padStart(4, "0");

  try {
    const res = await fetch(`../web_data/events/occ_${padded}.json`);
    currentEvent = await res.json();
    baseStartSec = currentEvent.t_start_sec;
    baseEndSec = currentEvent.t_end_sec;
    const titleEl = document.getElementById("event-title");
    if (titleEl) titleEl.textContent = `Event #${padded}`;
  } catch {
    baseStartSec = 0;
    baseEndSec = 75;
  }

  simTimeSec = baseStartSec;
  initThreeScene();
  initGeoScene();
  initMapCanvas();
  initCharts();
  syncBoxControlsAndTitle();
  buildOrbitLines();
  setOccultationView();

  const on = (id, ev, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener(ev, fn);
  };

  on("btn-play", "click", () => {
    isPlaying = !isPlaying;
    const btn = document.getElementById("btn-play");
    if (btn) btn.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
  });
  on("speed-select", "change", (e) => { speedMult = Number(e.target.value); });
  on("btn-reset-time", "click", () => { simTimeSec = baseStartSec; updateScene(simTimeSec); });

  on("btn-map-fullscreen", "click", () => {
    const box = document.getElementById("map-box");
    if (!document.fullscreenElement) box.requestFullscreen?.();
    else document.exitFullscreen?.();
  });
  on("btn-geo-reset", "click", resetGeoView);
  on("btn-geo-fullscreen", "click", () => {
    const box = document.getElementById("geo-box");
    if (!document.fullscreenElement) box.requestFullscreen?.();
    else document.exitFullscreen?.();
  });
  on("btn-fullscreen", "click", () => {
    const box = document.getElementById("viewer-box");
    if (!document.fullscreenElement) {
      box.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  });
  on("btn-cam-reset", "click", () => {
    if (activeView === "system") setSunEarthSatelliteView();
    else if (activeView === "occ") setOccultationView();
    else setEarthSatelliteView();
  });

  bindHoldButton("btn-zoom-in", "zoom", -1);
  bindHoldButton("btn-zoom-out", "zoom", 1);
  bindHoldButton("btn-pan-left", "panX", -1);
  bindHoldButton("btn-pan-right", "panX", 1);
  bindHoldButton("btn-pan-up", "panY", 1);
  bindHoldButton("btn-pan-down", "panY", -1);
  bindHoldButton("btn-yaw-left", "yaw", 1);
  bindHoldButton("btn-yaw-right", "yaw", -1);
  bindHoldButton("btn-pitch-up", "pitch", 1);
  bindHoldButton("btn-pitch-down", "pitch", -1);
  bindHoldButton("btn-roll-left", "roll", -1);
  bindHoldButton("btn-roll-right", "roll", 1);

  lastWallMs = performance.now();
  animate(lastWallMs);
}

init();


// --- Secondary Box: Zoomed Geodesic Limb & 3D Atmospheric Attenuation Volume ---
let geoScene, geoCamera, geoRenderer, geoControls;
let geoEarth, geoAtm, geoSat, geoCone, geoRay, geoVolMesh, geoBlockMesh;

const GEO_ATM_H = 70.0;
const GEO_ATM_R = EARTH_R + GEO_ATM_H;

function initGeoScene() {
  const container = document.getElementById("geo-container");
  if (!container) return;
  const w = container.clientWidth || 1000;
  const h = container.clientHeight || 410;

  geoScene = new THREE.Scene();
  geoScene.background = new THREE.Color(0x04060b);

  geoCamera = new THREE.PerspectiveCamera(35, w / h, 10, 1e6);
  geoRenderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  geoRenderer.setSize(w, h);
  geoRenderer.setPixelRatio(window.devicePixelRatio);
  container.appendChild(geoRenderer.domElement);

  geoControls = new THREE.OrbitControls(geoCamera, geoRenderer.domElement);
  geoControls.enableDamping = true;
  geoControls.dampingFactor = 0.06;
  geoControls.minDistance = 400;
  geoControls.maxDistance = 45000;

  const dLight = new THREE.DirectionalLight(0xffffff, 2.2);
  dLight.position.set(20000, 8000, 10000);
  geoScene.add(dLight);
  geoScene.add(new THREE.AmbientLight(0x334155, 0.7));

  // Earth limb centered below the tangent point (tangent point sits near y = 0, x = 0)
  const earthGeo = new THREE.SphereGeometry(EARTH_R, 72, 48);
  geoEarth = new THREE.Mesh(
    earthGeo,
    new THREE.MeshLambertMaterial({ color: 0x1d4ed8 })
  );
  geoScene.add(geoEarth);

  const wireGeo = new THREE.SphereGeometry(EARTH_R + 4, 36, 24);
  geoEarth.add(new THREE.Mesh(
    wireGeo,
    new THREE.MeshBasicMaterial({ color: 0x93c5fd, wireframe: true, transparent: true, opacity: 0.16 })
  ));

  // 70 km atmospheric shell
  geoAtm = new THREE.Mesh(
    new THREE.SphereGeometry(GEO_ATM_R, 72, 48),
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.15,
      side: THREE.DoubleSide,
      depthWrite: false
    })
  );
  geoScene.add(geoAtm);

  // Satellite positioned on the LEFT looking right (+X)
  geoSat = new THREE.Group();
  const bus = new THREE.Mesh(
    new THREE.BoxGeometry(160, 160, 160),
    new THREE.MeshBasicMaterial({ color: 0xfacc15 })
  );
  const wingGeo = new THREE.BoxGeometry(60, 320, 18);
  const wingMat = new THREE.MeshBasicMaterial({ color: 0x0284c7 });
  const topW = new THREE.Mesh(wingGeo, wingMat); topW.position.set(0, 240, 0);
  const botW = new THREE.Mesh(wingGeo, wingMat); botW.position.set(0, -240, 0);
  geoSat.add(bus, topW, botW);
  geoScene.add(geoSat);

  // Viewing cone expanding from S/C (left) to Sun direction (right, +X)
  const cGeo = new THREE.ConeGeometry(1, 1, 48, 1, true);
  cGeo.translate(0, -0.5, 0);
  geoCone = new THREE.Mesh(
    cGeo,
    new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      transparent: true,
      opacity: 0.18,
      side: THREE.DoubleSide,
      depthWrite: false
    })
  );
  geoScene.add(geoCone);

  geoRay = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0xfde047, transparent: true, opacity: 0.65 })
  );
  geoScene.add(geoRay);

  // 3D shaded volume where sunlight cone passes through the 70 km atmosphere
  geoVolMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(1, 1, 1, 48, 1, false),
    new THREE.MeshBasicMaterial({
      color: 0xf97316,
      transparent: true,
      opacity: 0.62,
      side: THREE.DoubleSide,
      depthWrite: false
    })
  );
  geoVolMesh.visible = false;
  geoScene.add(geoVolMesh);

  // Darkened chord inside solid Earth (if tangent point < 0)
  geoBlockMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(1, 1, 1, 48, 1, false),
    new THREE.MeshBasicMaterial({
      color: 0xef4444,
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
      depthWrite: false
    })
  );
  geoBlockMesh.visible = false;
  geoScene.add(geoBlockMesh);

  resetGeoView();

  window.addEventListener("resize", resizeGeoRenderer);
  document.addEventListener("fullscreenchange", () => {
    const btn = document.getElementById("btn-geo-fullscreen");
    if (btn) btn.textContent = document.fullscreenElement === document.getElementById("geo-box") ? "✕ Exit Fullscreen" : "⛶ Fullscreen";
    resizeGeoRenderer();
  });
}

function resizeGeoRenderer() {
  const container = document.getElementById("geo-container");
  if (!container || !geoRenderer || !geoCamera) return;
  const nw = container.clientWidth;
  const nh = container.clientHeight;
  if (nw > 0 && nh > 0) {
    geoCamera.aspect = nw / nh;
    geoCamera.updateProjectionMatrix();
    geoRenderer.setSize(nw, nh);
  }
}

function resetGeoView() {
  if (!geoCamera || !geoControls) return;
  geoControls.target.set(-200, 120, 0);
  geoCamera.position.set(-400, 650, 5600);
  geoControls.update();
}

function setGeoFrustum(mesh, xApex, sStart, sEnd, tanHalfAng) {
  const len = sEnd - sStart;
  if (len <= 1.0) {
    mesh.visible = false;
    return;
  }
  const rStart = Math.max(2, sStart * tanHalfAng);
  const rEnd = Math.max(2, sEnd * tanHalfAng);
  const midX = xApex + 0.5 * (sStart + sEnd);
  mesh.geometry.dispose();
  mesh.geometry = new THREE.CylinderGeometry(rEnd, rStart, len, 48, 1, false);
  mesh.position.set(midX, 0, 0);
  mesh.rotation.set(0, 0, -Math.PI / 2); // align cylinder Y axis along +X
  mesh.visible = true;
}

function updateGeoScene(s) {
  if (!s || !geoScene) return;
  const distSun = Math.hypot(s.r_sun[0], s.r_sun[1], s.r_sun[2]);
  const hTp = s.h_tp; // km relative to WGS-84 surface
  const rScLen = Math.hypot(s.r_s[0], s.r_s[1], s.r_s[2]);
  const rRay = EARTH_R + hTp;
  // Horizontal distance from satellite (left) to tangent point (x = 0)
  const dSat = Math.sqrt(Math.max(1000, rScLen * rScLen - rRay * rRay));
  // Use a visually readable satellite distance clamped for limb framing while keeping true cone angle
  const xSat = -Math.min(4800, Math.max(2200, dSat * 0.45));
  const tanHalfAng = SUN_R / Math.max(1e6, distSun);
  const visualConeLen = 14000;

  // Position Earth & 70 km shell so tangent point is at y = 0 directly along the horizontal ray
  const earthCenterY = -(EARTH_R + hTp);
  geoEarth.position.set(0, earthCenterY, 0);
  geoAtm.position.set(0, earthCenterY, 0);

  // Satellite sits on the left
  geoSat.position.set(xSat, 0, 0);

  // Viewing cone from satellite (xSat) pointing right (+X)
  const uRight = new THREE.Vector3(1, 0, 0);
  geoCone.position.set(xSat, 0, 0);
  geoCone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), uRight);
  geoCone.scale.set(visualConeLen * tanHalfAng, visualConeLen, visualConeLen * tanHalfAng);

  geoRay.geometry.dispose();
  geoRay.geometry = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(xSat, 0, 0),
    new THREE.Vector3(xSat + visualConeLen, 0, 0)
  ]);

  // Compute exact 3D chord intersection of ray (y = 0) with 70 km atmosphere shell & solid Earth
  const yCenter = earthCenterY;
  const discAtm = GEO_ATM_R * GEO_ATM_R - yCenter * yCenter;
  if (discAtm > 0) {
    const halfChordAtm = Math.sqrt(discAtm);
    const sInAtm = Math.max(0, -halfChordAtm - xSat);
    const sOutAtm = Math.max(0, halfChordAtm - xSat);
    setGeoFrustum(geoVolMesh, xSat, sInAtm, sOutAtm, tanHalfAng);
  } else {
    geoVolMesh.visible = false;
  }

  const discEarth = EARTH_R * EARTH_R - yCenter * yCenter;
  if (discEarth > 0) {
    const halfChordE = Math.sqrt(discEarth);
    const sInE = Math.max(0, -halfChordE - xSat);
    const sOutE = Math.max(0, halfChordE - xSat);
    setGeoFrustum(geoBlockMesh, xSat, sInE, sOutE, tanHalfAng);
  } else {
    geoBlockMesh.visible = false;
  }

  const geoHtpEl = document.getElementById("geo-htp");
  if (geoHtpEl) geoHtpEl.textContent = `hTP: ${hTp.toFixed(2)} km`;
}


// --- Third Box: 2D Equirectangular Earth Map & Footprints ---
let mapCanvas, mapCtx;
let worldLandFeatures = null;
fetch("https://cdn.jsdelivr.net/npm/world-atlas@2/land-110m.json")
  .then((r) => r.json())
  .then((topo) => {
    if (window.topojson) {
      worldLandFeatures = topojson.feature(topo, topo.objects.land).features;
      updateMapCanvas(sampleEventAt(simTimeSec));
    }
  })
  .catch(() => {});

function drawWorldLand(ctx, w, h) {
  if (!worldLandFeatures) return;
  const cLon = mapCenterLon !== null ? mapCenterLon : 0.0;
  ctx.fillStyle = "#f1f5f9";
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 0.85;

  const drawUnwrappedRing = (ring) => {
    if (!ring || ring.length < 3) return;
    // Split ring into continuous segments that do not cross the +-180 wrap seam
    const unwrapped = [];
    let wraps = false;
    let prevX = wrapLonDelta(ring[0][0], cLon);
    unwrapped.push([prevX, ring[0][1]]);
    for (let i = 1; i < ring.length; i++) {
      const x = wrapLonDelta(ring[i][0], cLon);
      if (Math.abs(x - prevX) > 180) wraps = true;
      unwrapped.push([x, ring[i][1]]);
      prevX = x;
    }

    if (!wraps) {
      ctx.beginPath();
      unwrapped.forEach(([xDeg, lat], idx) => {
        const px = ((xDeg + 180.0) / 360.0) * w;
        const py = ((90.0 - lat) / 180.0) * h;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else {
      // Draw ring shifted to both sides (-360 and +360) so clipping prevents triangular artifacts
      for (const shift of [-360, 0, 360]) {
        ctx.beginPath();
        let accX = wrapLonDelta(ring[0][0], cLon) + shift;
        ctx.moveTo(((accX + 180.0) / 360.0) * w, ((90.0 - ring[0][1]) / 180.0) * h);
        for (let i = 1; i < ring.length; i++) {
          let curX = wrapLonDelta(ring[i][0], cLon) + shift;
          while (curX - accX > 180) curX -= 360;
          while (curX - accX < -180) curX += 360;
          accX = curX;
          ctx.lineTo(((curX + 180.0) / 360.0) * w, ((90.0 - ring[i][1]) / 180.0) * h);
        }
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }
  };

  for (const feat of worldLandFeatures) {
    const geom = feat.geometry;
    if (!geom) continue;
    if (geom.type === "Polygon") {
      for (const ring of geom.coordinates) drawUnwrappedRing(ring);
    } else if (geom.type === "MultiPolygon") {
      for (const poly of geom.coordinates) {
        for (const ring of poly) drawUnwrappedRing(ring);
      }
    }
  }
}

let mapCenterLon = null;
function initMapCenterOnce(sMid) {
  if (mapCenterLon !== null || !sMid) return;
  const gmst = computeGmstRad(sMid.t);
  const rS = sMid.r_s;
  const d = [sMid.r_sun[0] - rS[0], sMid.r_sun[1] - rS[1], sMid.r_sun[2] - rS[2]];
  const dl = Math.hypot(d[0], d[1], d[2]);
  const u = [d[0] / dl, d[1] / dl, d[2] / dl];
  const tC = -(rS[0] * u[0] + rS[1] * u[1] + rS[2] * u[2]);
  const tMax = Math.max(2000, 2.0 * Math.max(0, tC));

  // Collect all longitudes along the full ray arc (0 -> tMax)
  const lons = [];
  const samples = 120;
  for (let i = 0; i <= samples; i++) {
    const tk = (i / samples) * tMax;
    const pt = [rS[0] + tk * u[0], rS[1] + tk * u[1], rS[2] + tk * u[2]];
    const ll = eciToLatLon(pt, gmst);
    let lon = ((ll.lon + 180) % 360 + 360) % 360 - 180;
    lons.push(lon);
  }
  lons.sort((a, b) => a - b);

  // Find the largest empty gap between consecutive longitudes on the 360 deg circle
  let maxGap = -1;
  let seamLon = 0;
  for (let i = 0; i < lons.length; i++) {
    const a = lons[i];
    const b = i + 1 < lons.length ? lons[i + 1] : lons[0] + 360;
    const gap = b - a;
    if (gap > maxGap) {
      maxGap = gap;
      seamLon = a + gap * 0.5;
    }
  }
  // Place map center exactly 180 deg opposite the largest empty gap
  let center = seamLon + 180;
  center = ((center + 180) % 360 + 360) % 360 - 180;
  mapCenterLon = center;
}

function wrapLonDelta(lon, center) {
  let d = (lon - center) % 360.0;
  if (d > 180.0) d -= 360.0;
  if (d < -180.0) d += 360.0;
  return d;
}

let legendLocked = false;
function lockMapLegendOnce(sMid) {
  if (legendLocked || !sMid) return;
  const leg = document.getElementById("map-legend");
  if (!leg) return;
  const gmst = computeGmstRad(sMid.t);
  const rS = sMid.r_s;
  const d = [sMid.r_sun[0] - rS[0], sMid.r_sun[1] - rS[1], sMid.r_sun[2] - rS[2]];
  const dl = Math.hypot(d[0], d[1], d[2]);
  const u = [d[0] / dl, d[1] / dl, d[2] / dl];
  const tC = -(rS[0] * u[0] + rS[1] * u[1] + rS[2] * u[2]);
  const tp = [rS[0] + tC * u[0], rS[1] + tC * u[1], rS[2] + tC * u[2]];
  const ll = eciToLatLon(tp, gmst);
  // Put legend in the corner farthest from the event's midpoint tangent point
  const onLeft = ll.lon < 0;
  const onTop = ll.lat > 0;
  leg.style.left = onLeft ? "auto" : "12px";
  leg.style.right = onLeft ? "12px" : "auto";
  leg.style.top = onTop ? "auto" : "54px";
  leg.style.bottom = onTop ? "12px" : "auto";
  legendLocked = true;
}

function positionMapLegend(tpXY, w, h) {
  const leg = document.getElementById("map-legend");
  if (!leg) return;
  // Place legend in the corner opposite the live tangent point
  const onLeft = tpXY.x < w * 0.5;
  const onTop = tpXY.y < h * 0.5;
  leg.style.left = onLeft ? "auto" : "12px";
  leg.style.right = onLeft ? "12px" : "auto";
  leg.style.top = onTop ? "auto" : "54px";
  leg.style.bottom = onTop ? "12px" : "auto";
}


function initMapCanvas() {
  mapCanvas = document.getElementById("earth-map-canvas");
  if (!mapCanvas) return;
  mapCtx = mapCanvas.getContext("2d");
  resizeMapCanvas();
  window.addEventListener("resize", () => {
    resizeMapCanvas();
    updateMapCanvas(sampleEventAt(simTimeSec));
  });
  document.addEventListener("fullscreenchange", () => {
    const btn = document.getElementById("btn-map-fullscreen");
    if (btn) btn.textContent = document.fullscreenElement === document.getElementById("map-box") ? "✕ Exit Fullscreen" : "⛶ Fullscreen";
    resizeMapCanvas();
    updateMapCanvas(sampleEventAt(simTimeSec));
  });
}

function resizeMapCanvas() {
  if (!mapCanvas) return;
  const parent = mapCanvas.parentElement;
  if (!parent) return;
  const dpr = window.devicePixelRatio || 1;
  const w = parent.clientWidth || 1000;
  const h = parent.clientHeight || 390;
  mapCanvas.width = Math.round(w * dpr);
  mapCanvas.height = Math.round(h * dpr);
  if (mapCtx) mapCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

// Convert ECI vector (Three.js or raw km) -> geodetic (latDeg, lonDeg) using GMST
function eciToLatLon(vEci, gmstRad) {
  // Raw JSON coordinates: [x, y, z] where z is North Pole
  const c = Math.cos(gmstRad);
  const s = Math.sin(gmstRad);
  const xE = c * vEci[0] + s * vEci[1];
  const yE = -s * vEci[0] + c * vEci[1];
  const zE = vEci[2];
  const lon = (Math.atan2(yE, xE) * 180.0) / Math.PI;
  const p = Math.hypot(xE, yE);
  const lat = (Math.atan2(zE, p * (1.0 - FLATTENING) * (1.0 - FLATTENING)) * 180.0) / Math.PI;
  return { lat, lon };
}

function latLonToXY(lat, lon, w, h) {
  const cLon = mapCenterLon !== null ? mapCenterLon : 0.0;
  const dLon = wrapLonDelta(lon, cLon);
  const x = ((dLon + 180.0) / 360.0) * w;
  const y = ((90.0 - lat) / 180.0) * h;
  return { x, y };
}

function updateMapCanvas(s) {
  if (!mapCanvas || !mapCtx || !s) return;
  const dpr = window.devicePixelRatio || 1;
  const w = mapCanvas.width / dpr;
  const h = mapCanvas.height / dpr;
  if (w <= 0 || h <= 0) return;

  if (mapCenterLon === null && currentEvent && currentEvent.steps && currentEvent.steps.length > 0) {
    initMapCenterOnce(currentEvent.steps[Math.floor(currentEvent.steps.length / 2)]);
  } else if (mapCenterLon === null) {
    initMapCenterOnce(s);
  }
  // Background ocean
  mapCtx.fillStyle = "#dbeafe";
  mapCtx.fillRect(0, 0, w, h);
  drawWorldLand(mapCtx, w, h);

  // Graticule lines (every 30 deg lon, 30 deg lat)
  mapCtx.strokeStyle = "rgba(71, 85, 105, 0.22)";
  mapCtx.lineWidth = 1;
  mapCtx.beginPath();
  for (let lon = -180; lon <= 180; lon += 30) {
    const x = ((lon + 180) / 360) * w;
    mapCtx.moveTo(x, 0);
    mapCtx.lineTo(x, h);
  }
  for (let lat = -90; lat <= 90; lat += 30) {
    const y = ((90 - lat) / 180) * h;
    mapCtx.moveTo(0, y);
    mapCtx.lineTo(w, y);
  }
  mapCtx.stroke();

  // Equator & Prime Meridian highlight
  mapCtx.strokeStyle = "rgba(51, 65, 85, 0.42)";
  mapCtx.beginPath();
  mapCtx.moveTo(0, h / 2);
  mapCtx.lineTo(w, h / 2);
  mapCtx.moveTo(w / 2, 0);
  mapCtx.lineTo(w / 2, h);
  mapCtx.stroke();

  // Labels
  mapCtx.fillStyle = "rgba(30, 41, 59, 0.80)";
  mapCtx.font = "10px system-ui, sans-serif";
  const cLonLbl = mapCenterLon !== null ? mapCenterLon : 0.0;
  for (let dLon = -150; dLon <= 150; dLon += 30) {
    const x = ((dLon + 180) / 360) * w;
    let disp = cLonLbl + dLon;
    if (disp > 180) disp -= 360;
    if (disp < -180) disp += 360;
    mapCtx.fillText(`${Math.round(disp)}°`, x + 3, h - 6);
  }
  for (let lat = -60; lat <= 60; lat += 30) {
    const y = ((90 - lat) / 180) * h;
    mapCtx.fillText(`${lat}°`, 4, y - 3);
  }

  const gmst = computeGmstRad(s.t);
  const rS = s.r_s;
  const rSun = s.r_sun;
  const dSunX = rSun[0] - rS[0];
  const dSunY = rSun[1] - rS[1];
  const dSunZ = rSun[2] - rS[2];
  const dSun = Math.hypot(dSunX, dSunY, dSunZ);
  const uHat = [dSunX / dSun, dSunY / dSun, dSunZ / dSun];

  // Orthonormal basis perpendicular to uHat for sampling the solar disk cone
  const ref = Math.abs(uHat[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  let b1 = [
    uHat[1] * ref[2] - uHat[2] * ref[1],
    uHat[2] * ref[0] - uHat[0] * ref[2],
    uHat[0] * ref[1] - uHat[1] * ref[0]
  ];
  const b1Len = Math.hypot(b1[0], b1[1], b1[2]);
  b1 = [b1[0] / b1Len, b1[1] / b1Len, b1[2] / b1Len];
  const b2 = [
    uHat[1] * b1[2] - uHat[2] * b1[1],
    uHat[2] * b1[0] - uHat[0] * b1[2],
    uHat[0] * b1[1] - uHat[1] * b1[0]
  ];

  // Full 3D volume nadir projection onto the 2D WGS-84 map:
  // Orange = cone segment strictly inside 0-70 km WGS-84 atmospheric shell (attenuated)
  // Yellow = cone segment strictly outside 70 km & not blocked by Earth (unattenuated), drawn ON TOP
  const sinHalfSun = SUN_R / Math.max(1e6, dSun);
  const rAtm = EARTH_R + 70.0;
  const ab = 1.0 / (1.0 - FLATTENING);
  const cLon = mapCenterLon !== null ? mapCenterLon : 0.0;
  const rBands = 6;
  const azSteps = 20;

  const attSegs = [];
  const unattSegs = [];

  for (let ri = 0; ri <= rBands; ri++) {
    const frac = ri / rBands;
    const nAz = ri === 0 ? 1 : azSteps;
    for (let ai = 0; ai < nAz; ai++) {
      const ang = (ai / nAz) * Math.PI * 2;
      const dx = uHat[0] + frac * sinHalfSun * (Math.cos(ang) * b1[0] + Math.sin(ang) * b2[0]);
      const dy = uHat[1] + frac * sinHalfSun * (Math.cos(ang) * b1[1] + Math.sin(ang) * b2[1]);
      const dz = uHat[2] + frac * sinHalfSun * (Math.cos(ang) * b1[2] + Math.sin(ang) * b2[2]);
      const dLen = Math.hypot(dx, dy, dz);
      const rHat = [dx / dLen, dy / dLen, dz / dLen];

      const rsX = rS[0], rsY = rS[1], rsZ = rS[2] * ab;
      const rhX = rHat[0], rhY = rHat[1], rhZ = rHat[2] * ab;
      const A = rhX * rhX + rhY * rhY + rhZ * rhZ;
      const B = rsX * rhX + rsY * rhY + rsZ * rhZ;
      const Cbase = rsX * rsX + rsY * rsY + rsZ * rsZ;

      const tTp = -B / A;
      // Symmetric span around the limb so unattenuated volume forms a matching long arc
      const tMax = Math.max(2000, 2.0 * Math.max(0, tTp));

      const discAtm = B * B - A * (Cbase - rAtm * rAtm);
      const discE = B * B - A * (Cbase - EARTH_R * EARTH_R);

      // Draw continuous yellow beam along [0, tMax] so there is no gap beneath exact s.poly
      unattSegs.push([0, tMax, rHat]);
    }
  }

  const drawRaySegments = (segs, color, width, steps) => {
    const nSteps = Math.max(steps, 120);
    mapCtx.strokeStyle = color;
    mapCtx.lineWidth = width;
    mapCtx.lineCap = "round";
    mapCtx.lineJoin = "round";
    for (const [t0, t1, rHat] of segs) {
      let prev = eciToLatLon([rS[0] + t0 * rHat[0], rS[1] + t0 * rHat[1], rS[2] + t0 * rHat[2]], gmst);
      let prevX = wrapLonDelta(prev.lon, cLon);
      mapCtx.beginPath();
      let started = false;
      for (let k = 1; k <= nSteps; k++) {
        const tk = t0 + (k / nSteps) * (t1 - t0);
        const cur = eciToLatLon([rS[0] + tk * rHat[0], rS[1] + tk * rHat[1], rS[2] + tk * rHat[2]], gmst);
        const curX = wrapLonDelta(cur.lon, cLon);
        // Break stroke cleanly at map wrap seam (and reject huge polar jumps)
        if (Math.abs(curX - prevX) < 180) {
          const p1 = latLonToXY(prev.lat, prev.lon, w, h);
          const p2 = latLonToXY(cur.lat, cur.lon, w, h);
          if (!started) {
            mapCtx.moveTo(p1.x, p1.y);
            started = true;
          }
          mapCtx.lineTo(p2.x, p2.y);
        } else {
          started = false;
        }
        prev = cur;
        prevX = curX;
      }
      mapCtx.stroke();
    }
  };

  // Solid opaque colors (no alpha stacking or brown outline artifacts)
  drawRaySegments(unattSegs, "#facc15", 3.6, 12); // Yellow: unattenuated (>70 km)
  // Approximate orange rays hidden so exact s.poly convex hull is shown cleanly

  // Precomputed 3D convex-hull ground footprint boundary (s.poly from occ_XXXX.json)
  if (Array.isArray(s.poly) && s.poly.length >= 3) {
    const pts = s.poly.map((p) => {
      if (Array.isArray(p)) return { lat: p[0], lon: p[1] };
      if (p && typeof p.lat === "number" && typeof p.lon === "number") return p;
      return null;
    }).filter(Boolean);
    if (pts.length >= 3) {
      mapCtx.save();
      mapCtx.fillStyle = "rgba(249, 115, 22, 0.65)";
      mapCtx.strokeStyle = "#c2410c";
      mapCtx.lineWidth = 2.0;
      mapCtx.beginPath();
      let prevLon = wrapLonDelta(pts[0].lon, cLon);
      let startXY = latLonToXY(pts[0].lat, pts[0].lon, w, h);
      mapCtx.moveTo(startXY.x, startXY.y);
      for (let i = 1; i < pts.length; i++) {
        const curLon = wrapLonDelta(pts[i].lon, cLon);
        const xy = latLonToXY(pts[i].lat, pts[i].lon, w, h);
        if (Math.abs(curLon - prevLon) <= 180) mapCtx.lineTo(xy.x, xy.y);
        else mapCtx.moveTo(xy.x, xy.y);
        prevLon = curLon;
      }
      if (Math.abs(wrapLonDelta(pts[0].lon, cLon) - prevLon) <= 180) {
        mapCtx.closePath();
      }
      mapCtx.fill();
      mapCtx.stroke();
      mapCtx.restore();
    }
  }

  // Sub-satellite point (cyan dot)
  const subSat = eciToLatLon(rS, gmst);
  const satXY = latLonToXY(subSat.lat, subSat.lon, w, h);
  mapCtx.fillStyle = "#0284c7";
  mapCtx.strokeStyle = "#ffffff";
  mapCtx.lineWidth = 1.5;
  mapCtx.beginPath();
  mapCtx.arc(satXY.x, satXY.y, 5.2, 0, Math.PI * 2);
  mapCtx.fill();
  mapCtx.stroke();
  const tC = -(rS[0] * uHat[0] + rS[1] * uHat[1] + rS[2] * uHat[2]);
  const tpC = [rS[0] + tC * uHat[0], rS[1] + tC * uHat[1], rS[2] + tC * uHat[2]];
  const tpLL = eciToLatLon(tpC, gmst);
  const tpXY = latLonToXY(tpLL.lat, tpLL.lon, w, h);
  mapCtx.strokeStyle = "#0f172a";
  mapCtx.lineWidth = 1.2;
  mapCtx.beginPath();
  mapCtx.moveTo(tpXY.x - 5, tpXY.y);
  mapCtx.lineTo(tpXY.x + 5, tpXY.y);
  mapCtx.moveTo(tpXY.x, tpXY.y - 5);
  mapCtx.lineTo(tpXY.x, tpXY.y + 5);
  mapCtx.stroke();

  lockMapLegendOnce(s);
  const coordsEl = document.getElementById("map-coords");
  if (coordsEl) {
    coordsEl.textContent = `TP: ${tpLL.lat.toFixed(1)}°, ${tpLL.lon.toFixed(1)}° · hTP: ${s.h_tp.toFixed(1)} km`;
  }
}


// --- Fourth Box: Three Synchronized Telemetry Graphs ---
let chartTsCanvas, chartTsCtx, chartShCanvas, chartShCtx, chartBrCanvas, chartBrCtx;
let eventFractionSeries = null;

function circleSegmentFrac(d) {
  // Fraction of unit disk below horizontal line y = d, for d in [-1, 1]
  if (d <= -1) return 0;
  if (d >= 1) return 1;
  return 0.5 + (d * Math.sqrt(Math.max(0, 1 - d * d)) + Math.asin(d)) / Math.PI;
}

function computeRayFractionsAtStep(s) {

  const rS = s.r_s;
  const rSun = s.r_sun;
  const dSunX = rSun[0] - rS[0], dSunY = rSun[1] - rS[1], dSunZ = rSun[2] - rS[2];
  const dSun = Math.hypot(dSunX, dSunY, dSunZ);
  const uHat = [dSunX / dSun, dSunY / dSun, dSunZ / dSun];

  // Distance from satellite to limb tangent plane along line of sight
  const ab = 1.0 / (1.0 - FLATTENING);
  const rsX = rS[0], rsY = rS[1], rsZ = rS[2] * ab;
  const rhX = uHat[0], rhY = uHat[1], rhZ = uHat[2] * ab;
  const A = rhX * rhX + rhY * rhY + rhZ * rhZ;
  const B = rsX * rhX + rsY * rhY + rsZ * rhZ;
  const tTp = Math.max(0, -B / A);

  // Solar disk half-height (km) at the tangent point
  const halfDiskKm = Math.max(1.0, tTp * (SUN_R / Math.max(1e6, dSun)));
  const hCenter = s.h_tp;

  // Smooth analytic area fractions bounded by h = 0 km (Earth) and h = 70 km (top of atmosphere)
  const dEarth = (0.0 - hCenter) / halfDiskKm;
  const dAtm = (70.0 - hCenter) / halfDiskKm;

  let phiBlocked = (typeof s.p_block === "number") ? s.p_block : circleSegmentFrac(dEarth);
  const belowAtm = circleSegmentFrac(dAtm);
  let phiAtm = (typeof s.p_atm === "number") ? s.p_atm : Math.max(0, belowAtm - phiBlocked);
  let phiUnatt = (typeof s.p_unatt === "number") ? s.p_unatt : Math.max(0, 1.0 - belowAtm);

  // Terrain-induced blocking exported by the Rust pipeline (DEM/ETOPO2022)
  let phiTerrain = 0;
  if (typeof s.phi_terrain === "number") phiTerrain = s.phi_terrain;
  else if (typeof s.terrain_blocked_frac === "number") phiTerrain = s.terrain_blocked_frac;
  if (phiTerrain > 0 && typeof s.p_atm !== "number") {
    const take = Math.min(phiTerrain, phiAtm);
    phiAtm -= take;
    phiTerrain = take;
  }

  // Use real 3D CSR shell fractions (s.s_phi) from occ_XXXX.json when available
  const nShells = 70;
  const shells = new Array(nShells);
  if (Array.isArray(s.s_phi) && s.s_phi.length === nShells) {
    for (let m = 0; m < nShells; m++) shells[m] = Math.max(0, s.s_phi[m]) * 100.0;
  } else {
    for (let m = 0; m < nShells; m++) {
      const belowShell = circleSegmentFrac(((m + 0.5) - hCenter) / halfDiskKm);
      shells[m] = Math.max(0, belowShell - phiBlocked) * 100.0;
    }
  }

  return {
    t: s.t,
    h_tp: s.h_tp,
    phi_unatt: phiUnatt,
    phi_atm: phiAtm,
    phi_blocked: phiBlocked,
    phi_terrain: phiTerrain,
    shells
  };
}

function buildEventFractionSeries() {
  if (!currentEvent || !currentEvent.steps || currentEvent.steps.length === 0) return null;
  const steps = currentEvent.steps;
  const t0 = steps[0].t;
  const raw = steps.map((st) => {
    const f = computeRayFractionsAtStep(st);
    f.elapsed = st.t - t0;
    return f;
  });

  // 2-pass triangular/Gaussian smoothing sized to ~4% of event length to eliminate
  // discrete Gauss-Legendre ray-ring quantization bumps while keeping sum = 1
  const half = Math.max(2, Math.min(24, Math.round(raw.length * 0.04)));
  const smoothPass = (arr) => arr.map((pt, i) => {
    let sumB = 0, sumA = 0, sumW = 0;
    for (let k = Math.max(0, i - half); k <= Math.min(arr.length - 1, i + half); k++) {
      const w = (half + 1) - Math.abs(k - i);
      sumB += arr[k].phi_blocked * w;
      sumA += arr[k].phi_atm * w;
      sumW += w;
    }
    const b = sumB / sumW;
    const a = sumA / sumW;
    return { ...pt, phi_blocked: b, phi_atm: a, phi_unatt: Math.max(0, 1.0 - b - a) };
  });

  return smoothPass(smoothPass(raw));
}

function initCharts() {
  chartTsCanvas = document.getElementById("chart-timeseries");
  chartShCanvas = document.getElementById("chart-shells");
  chartBrCanvas = document.getElementById("chart-breakdown");
  if (!chartTsCanvas || !chartShCanvas || !chartBrCanvas) return;
  chartTsCtx = chartTsCanvas.getContext("2d");
  chartShCtx = chartShCanvas.getContext("2d");
  chartBrCtx = chartBrCanvas.getContext("2d");
  resizeCharts();
  window.addEventListener("resize", () => {
    resizeCharts();
    updateCharts(sampleEventAt(simTimeSec));
  });
}

function resizeOneCanvas(canvas, ctx) {
  if (!canvas || !ctx) return { w: 0, h: 0 };
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 300;
  const h = canvas.clientHeight || 260;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h };
}

function resizeCharts() {
  resizeOneCanvas(chartTsCanvas, chartTsCtx);
  resizeOneCanvas(chartShCanvas, chartShCtx);
  resizeOneCanvas(chartBrCanvas, chartBrCtx);
}

function updateCharts(s) {
  if (!chartTsCanvas || !s) return;
  if (!eventFractionSeries) eventFractionSeries = buildEventFractionSeries();
  const series = eventFractionSeries;
  const curFrac = computeRayFractionsAtStep(s);
  const t0 = series && series.length ? series[0].t : s.t;
  const elapsed = s.t - t0;

  const rEl = document.getElementById("charts-readout");
  if (rEl) rEl.textContent = `t: ${elapsed.toFixed(1)} s · h_TP: ${s.h_tp.toFixed(1)} km`;

  // 1. Time-Series Stacked Area + h_TP Chart
  if (series && series.length > 1) {
    const { w, h } = resizeOneCanvas(chartTsCanvas, chartTsCtx);
    const ctx = chartTsCtx;
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 48, r: 52, t: 10, b: 40 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);
    const tMax = Math.max(1e-6, series[series.length - 1].elapsed);
    let hMin = Infinity, hMax = -Infinity;
    for (const pt of series) {
      if (pt.h_tp < hMin) hMin = pt.h_tp;
      if (pt.h_tp > hMax) hMax = pt.h_tp;
    }
    const hPad = Math.max(10, (hMax - hMin) * 0.08);
    hMin = Math.floor((hMin - hPad) / 10) * 10;
    hMax = Math.ceil((hMax + hPad) / 10) * 10;

    const xOf = (t) => pad.l + (t / tMax) * pw;
    const yPhi = (p) => pad.t + (1 - p) * ph;
    const yH = (hv) => pad.t + (1 - (hv - hMin) / Math.max(1, hMax - hMin)) * ph;

    // Stacked areas: Blocked (bottom), Atm (middle), Unatt (top)
    // Unatt fills entire plot top background
    ctx.fillStyle = "rgba(253, 224, 71, 0.72)";
    ctx.fillRect(pad.l, pad.t, pw, ph);

    // Blocked + Atm area (sky blue)
    ctx.beginPath();
    ctx.moveTo(xOf(series[0].elapsed), yPhi(0));
    for (const pt of series) ctx.lineTo(xOf(pt.elapsed), yPhi(pt.phi_blocked + pt.phi_atm));
    ctx.lineTo(xOf(series[series.length - 1].elapsed), yPhi(0));
    ctx.closePath();
    ctx.fillStyle = "rgba(56, 189, 248, 0.75)";
    ctx.fill();

    // Blocked area (coral red)
    ctx.beginPath();
    ctx.moveTo(xOf(series[0].elapsed), yPhi(0));
    for (const pt of series) ctx.lineTo(xOf(pt.elapsed), yPhi(pt.phi_blocked));
    ctx.lineTo(xOf(series[series.length - 1].elapsed), yPhi(0));
    ctx.closePath();
    ctx.fillStyle = "rgba(248, 113, 113, 0.80)";
    ctx.fill();

    // Subtle gridlines
    ctx.strokeStyle = "rgba(15, 23, 42, 0.10)";
    ctx.lineWidth = 1;
    for (const p of [0, 0.5, 1]) {
      const y = yPhi(p);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
    }

    // Horizontal line at h_TP = 0 km if in range
    if (hMin <= 0 && hMax >= 0) {
      const y0 = yH(0);
      ctx.strokeStyle = "rgba(120, 53, 15, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + pw, y0); ctx.stroke();
    }

    // Dashed h_TP curve
    ctx.save();
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    series.forEach((pt, i) => {
      const x = xOf(pt.elapsed), y = yH(pt.h_tp);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    // Live vertical cursor
    const cx = xOf(Math.max(0, Math.min(tMax, elapsed)));
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();

    // Axes & labels
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph);
    ctx.stroke();

    ctx.fillStyle = "#1e293b";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const p of [0, 0.5, 1]) ctx.fillText(String(p), pad.l - 6, yPhi(p));

    ctx.textAlign = "left";
    const hStep = (hMax - hMin) > 120 ? 50 : 25;
    for (let hv = Math.ceil(hMin / hStep) * hStep; hv <= hMax; hv += hStep) {
      const y = yH(hv);
      if (y >= pad.t + 6 && y <= pad.t + ph - 6) ctx.fillText(String(hv), pad.l + pw + 6, y);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const tStep = (() => { const r = tMax / 5; const p = Math.pow(10, Math.floor(Math.log10(Math.max(1e-6, r)))); const m = r / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p; })();
    for (let tv = 0; tv <= tMax; tv += tStep) {
      ctx.fillText(String(tv), xOf(tv), pad.t + ph + 6);
    }

    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText("Elapsed Event Time (s)", pad.l + pw / 2, h - 16);

    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Beam Fraction Φ", 0, 0);
    ctx.restore();

    ctx.save();
    ctx.translate(w - 14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("h_TP (km)", 0, 0);
    ctx.restore();
  }

  // 2. Shell Fraction Horizontal Bar Chart
  {
    const { w, h } = resizeOneCanvas(chartShCanvas, chartShCtx);
    const ctx = chartShCtx;
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 48, r: 16, t: 10, b: 40 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);

    // Vertical gridlines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (const v of [0, 50, 100]) {
      const x = pad.l + (v / 100) * pw;
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
    }
    // Horizontal gridlines
    for (const alt of [0, 20, 40, 60]) {
      const y = pad.t + (1 - alt / 70) * ph;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
    }

    // Bars (70 x 1 km shells)
    const barH = Math.max(1.2, ph / 70 - 0.4);
    ctx.fillStyle = "#38bdf8";
    for (let m = 0; m < 70; m++) {
      const pct = curFrac.shells[m];
      if (pct <= 0) continue;
      const y = pad.t + (1 - (m + 1) / 70) * ph;
      ctx.fillRect(pad.l, y, (pct / 100) * pw, barH);
    }

    // Axes & labels
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph);
    ctx.stroke();

    ctx.fillStyle = "#1e293b";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const alt of [0, 20, 40, 60]) ctx.fillText(String(alt), pad.l - 6, pad.t + (1 - alt / 70) * ph);

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of [0, 50, 100]) ctx.fillText(String(v), pad.l + (v / 100) * pw, pad.t + ph + 6);

    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText("Shell Fraction Φ_m(t) (%)", pad.l + pw / 2, h - 16);

    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Shell h_m (km)", 0, 0);
    ctx.restore();
  }

  // 3. Instantaneous Beam Breakdown Bar Chart
  {
    const { w, h } = resizeOneCanvas(chartBrCanvas, chartBrCtx);
    const ctx = chartBrCtx;
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 46, r: 12, t: 10, b: 56 };
    const pw = Math.max(10, w - pad.l - pad.r);
    const ph = Math.max(10, h - pad.t - pad.b);

    // Gridlines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (const v of [0, 50, 100]) {
      const y = pad.t + (1 - v / 100) * ph;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
    }

    const bars = [
      { label: "Unattenuated", val: curFrac.phi_unatt * 100, color: "#facc15" },
      { label: "Atmosphere", val: curFrac.phi_atm * 100, color: "#38bdf8" },
      { label: "Earth Blk", val: curFrac.phi_blocked * 100, color: "#ef4444" },
      { label: "Terrain Blk", val: curFrac.phi_terrain * 100, color: "#64748b" }
    ];

    const slot = pw / bars.length;
    const bw = Math.min(48, slot * 0.72);
    bars.forEach((b, i) => {
      const x = pad.l + i * slot + (slot - bw) / 2;
      const bh = (b.val / 100) * ph;
      ctx.fillStyle = b.color;
      ctx.fillRect(x, pad.t + ph - bh, bw, bh);

      // Rotated label (angled cleanly with generous bottom padding)
      ctx.save();
      ctx.translate(x + bw / 2, pad.t + ph + 8);
      ctx.rotate(-0.42);
      ctx.fillStyle = "#1e293b";
      ctx.font = "11px system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(b.label, 0, 0);
      ctx.restore();
    });

    // Baseline & Y labels
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph); ctx.stroke();

    ctx.fillStyle = "#1e293b";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of [0, 50, 100]) ctx.fillText(String(v), pad.l - 6, pad.t + (1 - v / 100) * ph);

    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText("Beam (%)", 0, 0);
    ctx.restore();
  }
}


function syncBoxControlsAndTitle() {
  const titleEl = document.getElementById("event-space-title");
  if (titleEl && typeof currentEvent !== "undefined" && currentEvent && currentEvent.event_id !== undefined) {
    titleEl.textContent = `Occultation Event #${String(currentEvent.event_id).padStart(4, "0")}: As viewed from Space`;
  }
  const playBtns = document.querySelectorAll(".sync-play-btn");
  const speedSels = document.querySelectorAll(".sync-speed-sel");

  const updateBtnLabels = () => {
    const playing = typeof isPlaying !== "undefined" ? isPlaying : false;
    playBtns.forEach((b) => { b.textContent = playing ? "Pause" : "Play"; });
  };

  playBtns.forEach((btn) => {
    btn.onclick = () => {
      if (typeof isPlaying !== "undefined") {
        isPlaying = !isPlaying;
      } else {
        const mainBtn = document.getElementById("play-pause-btn");
        if (mainBtn) mainBtn.click();
      }
      updateBtnLabels();
    };
  });

  speedSels.forEach((sel) => {
    sel.onchange = (e) => {
      const val = parseFloat(e.target.value);
      if (typeof playbackSpeed !== "undefined") playbackSpeed = val;
      speedSels.forEach((other) => { other.value = String(val); });
      const mainSpeed = document.getElementById("speed-select");
      if (mainSpeed) {
        mainSpeed.value = String(val);
        mainSpeed.dispatchEvent(new Event("change"));
      }
    };
  });
  updateBtnLabels();
}
