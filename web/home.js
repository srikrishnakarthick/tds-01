const EPOCH_MS = Date.parse("2027-01-15T10:31:00.000Z");
let eventsIndex = [];

function formatUtc(tSec) {
  const d = new Date(EPOCH_MS + tSec * 1000);
  return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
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

function renderTable() {
  const regimeVal = document.getElementById("regime-filter").value;
  const regionVal = document.getElementById("region-filter").value;
  const searchVal = document.getElementById("search-input").value.trim();

  const filtered = eventsIndex.filter((ev) => {
    if (regimeVal !== "ALL" && ev.regime !== regimeVal) return false;
    if (regionVal !== "ALL" && ev.region !== regionVal) return false;
    if (searchVal !== "" && String(ev.event_id) !== searchVal) return false;
    return true;
  });

  document.getElementById("event-count").textContent = `Showing ${filtered.length} of ${eventsIndex.length} events`;

  const tbody = document.getElementById("events-tbody");
  tbody.innerHTML = "";

  filtered.forEach((ev) => {
    const tr = document.createElement("tr");
    tr.onclick = () => {
      window.location.href = `event.html?id=${ev.event_id}`;
    };
    const startSec = ev.t_start_sec;
    const endSec = ev.t_end_sec !== undefined ? ev.t_end_sec : ev.t_start_sec + ev.duration_sec;

    tr.innerHTML = `
      <td><strong>#${String(ev.event_id).padStart(4, "0")}</strong></td>
      <td><span class="badge badge-${ev.regime}">${String(ev.regime).toUpperCase() === "INGRESS" ? "SUNSET" : String(ev.regime).toUpperCase() === "EGRESS" ? "SUNRISE" : ev.regime}</span></td>
      <td>${ev.region}</td>
      <td>${formatUtc(startSec)}</td>
      <td>${formatUtc(endSec)}</td>
      <td>${ev.duration_sec.toFixed(1)}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function init() {
  const res = await fetch("../web_data/events_index.json");
  eventsIndex = await res.json();
  eventsIndex.forEach((ev) => {
    ev.region = classifyEventRegion(ev);
  });

  document.getElementById("regime-filter").onchange = renderTable;
  document.getElementById("region-filter").onchange = renderTable;
  document.getElementById("search-input").oninput = renderTable;

  renderTable();
}

init();
