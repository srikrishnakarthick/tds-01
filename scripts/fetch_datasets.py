import os
import subprocess
import numpy as np
from astropy.time import Time, TimeDelta
from astropy.coordinates import get_body, TETE, solar_system_ephemeris
import astropy.units as u
from netCDF4 import Dataset
from PIL import Image
from scipy.ndimage import zoom

Image.MAX_IMAGE_PIXELS = None

EPH_PATH = "/mnt/c/Users/Kishore Karthick/Downloads/FINAL_STK_eph.e"
SOLAR_BIN = "solar_de440.bin"
RELIEF_BIN = "relief_etopo2022_egm2008.bin"

def fetch_file(url: str, dest: str, label: str):
    print(f"      Downloading {label}...")
    subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", dest, url],
        check=True,
    )

# 1. Parse Ephemeris Timestamps & Scenario Epoch from STK .e File
times = []
epoch = Time("2027-01-15T10:31:00.000", scale="utc")
in_block = False

with open(EPH_PATH, "r") as f:
    for line in f:
        s = line.strip()
        if not s:
            continue
        if s.startswith("ScenarioEpoch"):
            raw_epoch = s.split(None, 1)[1].strip()
            epoch = Time.strptime(raw_epoch, "%d-%b-%Y %H:%M:%S.%f", scale="utc")
        elif s.startswith("EphemerisTimePosVel"):
            in_block = True
        elif s.startswith("END"):
            break
        elif in_block:
            parts = s.split()
            try:
                times.append(float(parts[0]))
            except ValueError:
                break

times = np.array(times, dtype=np.float64)
assert len(times) > 0, f"No timestamps parsed from {EPH_PATH}"
assert np.all(np.diff(times) > 0), "Ephemeris timestamps are not strictly increasing!"
print(f"[1/4] Parsed {len(times)} timestamps ({times[0]:.3f}s to {times[-1]:.3f}s) | Epoch: {epoch.isot} UTC")

# 2. Compute JPL DE440 Geocentric Solar Vectors in ECI True-of-Date (TETE)
if not os.path.exists(SOLAR_BIN):
    solar_system_ephemeris.set("de440")
    obstimes = epoch + TimeDelta(times, format="sec")
    sun_gcrs = get_body("sun", obstimes)
    sun_tod = sun_gcrs.transform_to(TETE(obstime=obstimes)).cartesian.xyz.to(u.km).value.T
    sun_tod = np.ascontiguousarray(sun_tod, dtype=np.float64)
    sun_tod.tofile(SOLAR_BIN)
    print(f"[2/4] Saved {SOLAR_BIN}: shape={sun_tod.shape}")
else:
    print(f"[2/4] Using existing {SOLAR_BIN}.")

# 3. Fetch 1-Arcmin Global Relief (H_MSL) + EGM2008 Geoid -> WGS-84 Height (km)
relief_grd = "earth_relief_01m_g.grd"
geoid_tif = "us_nga_egm08_25.tif"

print("[3/4] Fetching 1-arcmin relief and EGM2008 geoid grids...")
fetch_file(
    "https://www.star.nesdis.noaa.gov/data/socd3/lsa/gmtdata/earth_relief_01m_g.grd",
    relief_grd,
    "1-arcmin global relief grid (~270 MB)",
)
fetch_file(
    "https://cdn.proj.org/us_nga_egm08_25.tif",
    geoid_tif,
    "EGM2008 2.5-arcmin geoid grid (~75 MB)",
)

try:
    with Dataset(relief_grd, "r") as ds:
        h_msl_m = np.array(ds.variables["z"][:], dtype=np.float32)
except OSError as e:
    os.remove(relief_grd)
    raise RuntimeError(f"Corrupted {relief_grd} removed; re-run script to retry download.") from e

# PROJ EGM2008 GeoTIFF runs North->South (90..-90); flip to match South->North (-90..90)
geoid_s2n = np.flipud(np.array(Image.open(geoid_tif), dtype=np.float32))
zoom_factors = (h_msl_m.shape[0] / geoid_s2n.shape[0], h_msl_m.shape[1] / geoid_s2n.shape[1])
n_egm08_m = zoom(geoid_s2n, zoom_factors, order=1).astype(np.float32)
del geoid_s2n

# WGS-84 ellipsoidal surface height h_surf = H_MSL + N_EGM2008 (in km)
h_surf_km = np.ascontiguousarray((h_msl_m + n_egm08_m) / 1000.0, dtype=np.float32)
del h_msl_m, n_egm08_m

with open(RELIEF_BIN, "wb") as f:
    np.array([h_surf_km.shape[0], h_surf_km.shape[1]], dtype=np.uint32).tofile(f)
    h_surf_km.tofile(f)

print(f"      Saved {RELIEF_BIN}: shape={h_surf_km.shape}")
del h_surf_km

# 4. Automated Verification & Cleanup of Intermediate Downloads
print("[4/4] Verifying generated binary files...")

sun_check = np.fromfile(SOLAR_BIN, dtype=np.float64).reshape(-1, 3)
assert sun_check.shape == (len(times), 3), f"Unexpected solar shape: {sun_check.shape}"
assert np.all(np.isfinite(sun_check)), "NaN or Inf found in solar_de440.bin!"
sun_dist_au = np.linalg.norm(sun_check, axis=1) / 149597870.7
assert 0.98 < sun_dist_au.min() and sun_dist_au.max() < 1.02, f"Unphysical Sun distance: {sun_dist_au.min():.4f}..{sun_dist_au.max():.4f} AU"

with open(RELIEF_BIN, "rb") as f:
    dims = np.fromfile(f, dtype=np.uint32, count=2)
    relief_check = np.fromfile(f, dtype=np.float32).reshape(dims[0], dims[1])

assert tuple(dims) == (10801, 21601), f"Unexpected relief dimensions: {dims}"
assert np.all(np.isfinite(relief_check)), "NaN or Inf found in relief_etopo2022_egm2008.bin!"
assert -11.5 < relief_check.min() < -10.0, f"Unexpected ocean trench minimum: {relief_check.min():.3f} km"
assert 8.0 < relief_check.max() < 9.5, f"Unexpected Himalayan peak maximum: {relief_check.max():.3f} km"

lat_idx = int(round((27.988 + 90.0) / 180.0 * 10800))
lon_idx = int(round((86.925 + 180.0) / 360.0 * 21600))
everest_patch_max = relief_check[lat_idx-6:lat_idx+7, lon_idx-6:lon_idx+7].max()
assert everest_patch_max > 8.0, f"Himalayan spot-check too low: {everest_patch_max:.3f} km"

print(f"      PASS: solar_de440.bin | {len(sun_check)} vectors | Sun distance: {sun_dist_au.min():.4f} to {sun_dist_au.max():.4f} AU")
print(f"      PASS: relief_etopo2022_egm2008.bin | {dims[0]}x{dims[1]} | Range: [{relief_check.min():.3f}, {relief_check.max():.3f}] km | Everest region max: {everest_patch_max:.3f} km")

for raw_file in (relief_grd, geoid_tif):
    if os.path.exists(raw_file):
        os.remove(raw_file)
print(f"      CLEANUP: Removed intermediate files ({relief_grd}, {geoid_tif}).")
