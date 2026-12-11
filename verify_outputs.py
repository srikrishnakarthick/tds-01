import os
import json
import numpy as np
import xarray as xr

NC_PATH = "tds01_occultations.nc"
INDEX_PATH = "web_data/events_index.json"

ds = xr.open_dataset(NC_PATH)

n_events = ds.sizes["event"]
n_steps = ds.sizes["step"]
n_shells = ds.sizes["shell"]
n_poly = ds.sizes["poly_pt"]

print(f"=== 1. Schema & Dimensions Check ===")
print(f"Events: {n_events} | Steps: {n_steps} | Shells: {n_shells} | Footprint polygon pts: {n_poly}")
assert n_shells == 70 and n_poly == 128

# ----------------------------------------------------------------------------
# 2. Conservation & Shell Monotonicity Checks (Sections 1.4.2 & 1.4.3)
# ----------------------------------------------------------------------------
p_unatt = ds["phi_unatt"].values
p_block = ds["phi_blocked"].values
p_atm = ds["phi_atm"].values
s_phi = ds["shell_phi"].values
s_ds = ds["shell_slant_km"].values

conservation_err = np.max(np.abs(p_unatt + p_block + p_atm - 1.0))
mono_violations = int(np.sum(np.diff(s_phi, axis=1) < -1e-5))
atm_top_err = np.max(np.abs(s_phi[:, -1] - p_atm))

print(f"\n=== 2. Beam Conservation & Shell Consistency ===")
print(f"Max |phi_unatt + phi_blocked + phi_atm - 1|: {conservation_err:.2e}")
print(f"Shell monotonicity violations (Phi_m > Phi_m+1): {mono_violations}")
print(f"Max |shell_phi[:, 69] - phi_atm|: {atm_top_err:.2e}")
print(f"Max disk-averaged 1-km shell slant path: {np.max(s_ds):.2f} km")
assert conservation_err < 1e-12
assert mono_violations == 0
assert atm_top_err < 1e-5

# ----------------------------------------------------------------------------
# 3. 2D Atmospheric Ground Footprint dG(t) & Centroid P_geom(t) (Section 1.5)
# ----------------------------------------------------------------------------
plat = ds["footprint_lat_deg"].values
plon = ds["footprint_lon_deg"].values
clat = ds["centroid_lat_deg"].values
clon = ds["centroid_lon_deg"].values

def sph_to_xyz(lat_deg, lon_deg):
    la = np.radians(lat_deg)
    lo = np.radians(lon_deg)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)

# Check mid-event steps where phi_atm > 0.05 (well-formed 2D atmospheric bundle)
active_idx = np.where(p_atm > 0.05)[0]
sample_idx = active_idx[::max(1, len(active_idx) // 500)]

poly_xyz = sph_to_xyz(plat[sample_idx], plon[sample_idx])  # (M, 128, 3)
# Perimeter arc length along 128 vertices (km)
seg_lengths = np.linalg.norm(np.roll(poly_xyz, -1, axis=1) - poly_xyz, axis=-1) * 6378.137
perimeters_km = np.sum(seg_lengths, axis=1)

# Cross-track width check: distance between opposite sides of the 128-pt closed loop (indices 16 and 80)
cross_widths_km = np.linalg.norm(poly_xyz[:, 16, :] - poly_xyz[:, 80, :], axis=-1) * 6378.137

# Independent Simpson's 1/3 centroid verification against stored centroid_lat/lon_deg
w_simp = np.ones(n_poly + 1)
w_simp[1:-1:2] = 4.0
w_simp[2:-1:2] = 2.0
poly_closed = np.concatenate([poly_xyz, poly_xyz[:, :1, :]], axis=1)
u_avg = np.einsum("k,mki->mi", w_simp, poly_closed) / np.sum(w_simp)
recomp_lat = np.degrees(np.arctan2(u_avg[:, 2], np.hypot(u_avg[:, 0], u_avg[:, 1])))
recomp_lon = np.degrees(np.arctan2(u_avg[:, 1], u_avg[:, 0]))

cent_xyz = sph_to_xyz(clat[sample_idx], clon[sample_idx])
recomp_xyz = sph_to_xyz(recomp_lat, recomp_lon)
centroid_err_km = np.max(np.linalg.norm(cent_xyz - recomp_xyz, axis=-1)) * 6378.137

print(f"\n=== 3. 2D Ground Footprint dG(t) & Centroid P_geom(t) ===")
print(f"Footprint perimeter range (active steps): {perimeters_km.min():.1f} to {perimeters_km.max():.1f} km")
print(f"Cross-track footprint width range:       {cross_widths_km.min():.2f} to {cross_widths_km.max():.2f} km")
print(f"Max Simpson centroid discrepancy:        {centroid_err_km:.4f} km")
assert np.median(cross_widths_km) > 15.0, "Footprint collapsed to 1D line!"
assert centroid_err_km < 0.05

# ----------------------------------------------------------------------------
# 4. Web JSON Archive Integrity Check
# ----------------------------------------------------------------------------
with open(INDEX_PATH, "r") as f:
    index_data = json.load(f)

assert len(index_data) == n_events, f"Index count {len(index_data)} != NetCDF events {n_events}"
sample_ev = index_data[len(index_data) // 2]["event_id"]
with open(f"web_data/events/occ_{sample_ev:04d}.json", "r") as f:
    ev_detail = json.load(f)

assert len(ev_detail["steps"]) > 0
assert len(ev_detail["steps"][0]["poly"]) == 64

print(f"\n=== 4. Web JSON Archive Check ===")
print(f"events_index.json entries: {len(index_data)} | Sample occ_{sample_ev:04d}.json steps: {len(ev_detail['steps'])}")
print("\nALL CHECKS PASSED SUCCESSFULLY.")
