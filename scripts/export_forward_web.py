import json
import os
import sys
import numpy as np
import netCDF4 as nc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from angular_response import eval_g_alpha

GEO_NC = "tds01_occultations_3d.nc"
FWD_NC = "tds01_forward_model.nc"
OUT_DIR = "web_data/forward"
WEB_STRIDE = 5  # 1.5 s cadence matching occ_XXXX.json

os.makedirs(OUT_DIR, exist_ok=True)

with nc.Dataset(GEO_NC) as gds, nc.Dataset(FWD_NC) as fds:
    ev_ids = np.asarray(fds.variables["event_id"][:], dtype=int)
    offsets = np.asarray(fds.variables["step_offset"][:], dtype=int)
    counts = np.asarray(fds.variables["step_count"][:], dtype=int)
    t_starts = np.asarray(gds.variables["t_start_sec"][:], dtype=float)

    time_sec = np.asarray(gds.variables["time_sec"][:], dtype=float)
    r_s_all = np.asarray(gds.variables["r_s_tod_km"][:], dtype=float)
    r_sun_all = np.asarray(gds.variables["r_sun_tod_km"][:], dtype=float)
    c_lon_all = np.asarray(gds.variables["centroid_lon_deg"][:], dtype=float)

    f_hh_all = np.asarray(fds.variables["F_HH_Wm2"][:], dtype=float)
    f_hu_all = np.asarray(fds.variables["F_Hu_Wm2"][:], dtype=float)
    i_hh_all = np.asarray(fds.variables["I_ph_HH_A"][:], dtype=float)
    i_hu_all = np.asarray(fds.variables["I_ph_Hu_A"][:], dtype=float)
    e_spec_all = np.asarray(fds.variables["E_spec_5nm"][:], dtype=float)
    e_toa_all = np.asarray(fds.variables["E_toa_5nm"][:], dtype=float)

    o3_vmr_mean = np.asarray(fds.variables["o3_vmr_mean"][:], dtype=float)
    o3_vmr_dev = np.asarray(fds.variables["o3_vmr_max_dev"][:], dtype=float)
    o3_nd_mean = np.asarray(fds.variables["o3_nd_mean"][:], dtype=float)
    o3_nd_dev = np.asarray(fds.variables["o3_nd_max_dev"][:], dtype=float)

wl_nm = [200 + 5 * k for k in range(41)]

for idx, ev_id in enumerate(ev_ids):
    off = offsets[idx]
    cnt = counts[idx]
    sl = slice(off, off + cnt)

    t = time_sec[sl]
    r_s = r_s_all[sl]
    r_sun = r_sun_all[sl]
    c_lon = c_lon_all[sl]

    # Spacecraft velocity via central differences (one-sided at endpoints)
    v_s = np.gradient(r_s, t, axis=0)
    v_hat = v_s / np.maximum(np.linalg.norm(v_s, axis=1, keepdims=True), 1e-12)
    u_sun = r_sun - r_s
    u_hat = u_sun / np.maximum(np.linalg.norm(u_sun, axis=1, keepdims=True), 1e-12)
    dots = np.clip(np.sum(u_hat * v_hat, axis=1), -1.0, 1.0)
    alpha_deg = np.degrees(np.arcsin(dots))
    g_alpha = np.asarray(eval_g_alpha(alpha_deg, mode="total"), dtype=float)

    i_hh_uA = i_hh_all[sl] * g_alpha * 1e6
    i_hu_uA = i_hu_all[sl] * g_alpha * 1e6
    f_hh = f_hh_all[sl]
    f_hu = f_hu_all[sl]
    e_spec = e_spec_all[sl]

    s_web = slice(None, None, WEB_STRIDE)
    payload = {
        "event_id": int(ev_id),
        "t_start_sec": float(t_starts[idx]),
        "wl_nm": wl_nm,
        "t_elapsed": np.round(t[s_web] - t[0], 3).tolist(),
        "centroid_lon_deg": np.round(c_lon[s_web], 3).tolist(),
        "alpha_deg": np.round(alpha_deg[s_web], 2).tolist(),
        "g_alpha": np.round(g_alpha[s_web], 4).tolist(),
        "I_HH_uA": np.round(i_hh_uA[s_web], 4).tolist(),
        "I_Hu_uA": np.round(i_hu_uA[s_web], 4).tolist(),
        "F_HH": np.round(f_hh[s_web], 4).tolist(),
        "F_Hu": np.round(f_hu[s_web], 4).tolist(),
        "E_toa": np.round(e_toa_all[idx], 5).tolist(),
        "E_spec": np.round(e_spec[s_web], 5).tolist(),
        "o3_vmr_mean_ppm": np.round(o3_vmr_mean[idx] * 1e6, 4).tolist(),
        "o3_vmr_max_dev_ppm": np.round(o3_vmr_dev[idx] * 1e6, 4).tolist(),
        "o3_nd_mean_1e12": np.round(o3_nd_mean[idx] / 1e12, 4).tolist(),
        "o3_nd_max_dev_1e12": np.round(o3_nd_dev[idx] / 1e12, 4).tolist(),
    }
    out_path = os.path.join(OUT_DIR, f"fwd_{ev_id:04d}.json")
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"Exported {out_path} ({len(payload['t_elapsed'])} web steps)")
