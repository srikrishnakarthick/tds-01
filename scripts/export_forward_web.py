import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
from angular_response import eval_g_alpha
import os, json, glob
import numpy as np
import netCDF4 as nc

GEO_NC = "tds01_occultations.nc"
FWD_NC = "tds01_forward_model.nc"
SPEC_CSV = "forward_data/spectral_inputs_200_400.csv"
O3_DIR = "forward_data/o3_xsec"
GEOS_DIR = "forward_data/geos_cf"
OUT_DIR = "web_data/forward"
os.makedirs(OUT_DIR, exist_ok=True)

# 200..400 nm at 5 nm step (41 points) for fast browser animation
WL_FULL = np.arange(200.0, 401.0, 1.0)
SUB_IDX = np.arange(0, 201, 5)
WL_SUB = WL_FULL[SUB_IDX]
AU_KM = 1.495978707e8
K_B = 1.380649e-23
N_SHELLS = 70

# Load spectral CSV (wl, E0, T_fs, T_px, R_sic)
spec = np.loadtxt(SPEC_CSV, delimiter=",", skiprows=1)
E0_sub = spec[SUB_IDX, 1]

# Rayleigh cross section (cm^2)
lam = WL_SUB / 1000.0
sig_r = ((1.0455996 - 341.29061 / lam**2 - 0.90230850 * lam**2) /
         (1.0 + 0.0027059889 / lam**2 - 85.968563 * lam**2)) * 1e-28

# Load MPI-Mainz O3 cross-sections
o3_temps, o3_rows = [], []
for T in [193, 203, 213, 223, 233, 243, 253, 263, 273, 283, 293]:
    p = f"{O3_DIR}/o3_{T}K.txt"
    if not os.path.exists(p):
        continue
    xs, ys = [], []
    with open(p) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                xs.append(float(parts[0]))
                ys.append(float(parts[1]))
    if len(xs) > 10:
        o3_temps.append(float(T))
        o3_rows.append(np.interp(WL_SUB, xs, ys))
o3_temps = np.array(o3_temps)
o3_rows = np.array(o3_rows)

def default_atm():
    h_ref = np.array([0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 70.0])
    t_ref = np.array([288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 219.65])
    h = np.arange(N_SHELLS) + 0.5
    t_sh = np.interp(h, h_ref, t_ref)
    n_air = np.zeros(N_SHELLS)
    p = 101325.0 * np.exp(-0.5 / 7.6)
    for m in range(N_SHELLS):
        if m > 0:
            hs = (8.31446 * 0.5 * (t_sh[m] + t_sh[m-1])) / (0.0289644 * 9.80665) / 1000.0
            p *= np.exp(-1.0 / hs)
        n_air[m] = (p / (K_B * t_sh[m])) * 1e-6
    base = 4.5e12 * np.exp(-0.5 * ((h - 22.0) / 6.2)**2) + 4.0e11 * np.exp(-h / 12.0)
    n_o3 = np.where(h > 50.0, base * np.exp(-(h - 50.0) / 3.8), base)
    return n_o3, n_air, t_sh

with nc.Dataset(GEO_NC) as gds, nc.Dataset(FWD_NC) as fds:
    n_events = len(gds.dimensions["event"])
    offsets = gds.variables["step_offset"][:]
    counts = gds.variables["step_count"][:]
    time_sec = gds.variables["time_sec"][:]
    r_s = gds.variables["r_s_tod_km"][:]
    r_sun = gds.variables["r_sun_tod_km"][:]
    phi_unatt = gds.variables["phi_unatt"][:]
    phi_atm = gds.variables["phi_atm"][:]
    slant = gds.variables["shell_slant_km"][:]

    f_hh_all = fds.variables["F_HH_Wm2"][:]
    f_hu_all = fds.variables["F_Hu_Wm2"][:]
    i_hh_all = fds.variables["I_ph_HH_A"][:]
    i_hu_all = fds.variables["I_ph_Hu_A"][:]



    # Compute instantaneous Sun incidence angle alpha(t)
    with nc.Dataset("tds01_occultations.nc") as _ds_ang:
        _rs   = np.asarray(_ds_ang.variables["r_s_tod_km"][:], dtype=float)
        _rsun = np.asarray(_ds_ang.variables["r_sun_tod_km"][:], dtype=float)
        _t    = np.asarray(_ds_ang.variables["time_sec"][:], dtype=float)
    _v = np.gradient(_rs, _t, axis=0)
    _v_norm = _v / np.maximum(np.linalg.norm(_v, axis=1, keepdims=True), 1e-12)
    _u_sun = _rsun - _rs
    _u_sun /= np.maximum(np.linalg.norm(_u_sun, axis=1, keepdims=True), 1e-12)
    alpha_all = np.degrees(np.arcsin(np.clip(np.sum(_u_sun * _v_norm, axis=1), -1.0, 1.0)))
    g_all = eval_g_alpha(alpha_all, mode="total")
    for ev in range(n_events):
        off = int(offsets[ev])
        cnt = int(counts[ev])
        n_o3, n_air, t_sh = default_atm()
        gp = f"{GEOS_DIR}/occ_{ev:04d}.json"
        if os.path.exists(gp):
            c = json.load(open(gp))
            a, pr, o3v, tk = c.get("alt_km", []), c.get("press_hpa", []), c.get("o3_vmr", []), c.get("temp_k", [])
            if len(a) >= 2 and len(pr) == len(a) and len(o3v) == len(a) and len(tk) == len(a):
                a, pr, o3v, tk = np.array(a), np.array(pr), np.array(o3v), np.array(tk)
                h = np.arange(N_SHELLS) + 0.5
                mask = (h >= a[0]) & (h <= a[-1])
                t_i = np.interp(h[mask], a, tk)
                p_i = np.exp(np.interp(h[mask], a, np.log(np.maximum(pr, 1e-12)))) * 100.0
                o_i = np.interp(h[mask], a, o3v)
                t_sh[mask] = t_i
                n_air[mask] = (p_i / (K_B * t_i)) * 1e-6
                n_o3[mask] = o_i * n_air[mask]

        # Precompute k_shell (70 x 41)
        k_shell = np.zeros((N_SHELLS, len(WL_SUB)))
        for m in range(N_SHELLS):
            tc = np.clip(t_sh[m], o3_temps[0], o3_temps[-1])
            idx = max(0, min(len(o3_temps) - 2, int(np.searchsorted(o3_temps, tc) - 1)))
            frac = (tc - o3_temps[idx]) / max(1e-9, o3_temps[idx+1] - o3_temps[idx])
            sig_o3 = (1.0 - frac) * o3_rows[idx] + frac * o3_rows[idx+1]
            k_shell[m] = n_o3[m] * sig_o3 + n_air[m] * sig_r

        t_ev = time_sec[off:off+cnt]
        t0 = float(t_ev[0])
        pu = phi_unatt[off:off+cnt]
        pa = phi_atm[off:off+cnt]
        inv_pa = np.where(pa > 1e-12, 1.0 / np.maximum(pa, 1e-12), 0.0)
        d_km = np.linalg.norm(r_sun[off:off+cnt] - r_s[off:off+cnt], axis=1)
        scale_d = (AU_KM / d_km) ** 2

        ds_cm = slant[off:off+cnt].reshape(cnt, N_SHELLS) * inv_pa[:, None] * 1e5
        tau = np.clip(np.asarray(ds_cm.filled(0.0) if hasattr(ds_cm, "filled") else ds_cm, dtype=np.float64) @ k_shell, 0.0, 500.0)
        e_spec = (scale_d[:, None] * E0_sub[None, :]) * (pu[:, None] + pa[:, None] * np.exp(-tau))
        e_toa = scale_d[:, None] * E0_sub[None, :]

        out = {
            "event_id": ev,
            "wl_nm": WL_SUB.tolist(),
            "t_elapsed": [round(float(x - t0), 3) for x in t_ev],
            "alpha_deg": [round(float(a), 3) for a in alpha_all[off:off+cnt]],
            "g_alpha": [round(float(g), 4) for g in g_all[off:off+cnt]],
            "I_HH_uA": [round(float(x * g * 1e6), 4) for x, g in zip(i_hh_all[off:off+cnt], g_all[off:off+cnt])],
            "I_Hu_uA": [round(float(x * g * 1e6), 4) for x, g in zip(i_hu_all[off:off+cnt], g_all[off:off+cnt])],
            "F_HH": [round(float(x), 3) for x in f_hh_all[off:off+cnt]],
            "F_Hu": [round(float(x), 3) for x in f_hu_all[off:off+cnt]],
            "E_toa": [round(float(x), 5) for x in e_toa[0]],
            "E_spec": [[round(float(v), 5) for v in row] for row in e_spec],
        }
        with open(f"{OUT_DIR}/fwd_{ev:04d}.json", "w") as out_f:
            json.dump(out, out_f, separators=(",", ":"))
        if ev % 100 == 0 or ev == n_events - 1:
            print(f"Exported forward web JSON {ev+1}/{n_events}")
print("Done! Forward web data saved to web_data/forward/")
