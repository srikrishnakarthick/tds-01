//! TDS-01 HH Payload — Chapter 3: 3D Voxel Nonlinear MAP Optimal Estimation
//!
//! Retrieves the effective 1D vertical ozone VMR profile x_m = ln(chi_O3,m)
//! on M = 70 uniform 1 km WGS-84 shells (0.5..69.5 km) using the
//! Levenberg-Marquardt damped Gauss-Newton method (Rodgers 2000, Eq. 5.36)
//! with an exact analytical 3D Jacobian K(x).

use anyhow::{bail, Context, Result};
use nalgebra::{DMatrix, DVector};
use netcdf::types::NcVariableType;
use rayon::prelude::*;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const M_SHELLS: usize = 70; // 0..70 km, 1 km shells (midpoints 0.5..69.5 km)
const N_WL: usize = 201; // 200..400 nm, 1 nm step
const A_DET_M2: f64 = 25.0e-6; // 25 mm^2 active area
const K_B: f64 = 1.380649e-23; // J/K
const KM_TO_CM: f64 = 1.0e5;
const AU_KM: f64 = 149_597_870.7;

// Default 6-event subset
const TARGET_EVENTS: [u32; 6] = [0, 95, 330, 331, 515, 596];

// Optimal Estimation hyperparameters (Rodgers 2000)
const SIGMA_A_FRAC: f64 = 0.80; // Prior fractional uncertainty in ln(chi_O3)
const CORR_LEN_KM: f64 = 4.0; // Markov vertical correlation length L_c (km)
const MEAS_REL_NOISE: f64 = 0.005; // 0.5% relative noise on I_HH, I_Hu
const MEAS_FLOOR_A: f64 = 1.0e-11; // Noise floor (A)
const MAX_ITER: usize = 15;
const CONV_D2_TOL: f64 = 0.5; // d_k^2 << M (M=70)
const GAMMA_INIT: f64 = 1.0e3;

// ---------------------------------------------------------------------------
// Spectral & Cross-Section Data
// ---------------------------------------------------------------------------
struct SpectralData {
    wl_nm: Vec<f64>,
    dw_nm: Vec<f64>, // Trapezoidal quadrature weights (nm)
    e0_1au: Vec<f64>, // W m^-2 nm^-1
    t_fs: Vec<f64>, // HH fused silica transmittance
    t_pyrex: Vec<f64>, // Hu Pyrex transmittance
    resp: Vec<f64>, // A W^-1
    sigma_r: Vec<f64>, // Rayleigh cross-section (cm^2 molecule^-1)
    o3_temps: Vec<f64>, // 11 temperatures: 193..293 K
    o3_xsec: Vec<Vec<f64>>, // [temp_idx][wl_idx] in cm^2 molecule^-1
}

fn rayleigh_sigma_cm2(wl_nm: f64) -> f64 {
    let wl_um = wl_nm * 1.0e-3;
    let inv2 = 1.0 / (wl_um * wl_um);
    let sq = wl_um * wl_um;
    let num = 1.0455996 - 341.29061 * inv2 - 0.90230850 * sq;
    let den = 1.0 + 0.0027059889 * inv2 - 85.968563 * sq;
    (num / den) * 1.0e-28
}

fn trapz_weights(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut w = vec![0.0; n];
    if n < 2 {
        return w;
    }
    w[0] = 0.5 * (x[1] - x[0]);
    for i in 1..(n - 1) {
        w[i] = 0.5 * (x[i + 1] - x[i - 1]);
    }
    w[n - 1] = 0.5 * (x[n - 1] - x[n - 2]);
    w
}

fn load_spectral_csv(path: &Path) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    let f = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let r = BufReader::new(f);
    let (mut wl, mut e0, mut tfs, mut tpy, mut rsp) = (vec![], vec![], vec![], vec![], vec![]);
    for (idx, line) in r.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || idx == 0 {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() < 5 {
            continue;
        }
        wl.push(cols[0].trim().parse::<f64>()?);
        e0.push(cols[1].trim().parse::<f64>()?);
        tfs.push(cols[2].trim().parse::<f64>()?);
        tpy.push(cols[3].trim().parse::<f64>()?);
        rsp.push(cols[4].trim().parse::<f64>()?);
    }
    if wl.len() != N_WL {
        bail!("Expected {} wavelengths in CSV, got {}", N_WL, wl.len());
    }
    Ok((wl, e0, tfs, tpy, rsp))
}

fn load_mpi_o3_table(path: &Path, target_wl: &[f64]) -> Result<Vec<f64>> {
    let f = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let r = BufReader::new(f);
    let mut xs_wl = Vec::new();
    let mut xs_val = Vec::new();
    for line in r.lines() {
        let l = line?;
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with(';') {
            continue;
        }
        let mut parts = l.split_whitespace();
        if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
            if let (Ok(w), Ok(v)) = (a.parse::<f64>(), b.parse::<f64>()) {
                xs_wl.push(w);
                xs_val.push(v.max(0.0));
            }
        }
    }
    // Linear interpolate onto 200..400 nm
    let mut out = vec![0.0; target_wl.len()];
    let mut j = 0usize;
    for (i, &w) in target_wl.iter().enumerate() {
        while j + 1 < xs_wl.len() && xs_wl[j + 1] < w {
            j += 1;
        }
        if j + 1 < xs_wl.len() && w >= xs_wl[0] {
            let t = ((w - xs_wl[j]) / (xs_wl[j + 1] - xs_wl[j])).clamp(0.0, 1.0);
            out[i] = xs_val[j] * (1.0 - t) + xs_val[j + 1] * t;
        } else if w < xs_wl[0] {
            out[i] = xs_val[0];
        } else {
            out[i] = *xs_val.last().unwrap_or(&0.0);
        }
    }
    Ok(out)
}

fn load_spectral_data() -> Result<SpectralData> {
    let (wl_nm, e0_1au, t_fs, t_pyrex, resp) =
        load_spectral_csv(Path::new("forward_data/spectral_inputs_200_400.csv"))?;
    let dw_nm = trapz_weights(&wl_nm);
    let sigma_r: Vec<f64> = wl_nm.iter().map(|&w| rayleigh_sigma_cm2(w)).collect();

    let o3_temps: Vec<f64> = (0..11).map(|i| 193.0 + 10.0 * i as f64).collect();
    let mut o3_xsec = Vec::with_capacity(o3_temps.len());
    for &t_k in &o3_temps {
        let fname = format!("forward_data/o3_xsec/O3_Serdyuchenko_2014_{:.0}K.dat", t_k);
        let fallback = format!("forward_data/o3_xsec/o3_{:.0}K.txt", t_k);
        let p = if Path::new(&fname).exists() {
            Path::new(&fname)
        } else {
            Path::new(&fallback)
        };
        o3_xsec.push(load_mpi_o3_table(p, &wl_nm)?);
    }

    Ok(SpectralData {
        wl_nm,
        dw_nm,
        e0_1au,
        t_fs,
        t_pyrex,
        resp,
        sigma_r,
        o3_temps,
        o3_xsec,
    })
}

impl SpectralData {
    #[inline]
    fn interp_sigma_o3(&self, temp_k: f64, wl_idx: usize) -> f64 {
        let t_clamped = temp_k.clamp(self.o3_temps[0], *self.o3_temps.last().unwrap());
        let pos = (t_clamped - self.o3_temps[0]) / 10.0;
        let i0 = (pos.floor() as usize).min(self.o3_temps.len() - 2);
        let frac = pos - i0 as f64;
        self.o3_xsec[i0][wl_idx] * (1.0 - frac) + self.o3_xsec[i0 + 1][wl_idx] * frac
    }
}

// ---------------------------------------------------------------------------
// GCF2 Binary Cache Loader (matching src/fetch_forward.rs)
// ---------------------------------------------------------------------------
struct Gcf2Grid {
    n_lat: usize,
    n_lon: usize,
    lat_map: Vec<usize>,
    lon_map: Vec<usize>,
    // Interpolated onto M_SHELLS (0.5..69.5 km): [y * n_lon * M + x * M + m]
    n_air_cm3: Vec<f32>,
    temp_k: Vec<f32>,
}

fn read_u32_le(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec_le(r: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn interp_column_to_shells(
    zl_m: &[f32],
    pl_pa: &[f32],
    t_k: &[f32],
    out_nair: &mut [f32],
    out_temp: &mut [f32],
) {
    let n_lev = zl_m.len();
    let mut order: Vec<usize> = (0..n_lev).collect();
    order.sort_by(|&a, &b| zl_m[a].partial_cmp(&zl_m[b]).unwrap_or(std::cmp::Ordering::Equal));

    for m in 0..M_SHELLS {
        let z_target = (m as f64 + 0.5) * 1000.0; // m
        let mut lo = 0usize;
        while lo + 1 < n_lev && (zl_m[order[lo + 1]] as f64) < z_target {
            lo += 1;
        }
        let hi = (lo + 1).min(n_lev - 1);
        let z0 = zl_m[order[lo]] as f64;
        let z1 = zl_m[order[hi]] as f64;
        let frac = if (z1 - z0).abs() > 1.0e-3 {
            ((z_target - z0) / (z1 - z0)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let p0 = (pl_pa[order[lo]] as f64).max(1.0e-4);
        let p1 = (pl_pa[order[hi]] as f64).max(1.0e-4);
        let p_interp = (p0.ln() * (1.0 - frac) + p1.ln() * frac).exp();

        let t0 = (t_k[order[lo]] as f64).clamp(150.0, 350.0);
        let t1 = (t_k[order[hi]] as f64).clamp(150.0, 350.0);
        let t_interp = t0 * (1.0 - frac) + t1 * frac;

        out_temp[m] = t_interp as f32;
        out_nair[m] = ((p_interp / (K_B * t_interp)) * 1.0e-6) as f32; // cm^-3
    }
}

fn load_gcf2_grid(event_id: u32) -> Result<Gcf2Grid> {
    let path = format!("forward_data/geos_cf_bin/occ_{:04}.bin", event_id);
    let mut f = BufReader::new(File::open(&path).with_context(|| format!("Opening {}", path))?);
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != b"GCF2" {
        bail!("Invalid GCF2 magic in {}", path);
    }
    let n_hr = read_u32_le(&mut f)? as usize;
    let n_lev = read_u32_le(&mut f)? as usize;
    let n_lat = read_u32_le(&mut f)? as usize;
    let n_lon = read_u32_le(&mut f)? as usize;
    let n_vox = n_hr
        .checked_mul(n_lev)
        .and_then(|v| v.checked_mul(n_lat))
        .and_then(|v| v.checked_mul(n_lon))
        .context("GCF2 dimension overflow")?;

    // Skip hours array (n_hr * u32)
    let mut hb = vec![0u8; n_hr * 4];
    f.read_exact(&mut hb)?;

    let lats = read_f32_vec_le(&mut f, n_lat)?;
    let lons = read_f32_vec_le(&mut f, n_lon)?;
    let _o3 = read_f32_vec_le(&mut f, n_vox)?;
    let temp = read_f32_vec_le(&mut f, n_vox)?;
    let pl = read_f32_vec_le(&mut f, n_vox)?;
    let zl = read_f32_vec_le(&mut f, n_vox)?;

    let mut lat_map = vec![0usize; 721];
    for gi in 0..721 {
        let g_lat = -90.0 + (gi as f64) * 0.25;
        let mut best_i = 0;
        let mut best_d = f64::INFINITY;
        for (i, &la) in lats.iter().enumerate() {
            let d = (la as f64 - g_lat).abs();
            if d < best_d { best_d = d; best_i = i; }
        }
        lat_map[gi] = best_i;
    }
    let mut lon_map = vec![0usize; 1440];
    for gi in 0..1440 {
        let g_lon = -180.0 + (gi as f64) * 0.25;
        let mut best_i = 0;
        let mut best_d = f64::INFINITY;
        for (i, &lo) in lons.iter().enumerate() {
            let mut d = (lo as f64 - g_lon).rem_euclid(360.0);
            if d > 180.0 { d = 360.0 - d; }
            if d < best_d { best_d = d; best_i = i; }
        }
        lon_map[gi] = best_i;
    }

    let mut n_air_cm3 = vec![0.0f32; n_lat * n_lon * M_SHELLS];
    let mut temp_k = vec![0.0f32; n_lat * n_lon * M_SHELLS];
    let mut col_zl = vec![0.0f32; n_lev];
    let mut col_pl = vec![0.0f32; n_lev];
    let mut col_t = vec![0.0f32; n_lev];

    for y in 0..n_lat {
        for x in 0..n_lon {
            for l in 0..n_lev {
                let idx = (l * n_lat + y) * n_lon + x; // hour 0
                col_zl[l] = zl[idx];
                col_pl[l] = pl[idx];
                col_t[l] = temp[idx];
            }
            let base = (y * n_lon + x) * M_SHELLS;
            interp_column_to_shells(
                &col_zl,
                &col_pl,
                &col_t,
                &mut n_air_cm3[base..base + M_SHELLS],
                &mut temp_k[base..base + M_SHELLS],
            );
        }
    }

    Ok(Gcf2Grid {
        n_lat,
        n_lon,
        lat_map,
        lon_map,
        n_air_cm3,
        temp_k,
    })
}

// ---------------------------------------------------------------------------
// Per-Ray Precomputed CSR Data
// ---------------------------------------------------------------------------
struct RaySeg {
    shell_idx: u8,
    n_air_cm3: f32,
    temp_k: f32,
    ds_cm: f32,
}

struct ActiveRay {
    weight: f64,
    segs: Vec<RaySeg>,
}

struct StepData {
    scale_d2: f64, // (1 AU / d(t))^2
    phi_unatt: f64,
    w_hh: Vec<f64>, // A_DET_M2 * e0 * resp * dw * t_fs
    w_hu: Vec<f64>, // A_DET_M2 * e0 * resp * dw * t_pyrex
    rays: Vec<ActiveRay>,
}

// ---------------------------------------------------------------------------
// Forward Operator F(x) and Exact Analytical 3D Jacobian K(x)
// ---------------------------------------------------------------------------
fn eval_forward_and_jacobian(
    x: &DVector<f64>,
    steps: &[StepData],
    spec: &SpectralData,
    need_jac: bool,
) -> (DVector<f64>, Option<DMatrix<f64>>) {
    use std::sync::Mutex;

    let n_t = steps.len();
    let y_hat = Mutex::new(DVector::zeros(2 * n_t));
    let jac = Mutex::new(if need_jac {
        Some(DMatrix::zeros(2 * n_t, M_SHELLS))
    } else {
        None
    });

    let chi_o3: Vec<f64> = (0..M_SHELLS).map(|m| x[m].exp()).collect();

    steps
        .par_iter()
        .enumerate()
        .for_each(|(j, st)| {
            let mut sum_hh = 0.0;
            let mut sum_hu = 0.0;
            let mut j_hh = if need_jac { vec![0.0; M_SHELLS] } else { vec![] };
            let mut j_hu = if need_jac { vec![0.0; M_SHELLS] } else { vec![] };

            for w in 0..N_WL {
                sum_hh += st.w_hh[w] * st.phi_unatt;
                sum_hu += st.w_hu[w] * st.phi_unatt;
            }

            let mut tau_w = vec![0.0; N_WL];
            let mut shell_k = if need_jac { vec![0.0; M_SHELLS * N_WL] } else { vec![] };

            for ray in &st.rays {
                tau_w.fill(0.0);
                if need_jac {
                    shell_k.fill(0.0);
                }

                for seg in &ray.segs {
                    let n_air = seg.n_air_cm3 as f64;
                    let ds = seg.ds_cm as f64;
                    let sh = seg.shell_idx as usize;
                    let chi_s = chi_o3[sh];
                    let base = sh * N_WL;
                    let t_clamped = (seg.temp_k as f64).clamp(spec.o3_temps[0], *spec.o3_temps.last().unwrap());
                    let pos = (t_clamped - spec.o3_temps[0]) / 10.0;
                    let i0 = (pos.floor() as usize).min(spec.o3_temps.len() - 2);
                    let frac = pos - i0 as f64;
                    let row0 = &spec.o3_xsec[i0];
                    let row1 = &spec.o3_xsec[i0 + 1];

                    for w in 0..N_WL {
                        let sig_o3 = row0[w] * (1.0 - frac) + row1[w] * frac;
                        let k_seg = n_air * sig_o3 * ds;
                        tau_w[w] += chi_s * k_seg + n_air * spec.sigma_r[w] * ds;
                        if need_jac {
                            shell_k[base + w] += k_seg;
                        }
                    }
                }

                for w in 0..N_WL {
                    let wt = ray.weight * (-tau_w[w]).exp();
                    let c_hh = st.w_hh[w] * wt;
                    let c_hu = st.w_hu[w] * wt;
                    sum_hh += c_hh;
                    sum_hu += c_hu;

                    if need_jac {
                        for m in 0..M_SHELLS {
                            let s_mw = shell_k[m * N_WL + w];
                            if s_mw > 0.0 {
                                let factor = -chi_o3[m] * s_mw;
                                j_hh[m] += c_hh * factor;
                                j_hu[m] += c_hu * factor;
                            }
                        }
                    }
                }
            }

            {
                let mut yh = y_hat.lock().unwrap();
                yh[j] = sum_hh;
                yh[n_t + j] = sum_hu;
            }
            if need_jac {
                let mut jm = jac.lock().unwrap();
                if let Some(ref mut k_mat) = *jm {
                    for m in 0..M_SHELLS {
                        k_mat[(j, m)] = j_hh[m];
                        k_mat[(n_t + j, m)] = j_hu[m];
                    }
                }
            }
        });

    let y_hat = y_hat.into_inner().unwrap();
    let jac = jac.into_inner().unwrap();
    (y_hat, jac)
}

// ---------------------------------------------------------------------------
// Prior Covariance S_a (Exponentially Correlated Markov Model)
// ---------------------------------------------------------------------------
fn build_prior_covariance() -> (DMatrix<f64>, DMatrix<f64>) {
    let mut sa = DMatrix::zeros(M_SHELLS, M_SHELLS);
    for m in 0..M_SHELLS {
        for n in 0..M_SHELLS {
            let dh = (m as f64 - n as f64).abs();
            sa[(m, n)] = SIGMA_A_FRAC * SIGMA_A_FRAC * (-dh / CORR_LEN_KM).exp();
        }
    }
    let sa_inv = sa
        .clone()
        .try_inverse()
        .expect("Markov S_a must be invertible");
    (sa, sa_inv)
}

fn eval_cost(
    y: &DVector<f64>,
    y_hat: &DVector<f64>,
    s_eps_inv_diag: &DVector<f64>,
    x: &DVector<f64>,
    x_a: &DVector<f64>,
    sa_inv: &DMatrix<f64>,
) -> f64 {
    let mut j_obs = 0.0;
    for i in 0..y.len() {
        let r = y[i] - y_hat[i];
        j_obs += r * r * s_eps_inv_diag[i];
    }
    let dx = x - x_a;
    let j_prior = (dx.transpose() * (sa_inv * &dx))[0];
    j_obs + j_prior
}

// ---------------------------------------------------------------------------
// JSON Output Schema
// ---------------------------------------------------------------------------
#[derive(Serialize)]
struct BackwardWebJson {
    event_id: u32,
    shell_mid_km: Vec<f64>,
    o3_vmr_prior: Vec<f64>,
    o3_vmr_retrieved: Vec<f64>,
    o3_vmr_truth: Vec<f64>,
    o3_nd_retrieved: Vec<f64>,
    o3_nd_truth: Vec<f64>,
    sigma_frac_1s: Vec<f64>,
    dfs: f64,
    cost_final: f64,
    iterations: usize,
    avg_kernel_diag: Vec<f64>,
    avg_kernel: Vec<Vec<f64>>,
    i_hh_meas_ua: Vec<f64>,
    i_hu_meas_ua: Vec<f64>,
    i_hh_fit_ua: Vec<f64>,
    i_hu_fit_ua: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Main Driver
// ---------------------------------------------------------------------------
fn main() -> Result<()> {
    println!("=== TDS-01 Chapter 3: 3D Voxel Backward Model (Optimal Estimation) ===");
    let spec = load_spectral_data()?;
    let (s_a, s_a_inv) = build_prior_covariance();

    let geo = netcdf::open("tds01_occultations_3d.nc")
        .context("Opening tds01_occultations_3d.nc")?;
    let fwd = netcdf::open("tds01_forward_model.nc")
        .context("Opening tds01_forward_model.nc")?;

    let geo_ev_ids: Vec<u32> = geo.variable("event_id").unwrap().get_values(..)?;
    let geo_step_off: Vec<u64> = geo.variable("step_offset").unwrap().get_values(..)?;
    let geo_step_cnt: Vec<u64> = geo.variable("step_count").unwrap().get_values(..)?;

    let fwd_ev_ids: Vec<u32> = fwd.variable("event_id").unwrap().get_values(..)?;
    let fwd_step_off: Vec<u64> = fwd.variable("step_offset").unwrap().get_values(..)?;
    let fwd_step_cnt: Vec<u64> = fwd.variable("step_count").unwrap().get_values(..)?;

    fs::create_dir_all("web_data/backward")?;

    // Output NetCDF4 file
    let mut nc_out = netcdf::create("tds01_backward_model.nc")?;
    nc_out.add_dimension("event", TARGET_EVENTS.len())?;
    nc_out.add_dimension("shell", M_SHELLS)?;
    nc_out.add_dimension("shell2", M_SHELLS)?;

    nc_out.add_variable::<u32>("event_id", &["event"])?;
    nc_out.add_variable::<f32>("dfs", &["event"])?;
    nc_out.add_variable::<f32>("cost_final", &["event"])?;
    nc_out.add_variable::<f32>("o3_vmr_retrieved", &["event", "shell"])?;
    nc_out.add_variable::<f32>("o3_vmr_truth", &["event", "shell"])?;
    nc_out.add_variable::<f32>("o3_nd_retrieved", &["event", "shell"])?;
    nc_out.add_variable::<f32>("sigma_frac_1s", &["event", "shell"])?;
    nc_out.add_variable::<f32>("averaging_kernel", &["event", "shell", "shell2"])?;
    let _ = NcVariableType::Float(netcdf::types::FloatType::F32);

    let shell_mid_km: Vec<f64> = (0..M_SHELLS).map(|m| m as f64 + 0.5).collect();

    for (out_idx, &target_ev) in TARGET_EVENTS.iter().enumerate() {
        let g_idx = geo_ev_ids
            .iter()
            .position(|&e| e == target_ev)
            .with_context(|| format!("Event {} not in tds01_occultations_3d.nc", target_ev))?;
        let f_idx = fwd_ev_ids
            .iter()
            .position(|&e| e == target_ev)
            .with_context(|| format!("Event {} not in tds01_forward_model.nc", target_ev))?;

        println!("\n--- Event #{:04} ---", target_ev);
        let gcf = load_gcf2_grid(target_ev)?;

        let s_off = geo_step_off[g_idx] as usize;
        let s_cnt = geo_step_cnt[g_idx] as usize;
        let f_off = fwd_step_off[f_idx] as usize;
        let f_cnt = fwd_step_cnt[f_idx] as usize;
        assert_eq!(s_cnt, f_cnt, "Step count mismatch between geo and fwd!");

        // Read measurements & truth profiles from forward model
        let i_hh_meas: Vec<f32> = fwd
            .variable("I_ph_HH_A")
            .unwrap()
            .get_values(f_off..(f_off + f_cnt))?;
        let i_hu_meas: Vec<f32> = fwd
            .variable("I_ph_Hu_A")
            .unwrap()
            .get_values(f_off..(f_off + f_cnt))?;
        let o3_vmr_truth: Vec<f32> = fwd
            .variable("o3_vmr_mean")
            .unwrap()
            .get_values([f_idx..(f_idx + 1), 0..M_SHELLS])?;
        let o3_nd_truth: Vec<f32> = fwd
            .variable("o3_nd_mean")
            .unwrap()
            .get_values([f_idx..(f_idx + 1), 0..M_SHELLS])?;

        // Read geometry CSR slices for this event
        let r_s: Vec<f64> = geo
            .variable("r_s_tod_km")
            .unwrap()
            .get_values([s_off..(s_off + s_cnt), 0..3])?;
        let r_sun: Vec<f64> = geo
            .variable("r_sun_tod_km")
            .unwrap()
            .get_values([s_off..(s_off + s_cnt), 0..3])?;
        let phi_unatt_v: Vec<f64> = geo
            .variable("phi_unatt")
            .unwrap()
            .get_values(s_off..(s_off + s_cnt))?;
        let ray_off_v: Vec<u64> = geo
            .variable("ray_offset")
            .unwrap()
            .get_values(s_off..(s_off + s_cnt))?;
        let ray_cnt_v: Vec<u64> = geo
            .variable("ray_count")
            .unwrap()
            .get_values(s_off..(s_off + s_cnt))?;

        let ray_w_var = geo.variable("ray_weight").unwrap();
        let seg_off_var = geo.variable("seg_offset").unwrap();
        let seg_cnt_var = geo.variable("seg_count").unwrap();
        let seg_lat_var = geo.variable("seg_lat_idx").unwrap();
        let seg_lon_var = geo.variable("seg_lon_idx").unwrap();
        let seg_sh_var = geo.variable("seg_shell_idx").unwrap();
        let seg_ds_var = geo.variable("seg_ds_km").unwrap();

        let mut steps = Vec::with_capacity(s_cnt);
        let mut n_air_num = vec![0.0; M_SHELLS];
        let mut n_air_den = vec![0.0; M_SHELLS];

        for j in 0..s_cnt {
            let dx = r_sun[3 * j] - r_s[3 * j];
            let dy = r_sun[3 * j + 1] - r_s[3 * j + 1];
            let dz = r_sun[3 * j + 2] - r_s[3 * j + 2];
            let d_km = (dx * dx + dy * dy + dz * dz).sqrt();
            let scale_d2 = (AU_KM / d_km).powi(2);

            let ro = ray_off_v[j] as usize;
            let rc = ray_cnt_v[j] as usize;
            let mut rays = Vec::with_capacity(rc);

            if rc > 0 {
                let weights: Vec<f32> = ray_w_var.get_values(ro..(ro + rc))?;
                let seg_offs: Vec<u64> = seg_off_var.get_values(ro..(ro + rc))?;
                let seg_cnts: Vec<u64> = seg_cnt_var.get_values(ro..(ro + rc))?;

                for q in 0..rc {
                    let so = seg_offs[q] as usize;
                    let sc = seg_cnts[q] as usize;
                    let mut segs = Vec::with_capacity(sc);
                    if sc > 0 {
                        let lats: Vec<u16> = seg_lat_var.get_values(so..(so + sc))?;
                        let lons: Vec<u16> = seg_lon_var.get_values(so..(so + sc))?;
                        let shs: Vec<u8> = seg_sh_var.get_values(so..(so + sc))?;
                        let dss: Vec<f32> = seg_ds_var.get_values(so..(so + sc))?;

                        for k in 0..sc {
                            let m = (shs[k] as usize).min(M_SHELLS - 1);
                            let ly = gcf.lat_map[(lats[k] as usize).min(720)];
                            let lx = gcf.lon_map[(lons[k] as usize).min(1439)];
                            let base = (ly * gcf.n_lon + lx) * M_SHELLS + m;
                            let n_air = gcf.n_air_cm3[base];
                            let temp = gcf.temp_k[base];
                            let ds_cm = (dss[k] as f64) * KM_TO_CM;

                            n_air_num[m] += (n_air as f64) * ds_cm * (weights[q] as f64);
                            n_air_den[m] += ds_cm * (weights[q] as f64);

                            segs.push(RaySeg {
                                shell_idx: m as u8,
                                n_air_cm3: n_air,
                                temp_k: temp,
                                ds_cm: ds_cm as f32,
                            });
                        }
                    }
                    rays.push(ActiveRay {
                        weight: weights[q] as f64,
                        segs,
                    });
                }
            }

            let mut w_hh = vec![0.0; N_WL];
            let mut w_hu = vec![0.0; N_WL];
            for w in 0..N_WL {
                let base = A_DET_M2 * spec.e0_1au[w] * scale_d2 * spec.resp[w] * spec.dw_nm[w];
                w_hh[w] = base * spec.t_fs[w];
                w_hu[w] = base * spec.t_pyrex[w];
            }
            steps.push(StepData {
                scale_d2,
                phi_unatt: phi_unatt_v[j],
                w_hh,
                w_hu,
                rays,
            });
        }

        let n_air_mean: Vec<f64> = (0..M_SHELLS)
            .map(|m| {
                if n_air_den[m] > 0.0 {
                    n_air_num[m] / n_air_den[m]
                } else {
                    0.0
                }
            })
            .collect();

        // Build measurement vector y and diagonal S_eps^-1
        let mut y = DVector::zeros(2 * s_cnt);
        let mut s_eps_inv_diag = DVector::zeros(2 * s_cnt);
        for j in 0..s_cnt {
            let hh = i_hh_meas[j] as f64;
            let hu = i_hu_meas[j] as f64;
            y[j] = hh;
            y[s_cnt + j] = hu;
            let sig_hh = (hh.abs() * MEAS_REL_NOISE).max(MEAS_FLOOR_A);
            let sig_hu = (hu.abs() * MEAS_REL_NOISE).max(MEAS_FLOOR_A);
            s_eps_inv_diag[j] = 1.0 / (sig_hh * sig_hh);
            s_eps_inv_diag[s_cnt + j] = 1.0 / (sig_hu * sig_hu);
        }

        // Climatological prior x_a (smooth Gaussian stratospheric peak at 32 km)
        let x_a = DVector::from_fn(M_SHELLS, |m, _| {
            let h = m as f64 + 0.5;
            let vmr = 5.0e-8 + 6.5e-6 * (-((h - 32.0) / 11.0).powi(2)).exp();
            vmr.ln()
        });

        let mut x = x_a.clone();
        let mut gamma = GAMMA_INIT;
        let (mut y_hat, mut k_opt) = eval_forward_and_jacobian(&x, &steps, &spec, true);
        let mut cost = eval_cost(&y, &y_hat, &s_eps_inv_diag, &x, &x_a, &s_a_inv);
        let mut iters = 0usize;

        println!("  iter  0: J = {:12.4}, gamma = {:.2e}", cost, gamma);

        for it in 1..=MAX_ITER {
            iters = it;
            let k_mat = k_opt.as_ref().unwrap();
            // Compute K^T S_eps^-1 K and K^T S_eps^-1 (y - y_hat)
            let mut kt_s_k = DMatrix::zeros(M_SHELLS, M_SHELLS);
            let mut kt_s_dy = DVector::zeros(M_SHELLS);
            let dy = &y - &y_hat;

            for i in 0..y.len() {
                let w = s_eps_inv_diag[i];
                let dy_w = dy[i] * w;
                for m in 0..M_SHELLS {
                    let kim = k_mat[(i, m)];
                    kt_s_dy[m] += kim * dy_w;
                    let kim_w = kim * w;
                    for n in m..M_SHELLS {
                        kt_s_k[(m, n)] += kim_w * k_mat[(i, n)];
                    }
                }
            }
            for m in 0..M_SHELLS {
                for n in 0..m {
                    kt_s_k[(m, n)] = kt_s_k[(n, m)];
                }
            }

            let lhs = &kt_s_k + &s_a_inv * (1.0 + gamma);
            let rhs = &kt_s_dy - &s_a_inv * (&x - &x_a);

            let dx = match lhs.lu().solve(&rhs) {
                Some(v) => v,
                None => {
                    gamma *= 10.0;
                    continue;
                }
            };

            let mut x_try = x.clone();
            for m in 0..M_SHELLS {
                let d = dx[m].clamp(-2.0, 2.0);
                x_try[m] = (x[m] + d).clamp(-25.0, -5.0);
            }
            let (y_try, _) = eval_forward_and_jacobian(&x_try, &steps, &spec, false);
            let cost_try = eval_cost(&y, &y_try, &s_eps_inv_diag, &x_try, &x_a, &s_a_inv);

            if cost_try < cost {
                // Convergence metric d_k^2 = dx^T S_hat^-1 dx
                let s_hat_inv = &kt_s_k + &s_a_inv;
                let d2 = (dx.transpose() * (&s_hat_inv * &dx))[0];

                x = x_try;
                cost = cost_try;
                gamma = (gamma * 0.25).max(1.0e-6);
                let (yf, kf) = eval_forward_and_jacobian(&x, &steps, &spec, true);
                y_hat = yf;
                k_opt = kf;

                println!(
                    "  iter {:2}: J = {:12.4}, d^2 = {:8.4}, gamma = {:.2e}",
                    it, cost, d2, gamma
                );
                if d2 < CONV_D2_TOL {
                    break;
                }
            } else {
                gamma *= 5.0;
                println!("  iter {:2}: reject (J_try={:.4}), gamma -> {:.2e}", it, cost_try, gamma);
                if gamma > 1.0e8 {
                    break;
                }
            }
        }

        // Final diagnostics: S_hat, A, DFS (Rodgers 2000, Ch. 3)
        let k_hat = k_opt.unwrap();
        let mut kt_s_k = DMatrix::zeros(M_SHELLS, M_SHELLS);
        for i in 0..y.len() {
            let w = s_eps_inv_diag[i];
            for m in 0..M_SHELLS {
                let kim_w = k_hat[(i, m)] * w;
                for n in 0..M_SHELLS {
                    kt_s_k[(m, n)] += kim_w * k_hat[(i, n)];
                }
            }
        }
        let s_hat = (&kt_s_k + &s_a_inv)
            .try_inverse()
            .unwrap_or_else(|| s_a.clone());
        let avg_k = &s_hat * &kt_s_k;
        let dfs: f64 = (0..M_SHELLS).map(|m| avg_k[(m, m)]).sum();
        let sigma_frac: Vec<f64> = (0..M_SHELLS).map(|m| s_hat[(m, m)].max(0.0).sqrt()).collect();
        let o3_vmr_ret: Vec<f64> = (0..M_SHELLS).map(|m| x[m].exp()).collect();
        let o3_nd_ret: Vec<f64> = (0..M_SHELLS)
            .map(|m| o3_vmr_ret[m] * n_air_mean[m])
            .collect();

        println!("  => Converged in {} iters | DFS = {:.3} | J = {:.4}", iters, dfs, cost);

        // Write NetCDF4 slice
        nc_out.variable_mut("event_id").unwrap().put_value(target_ev, out_idx)?;
        nc_out.variable_mut("dfs").unwrap().put_value(dfs as f32, out_idx)?;
        nc_out.variable_mut("cost_final").unwrap().put_value(cost as f32, out_idx)?;
        nc_out.variable_mut("o3_vmr_retrieved").unwrap().put_values(
            &o3_vmr_ret.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            [out_idx..(out_idx + 1), 0..M_SHELLS],
        )?;
        nc_out.variable_mut("o3_vmr_truth").unwrap().put_values(&o3_vmr_truth, [out_idx..(out_idx + 1), 0..M_SHELLS])?;
        nc_out.variable_mut("o3_nd_retrieved").unwrap().put_values(
            &o3_nd_ret.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            [out_idx..(out_idx + 1), 0..M_SHELLS],
        )?;
        nc_out.variable_mut("sigma_frac_1s").unwrap().put_values(
            &sigma_frac.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            [out_idx..(out_idx + 1), 0..M_SHELLS],
        )?;
        let avg_k_ref = &avg_k;
        let ak_flat: Vec<f32> = (0..M_SHELLS)
            .flat_map(|r| (0..M_SHELLS).map(move |c| avg_k_ref[(r, c)] as f32))
            .collect();
        nc_out.variable_mut("averaging_kernel").unwrap().put_values(&ak_flat, [out_idx..(out_idx + 1), 0..M_SHELLS, 0..M_SHELLS])?;

        // Write Web JSON
        let out_json = BackwardWebJson {
            event_id: target_ev,
            shell_mid_km: shell_mid_km.clone(),
            o3_vmr_prior: (0..M_SHELLS).map(|m| x_a[m].exp()).collect(),
            o3_vmr_retrieved: o3_vmr_ret,
            o3_vmr_truth: o3_vmr_truth.iter().map(|&v| v as f64).collect(),
            o3_nd_retrieved: o3_nd_ret,
            o3_nd_truth: o3_nd_truth.iter().map(|&v| v as f64).collect(),
            sigma_frac_1s: sigma_frac,
            dfs,
            cost_final: cost,
            iterations: iters,
            avg_kernel_diag: (0..M_SHELLS).map(|m| avg_k[(m, m)]).collect(),
            avg_kernel: (0..M_SHELLS)
                .map(|r| (0..M_SHELLS).map(|c| avg_k[(r, c)]).collect())
                .collect(),
            i_hh_meas_ua: (0..s_cnt).map(|j| y[j] * 1.0e6).collect(),
            i_hu_meas_ua: (0..s_cnt).map(|j| y[s_cnt + j] * 1.0e6).collect(),
            i_hh_fit_ua: (0..s_cnt).map(|j| y_hat[j] * 1.0e6).collect(),
            i_hu_fit_ua: (0..s_cnt).map(|j| y_hat[s_cnt + j] * 1.0e6).collect(),
        };
        let jp = format!("web_data/backward/bwd_{:04}.json", target_ev);
        let mut jf = File::create(&jp)?;
        jf.write_all(serde_json::to_string(&out_json)?.as_bytes())?;
    }

    println!("\nWrote tds01_backward_model.nc and web_data/backward/bwd_XXXX.json.");
    Ok(())
}
