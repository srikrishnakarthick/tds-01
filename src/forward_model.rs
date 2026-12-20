use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::f64::consts::E;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

const GEO_NC: &str = "tds01_occultations.nc";
const OUT_NC: &str = "tds01_forward_model.nc";
const SPEC_CSV: &str = "forward_data/spectral_inputs_200_400.csv";
const O3_DIR: &str = "forward_data/o3_xsec";
const GEOS_DIR: &str = "forward_data/geos_cf";

const K_B: f64 = 1.380649e-23;      // J / K
const AU_KM: f64 = 1.495978707e8;   // km
const A_DET_M2: f64 = 25.0e-6;      // 25 mm^2 -> m^2
const G_ALPHA: f64 = 1.0;           // Normal-incidence baseline
const N_WL: usize = 201;            // 200..400 nm at 1 nm step
const N_SHELLS: usize = 70;

#[derive(Deserialize)]
struct GeosEventCache {
    #[serde(default)]
    alt_km: Vec<f64>,
    #[serde(default)]
    press_hpa: Vec<f64>,
    o3_vmr: Vec<f64>,
    temp_k: Vec<f64>,
}

fn load_spectral_csv(path: &str) -> Result<([f64; N_WL], [f64; N_WL], [f64; N_WL], [f64; N_WL], [f64; N_WL])> {
    let reader = BufReader::new(File::open(path).with_context(|| format!("Missing {}", path))?);
    let mut wl = [0.0; N_WL];
    let mut e0 = [0.0; N_WL];
    let mut t_fs = [0.0; N_WL];
    let mut t_px = [0.0; N_WL];
    let mut r_sic = [0.0; N_WL];

    for (i, line) in reader.lines().skip(1).take(N_WL).enumerate() {
        let l = line?;
        let p: Vec<f64> = l.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if p.len() >= 5 {
            wl[i] = p[0];
            e0[i] = p[1];
            t_fs[i] = p[2];
            t_px[i] = p[3];
            r_sic[i] = p[4];
        }
    }
    Ok((wl, e0, t_fs, t_px, r_sic))
}

fn rayleigh_sigma(wl_nm: f64) -> f64 {
    let lam = wl_nm / 1000.0;
    let num = 1.0455996 - 341.29061 / (lam * lam) - 0.90230850 * (lam * lam);
    let den = 1.0 + 0.0027059889 / (lam * lam) - 85.968563 * (lam * lam);
    (num / den) * 1.0e-28
}

fn load_o3_table(wl_grid: &[f64; N_WL]) -> (Vec<f64>, Vec<[f64; N_WL]>) {
    let mut temps = Vec::new();
    let mut rows = Vec::new();
    for temp in [193, 203, 213, 223, 233, 243, 253, 263, 273, 283, 293] {
        let path = format!("{}/o3_{}K.txt", O3_DIR, temp);
        if !Path::new(&path).exists() {
            continue;
        }
        if let Ok(file) = File::open(&path) {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for line in BufReader::new(file).lines().flatten() {
                let s = line.trim();
                if s.is_empty() || s.starts_with('#') {
                    continue;
                }
                let p: Vec<f64> = s.split_whitespace().filter_map(|t| t.parse().ok()).collect();
                if p.len() >= 2 {
                    x.push(p[0]);
                    y.push(p[1]);
                }
            }
            if x.len() > 10 {
                let mut row = [0.0; N_WL];
                for (i, &w) in wl_grid.iter().enumerate() {
                    if w <= x[0] {
                        row[i] = y[0];
                    } else if w >= *x.last().unwrap() {
                        row[i] = *y.last().unwrap();
                    } else {
                        let idx = x.partition_point(|&v| v < w).saturating_sub(1);
                        let frac = (w - x[idx]) / (x[idx + 1] - x[idx]).max(1e-12);
                        row[i] = (1.0 - frac) * y[idx] + frac * y[idx + 1];
                    }
                }
                temps.push(temp as f64);
                rows.push(row);
            }
        }
    }
    if temps.is_empty() {
        eprintln!("[WARN] No MPI-Mainz files in {}; using analytic Hartley-Huggins curve.", O3_DIR);
        let mut row = [0.0; N_WL];
        for (i, &w) in wl_grid.iter().enumerate() {
            row[i] = 1.1e-17 * E.powf(-0.5 * ((w - 255.0) / 22.0).powi(2))
                + 1.0e-21 * E.powf(-(w - 310.0) / 14.0);
        }
        temps.push(250.0);
        rows.push(row);
    }
    (temps, rows)
}

fn default_atm_profile() -> ([f64; N_SHELLS], [f64; N_SHELLS], [f64; N_SHELLS]) {
    let h_ref = [0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 70.0];
    let t_ref = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 219.65];
    let mut n_o3 = [0.0; N_SHELLS];
    let mut n_air = [0.0; N_SHELLS];
    let mut t_sh = [0.0; N_SHELLS];
    let mut p_prev = 101325.0 * (-0.5_f64 / 7.6).exp();
    for m in 0..N_SHELLS {
        let h = m as f64 + 0.5;
        let idx = h_ref.partition_point(|&v| v < h).saturating_sub(1).min(h_ref.len() - 2);
        let f = (h - h_ref[idx]) / (h_ref[idx + 1] - h_ref[idx]);
        t_sh[m] = (1.0 - f) * t_ref[idx] + f * t_ref[idx + 1];
        if m > 0 {
            let h_scale_km = (8.31446 * 0.5 * (t_sh[m] + t_sh[m - 1])) / (0.0289644 * 9.80665) / 1000.0;
            p_prev *= (-1.0 / h_scale_km).exp();
        }
        n_air[m] = (p_prev / (K_B * t_sh[m])) * 1.0e-6;
        let base = 4.5e12 * (-0.5 * ((h - 22.0) / 6.2).powi(2)).exp() + 4.0e11 * (-h / 12.0).exp();
        n_o3[m] = if h > 50.0 { base * (-(h - 50.0) / 3.8).exp() } else { base };
    }
    (n_o3, n_air, t_sh)
}

#[inline]
fn trapz(y: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..(y.len() - 1) {
        s += 0.5 * (y[i] + y[i + 1]);
    }
    s
}

fn main() -> Result<()> {
    let (wl, e0_1au, t_fs, t_px, r_sic) = load_spectral_csv(SPEC_CSV)?;
    let (o3_temps, o3_rows) = load_o3_table(&wl);
    let mut sig_r = [0.0; N_WL];
    for i in 0..N_WL {
        sig_r[i] = rayleigh_sigma(wl[i]);
    }

    let ds = netcdf::open(GEO_NC).with_context(|| format!("Cannot open {}", GEO_NC))?;
    let n_events = ds.dimension("event").unwrap().len();
    let n_steps = ds.dimension("step").unwrap().len();
    let offsets: Vec<u64> = ds.variable("step_offset").unwrap().get_values(..)?;
    let counts: Vec<u64> = ds.variable("step_count").unwrap().get_values(..)?;
    let r_s_all: Vec<f64> = ds.variable("r_s_tod_km").unwrap().get_values(..)?;
    let r_sun_all: Vec<f64> = ds.variable("r_sun_tod_km").unwrap().get_values(..)?;
    let phi_unatt: Vec<f64> = ds.variable("phi_unatt").unwrap().get_values(..)?;
    let phi_atm: Vec<f64> = ds.variable("phi_atm").unwrap().get_values(..)?;
    let slant_all: Vec<f32> = ds.variable("shell_slant_km").unwrap().get_values(..)?;

    println!(
        "Running forward model across {} events ({} steps) on {} threads...",
        n_events, n_steps, rayon::current_num_threads()
    );

    let per_event: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_events)
        .into_par_iter()
        .map(|ev| {
            let off = offsets[ev] as usize;
            let cnt = counts[ev] as usize;
            // Start with analytic Chapman + US Standard as fallback
            let (mut n_o3, mut n_air, mut t_sh) = default_atm_profile();

            // Interpolate live GEOS-CF v2 (v72) profile onto 1-km shells (0.5..69.5 km)
            let cache_path = format!("{}/occ_{:04}.json", GEOS_DIR, ev);
            if let Ok(txt) = fs::read_to_string(&cache_path) {
                if let Ok(c) = serde_json::from_str::<GeosEventCache>(&txt) {
                    let n = c.alt_km.len();
                    if n >= 2
                        && c.press_hpa.len() == n
                        && c.o3_vmr.len() == n
                        && c.temp_k.len() == n
                    {
                        for m in 0..N_SHELLS {
                            let h = m as f64 + 0.5;
                            if h < c.alt_km[0] || h > c.alt_km[n - 1] {
                                continue; // keep Chapman/US-Std fallback outside v72 bounds
                            }
                            let idx = c.alt_km.partition_point(|&v| v < h).saturating_sub(1).min(n - 2);
                            let h0 = c.alt_km[idx];
                            let h1 = c.alt_km[idx + 1];
                            let f = ((h - h0) / (h1 - h0).max(1e-9)).clamp(0.0, 1.0);

                            let t0 = c.temp_k[idx];
                            let t1 = c.temp_k[idx + 1];
                            let p0 = c.press_hpa[idx];
                            let p1 = c.press_hpa[idx + 1];
                            let o0 = c.o3_vmr[idx];
                            let o1 = c.o3_vmr[idx + 1];

                            if t0 > 100.0 && t1 > 100.0 && p0 > 0.0 && p1 > 0.0 && o0 >= 0.0 && o1 >= 0.0 {
                                let t_val = (1.0 - f) * t0 + f * t1;
                                // Log-linear interpolation for pressure (exponential with height)
                                let p_hpa = ((1.0 - f) * p0.ln() + f * p1.ln()).exp();
                                let p_pa = p_hpa * 100.0;
                                let o3_vmr = (1.0 - f) * o0 + f * o1;

                                t_sh[m] = t_val;
                                n_air[m] = (p_pa / (K_B * t_val)) * 1.0e-6; // cm^-3
                                n_o3[m] = o3_vmr * n_air[m];                 // cm^-3
                            }
                        }
                    }
                }
            }

            // Precompute per-shell extinction coefficient k_m(lambda) [cm^-1]
            let mut k_shell = vec![[0.0; N_WL]; N_SHELLS];
            for m in 0..N_SHELLS {
                let tc = t_sh[m].clamp(o3_temps[0], *o3_temps.last().unwrap());
                let idx = o3_temps.partition_point(|&v| v < tc).saturating_sub(1).min(o3_temps.len().saturating_sub(2));
                let frac = if o3_temps.len() > 1 {
                    (tc - o3_temps[idx]) / (o3_temps[idx + 1] - o3_temps[idx]).max(1e-9)
                } else {
                    0.0
                };
                for w in 0..N_WL {
                    let sig_o3 = if o3_temps.len() > 1 {
                        (1.0 - frac) * o3_rows[idx][w] + frac * o3_rows[idx + 1][w]
                    } else {
                        o3_rows[0][w]
                    };
                    k_shell[m][w] = n_o3[m] * sig_o3 + n_air[m] * sig_r[w];
                }
            }

            let mut f_hh = vec![0.0_f32; cnt];
            let mut f_hu = vec![0.0_f32; cnt];
            let mut i_hh = vec![0.0_f32; cnt];
            let mut i_hu = vec![0.0_f32; cnt];
            let mut e_spec = [0.0; N_WL];
            let mut hh_integrand = [0.0; N_WL];
            let mut hu_integrand = [0.0; N_WL];

            for j in 0..cnt {
                let g = off + j;
                let dx = r_sun_all[3 * g] - r_s_all[3 * g];
                let dy = r_sun_all[3 * g + 1] - r_s_all[3 * g + 1];
                let dz = r_sun_all[3 * g + 2] - r_s_all[3 * g + 2];
                let d_km = (dx * dx + dy * dy + dz * dz).sqrt();
                let scale_d = (AU_KM / d_km).powi(2);

                let pu = phi_unatt[g];
                let pa = phi_atm[g];
                let inv_pa = if pa > 1e-12 { 1.0 / pa } else { 0.0 };

                for w in 0..N_WL {
                    let mut tau = 0.0;
                    if pa > 1e-12 {
                        for m in 0..N_SHELLS {
                            let ds_cm = (slant_all[g * N_SHELLS + m] as f64) * inv_pa * 1.0e5;
                            tau += ds_cm * k_shell[m][w];
                        }
                    }
                    let e_val = (e0_1au[w] * scale_d) * (pu + pa * (-tau.min(500.0)).exp());
                    e_spec[w] = e_val;
                    hh_integrand[w] = e_val * t_fs[w] * r_sic[w];
                    hu_integrand[w] = e_val * t_px[w] * r_sic[w];
                }

                // Band-integrated irradiance: HH = 200..370 nm (idx 0..=170), Hu = 300..370 nm (idx 100..=170)
                f_hh[j] = trapz(&e_spec[0..=170]) as f32;
                f_hu[j] = trapz(&e_spec[100..=170]) as f32;
                i_hh[j] = (A_DET_M2 * G_ALPHA * trapz(&hh_integrand)) as f32;
                i_hu[j] = (A_DET_M2 * G_ALPHA * trapz(&hu_integrand)) as f32;
            }
            (f_hh, f_hu, i_hh, i_hu)
        })
        .collect();

    let mut out = netcdf::create(OUT_NC)?;
    out.add_attribute("title", "TDS-01 HH/Hu Forward Model Output (GEOS-CF v2 v72)")?;
    out.add_attribute("detector_area_m2", A_DET_M2)?;
    out.add_dimension("event", n_events)?;
    out.add_dimension("step", n_steps)?;
    out.add_variable::<u64>("step_offset", &["event"])?.put_values(&offsets, ..)?;
    out.add_variable::<u64>("step_count", &["event"])?.put_values(&counts, ..)?;

    let mut all_fhh = Vec::with_capacity(n_steps);
    let mut all_fhu = Vec::with_capacity(n_steps);
    let mut all_ihh = Vec::with_capacity(n_steps);
    let mut all_ihu = Vec::with_capacity(n_steps);
    for (fh, fu, ih, iu) in &per_event {
        all_fhh.extend_from_slice(fh);
        all_fhu.extend_from_slice(fu);
        all_ihh.extend_from_slice(ih);
        all_ihu.extend_from_slice(iu);
    }

    out.add_variable::<f32>("F_HH_Wm2", &["step"])?.put_values(&all_fhh, ..)?;
    out.add_variable::<f32>("F_Hu_Wm2", &["step"])?.put_values(&all_fhu, ..)?;
    out.add_variable::<f32>("I_ph_HH_A", &["step"])?.put_values(&all_ihh, ..)?;
    out.add_variable::<f32>("I_ph_Hu_A", &["step"])?.put_values(&all_ihu, ..)?;

    let (ev0_fh, ev0_fu, ev0_ih, ev0_iu) = &per_event[0];
    let max_fhh = ev0_fh.iter().cloned().fold(0.0_f32, f32::max);
    let max_fhu = ev0_fu.iter().cloned().fold(0.0_f32, f32::max);
    let max_ihh = ev0_ih.iter().cloned().fold(0.0_f32, f32::max) * 1e6;
    let max_ihu = ev0_iu.iter().cloned().fold(0.0_f32, f32::max) * 1e6;
    println!(
        "Done! Wrote {}. Event #0000 peaks: F_HH={:.2} W/m^2, F_Hu={:.2} W/m^2, I_HH={:.2} uA, I_Hu={:.2} uA",
        OUT_NC, max_fhh, max_fhu, max_ihh, max_ihu
    );
    Ok(())
}
