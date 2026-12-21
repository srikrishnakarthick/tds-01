use anyhow::{bail, Context, Result};
use chrono::{DateTime, Duration, TimeZone, Timelike, Utc};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const GEO_NC: &str = "tds01_occultations_3d.nc";
const OUT_NC: &str = "tds01_forward_model.nc";
const SPEC_CSV: &str = "forward_data/spectral_inputs_200_400.csv";
const O3_DIR: &str = "forward_data/o3_xsec";
const GEOS_DIR: &str = "forward_data/geos_cf_bin";
const MAGIC: &[u8; 4] = b"GCF2";

const K_B: f64 = 1.380649e-23;      // J / K
const AU_KM: f64 = 1.495978707e8;   // km
const A_DET_M2: f64 = 25.0e-6;      // 25 mm^2 -> m^2
const G_ALPHA: f64 = 1.0;           // Normal-incidence baseline
const N_WL: usize = 201;            // 200..400 nm at 1 nm step
const N_WL_5NM: usize = 41;         // 200..400 nm at 5 nm step
const N_SHELLS: usize = 70;
const GEOS_NLAT: usize = 721;
const GEOS_NLON: usize = 1440;

struct GeosGrid {
    hours: Vec<u32>,
    n_lev: usize,
    n_lat: usize,
    n_lon: usize,
    lats: Vec<f32>,
    lons: Vec<f32>,
    o3: Vec<f32>,
    t: Vec<f32>,
    pl: Vec<f32>,
    zl: Vec<f32>,
    lat_map: Vec<usize>, // global 0..720 -> local iy
    lon_map: Vec<usize>, // global 0..1439 -> local ix
}

impl GeosGrid {
    fn load(path: &str) -> std::result::Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open: {}", e))?;
        let file_len = f.metadata().map(|m| m.len()).unwrap_or(0);
        let mut hdr = [0u8; 20];
        f.read_exact(&mut hdr).map_err(|e| format!("hdr: {}", e))?;
        if &hdr[0..4] != MAGIC {
            return Err(format!("bad magic {:?}", &hdr[0..4]));
        }
        let n_hr = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let n_lev = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let n_lat = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let n_lon = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;

        let n_vox = n_hr
            .checked_mul(n_lev)
            .and_then(|v| v.checked_mul(n_lat))
            .and_then(|v| v.checked_mul(n_lon))
            .ok_or_else(|| "dim overflow".to_string())?;
        let expected_len = 20u64 + ((n_hr + n_lat + n_lon) as u64) * 4 + (n_vox as u64) * 16;
        if file_len != expected_len {
            return Err(format!("size mismatch got={} expected={}", file_len, expected_len));
        }

        let mut hb = vec![0u8; n_hr * 4];
        f.read_exact(&mut hb).map_err(|e| format!("hours: {}", e))?;
        let hours: Vec<u32> = hb.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();

        let read_f32_vec = |file: &mut File, n: usize, label: &str| -> std::result::Result<Vec<f32>, String> {
            let mut buf = vec![0u8; n * 4];
            file.read_exact(&mut buf).map_err(|e| format!("{}: {}", label, e))?;
            Ok(buf.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
        };

        let lats = read_f32_vec(&mut f, n_lat, "lats")?;
        let lons = read_f32_vec(&mut f, n_lon, "lons")?;
        let o3 = read_f32_vec(&mut f, n_vox, "o3")?;
        let t = read_f32_vec(&mut f, n_vox, "t")?;
        let pl = read_f32_vec(&mut f, n_vox, "pl")?;
        let zl = read_f32_vec(&mut f, n_vox, "zl")?;

        // Precompute O(1) global GEOS-CF index -> local cropped GCF2 index maps
        let mut lat_map = vec![0usize; GEOS_NLAT];
        for gi in 0..GEOS_NLAT {
            let g_lat = -90.0 + (gi as f64) * 0.25;
            let mut best_i = 0;
            let mut best_d = f64::INFINITY;
            for (i, &la) in lats.iter().enumerate() {
                let d = (la as f64 - g_lat).abs();
                if d < best_d { best_d = d; best_i = i; }
            }
            lat_map[gi] = best_i;
        }
        let mut lon_map = vec![0usize; GEOS_NLON];
        for gi in 0..GEOS_NLON {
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

        Ok(Self { hours, n_lev, n_lat, n_lon, lats, lons, o3, t, pl, zl, lat_map, lon_map })
    }

    #[inline]
    fn idx(&self, ih: usize, lev: usize, iy: usize, ix: usize) -> usize {
        ((ih * self.n_lev + lev) * self.n_lat + iy) * self.n_lon + ix
    }

    fn build_shell_tables(
        &self,
        fb_o3: &[f64; N_SHELLS],
        fb_air: &[f64; N_SHELLS],
        fb_t: &[f64; N_SHELLS],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n_hr = self.hours.len();
        let total = n_hr * self.n_lat * self.n_lon * N_SHELLS;
        let mut s_o3 = vec![0.0_f32; total];
        let mut s_air = vec![0.0_f32; total];
        let mut s_t = vec![0.0_f32; total];
        let mut rows: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(self.n_lev);

        for ih in 0..n_hr {
            for iy in 0..self.n_lat {
                for ix in 0..self.n_lon {
                    rows.clear();
                    for lev in 0..self.n_lev {
                        let k = self.idx(ih, lev, iy, ix);
                        let z_km = (self.zl[k] as f64) * 0.001;
                        let p_pa = self.pl[k] as f64;
                        let t_k = self.t[k] as f64;
                        let o3_vmr = self.o3[k] as f64;
                        if z_km.is_finite() && p_pa > 0.0 && t_k > 100.0 && o3_vmr.is_finite() && o3_vmr >= 0.0 {
                            rows.push((z_km, p_pa, o3_vmr, t_k));
                        }
                    }
                    let base = ((ih * self.n_lat + iy) * self.n_lon + ix) * N_SHELLS;
                    if rows.len() < 2 {
                        for m in 0..N_SHELLS {
                            s_o3[base + m] = fb_o3[m] as f32;
                            s_air[base + m] = fb_air[m] as f32;
                            s_t[base + m] = fb_t[m] as f32;
                        }
                        continue;
                    }
                    rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    let n = rows.len();
                    for m in 0..N_SHELLS {
                        let h = m as f64 + 0.5;
                        if h < rows[0].0 || h > rows[n - 1].0 {
                            s_o3[base + m] = fb_o3[m] as f32;
                            s_air[base + m] = fb_air[m] as f32;
                            s_t[base + m] = fb_t[m] as f32;
                            continue;
                        }
                        let i = rows.partition_point(|r| r.0 < h).saturating_sub(1).min(n - 2);
                        let f = ((h - rows[i].0) / (rows[i + 1].0 - rows[i].0).max(1e-9)).clamp(0.0, 1.0);
                        let t_val = (1.0 - f) * rows[i].3 + f * rows[i + 1].3;
                        let p_pa = ((1.0 - f) * rows[i].1.ln() + f * rows[i + 1].1.ln()).exp();
                        let o3_vmr = (1.0 - f) * rows[i].2 + f * rows[i + 1].2;
                        let n_air = (p_pa / (K_B * t_val)) * 1.0e-6;
                        s_t[base + m] = t_val as f32;
                        s_air[base + m] = n_air as f32;
                        s_o3[base + m] = (o3_vmr * n_air) as f32;
                    }
                }
            }
        }
        (s_o3, s_air, s_t)
    }
}

fn load_spectral_csv(path: &str) -> Result<([f64; N_WL], [f64; N_WL], [f64; N_WL], [f64; N_WL], [f64; N_WL])> {
    let reader = BufReader::new(File::open(path).with_context(|| format!("Missing {}", path))?);
    let mut wl = [0.0; N_WL];
    let mut e0 = [0.0; N_WL];
    let mut t_fs = [0.0; N_WL];
    let mut t_px = [0.0; N_WL];
    let mut r_sic = [0.0; N_WL];
    let mut count = 0usize;
    for (i, line) in reader.lines().skip(1).enumerate() {
        let l = line?;
        if l.trim().is_empty() { continue; }
        if i >= N_WL { bail!("{} has more than {} rows", path, N_WL); }
        let p: Vec<f64> = l.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if p.len() < 5 { bail!("Malformed row {} in {}", i + 2, path); }
        wl[i] = p[0]; e0[i] = p[1]; t_fs[i] = p[2]; t_px[i] = p[3]; r_sic[i] = p[4];
        count += 1;
    }
    if count != N_WL { bail!("{} has {} rows, expected {}", path, count, N_WL); }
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
        if !Path::new(&path).exists() { continue; }
        if let Ok(file) = File::open(&path) {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for line in BufReader::new(file).lines().flatten() {
                let s = line.trim();
                if s.is_empty() || s.starts_with('#') { continue; }
                let p: Vec<f64> = s.split_whitespace().filter_map(|t| t.parse().ok()).collect();
                if p.len() >= 2 { x.push(p[0]); y.push(p[1]); }
            }
            if x.len() > 10 {
                let mut row = [0.0; N_WL];
                for (i, &w) in wl_grid.iter().enumerate() {
                    if w <= x[0] { row[i] = y[0]; }
                    else if w >= *x.last().unwrap() { row[i] = *y.last().unwrap(); }
                    else {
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
        let mut row = [0.0; N_WL];
        for (i, &w) in wl_grid.iter().enumerate() {
            row[i] = 1.1e-17 * (-0.5 * ((w - 255.0) / 22.0).powi(2)).exp()
                + 1.0e-21 * (-(w - 310.0) / 14.0).exp();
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
fn trapz(wl: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..(y.len() - 1) {
        s += 0.5 * (y[i] + y[i + 1]) * (wl[i + 1] - wl[i]).max(0.0);
    }
    s
}

struct EventOut {
    f_hh: Vec<f32>,
    f_hu: Vec<f32>,
    i_hh: Vec<f32>,
    i_hu: Vec<f32>,
    e_spec_5nm: Vec<f32>,
    e_toa_5nm: [f32; N_WL_5NM],
    o3_vmr_mean: [f32; N_SHELLS],
    o3_vmr_max_dev: [f32; N_SHELLS],
    o3_nd_mean: [f32; N_SHELLS],
    o3_nd_max_dev: [f32; N_SHELLS],
}

fn main() -> Result<()> {
    let (wl, e0_1au, t_fs, t_px, r_sic) = load_spectral_csv(SPEC_CSV)?;
    let (o3_temps, o3_rows) = load_o3_table(&wl);
    let mut sig_r = [0.0; N_WL];
    for i in 0..N_WL { sig_r[i] = rayleigh_sigma(wl[i]); }

    let ds = netcdf::open(GEO_NC).with_context(|| format!("Cannot open {}", GEO_NC))?;
    let n_events = ds.dimension("event").unwrap().len();
    let n_steps = ds.dimension("step").unwrap().len();
    let event_ids: Vec<u32> = ds.variable("event_id").unwrap().get_values(..)?;
    let offsets: Vec<u64> = ds.variable("step_offset").unwrap().get_values(..)?;
    let counts: Vec<u64> = ds.variable("step_count").unwrap().get_values(..)?;
    let time_sec: Vec<f64> = ds.variable("time_sec").unwrap().get_values(..)?;
    let r_s_all: Vec<f64> = ds.variable("r_s_tod_km").unwrap().get_values(..)?;
    let r_sun_all: Vec<f64> = ds.variable("r_sun_tod_km").unwrap().get_values(..)?;
    let phi_unatt: Vec<f64> = ds.variable("phi_unatt").unwrap().get_values(..)?;
    let ray_off: Vec<u64> = ds.variable("ray_offset").unwrap().get_values(..)?;
    let ray_cnt: Vec<u64> = ds.variable("ray_count").unwrap().get_values(..)?;
    let v_ray_w = ds.variable("ray_weight").unwrap();
    let v_seg_off = ds.variable("seg_offset").unwrap();
    let v_seg_cnt = ds.variable("seg_count").unwrap();
    let v_seg_lat = ds.variable("seg_lat_idx").unwrap();
    let v_seg_lon = ds.variable("seg_lon_idx").unwrap();
    let v_seg_sh = ds.variable("seg_shell_idx").unwrap();
    let v_seg_ds = ds.variable("seg_ds_km").unwrap();

    let (fb_o3, fb_air, fb_t) = default_atm_profile();
    let epoch: DateTime<Utc> = Utc.with_ymd_and_hms(2027, 1, 15, 10, 31, 0).unwrap();

    let n_threads = std::thread::available_parallelism().map(|n| n.get().min(4)).unwrap_or(2);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(n_threads).build()?;
    let fallback_events = AtomicUsize::new(0);

    println!(
        "Running 3D CSR voxel forward model across {} events ({} steps) on {} threads...",
        n_events, n_steps, n_threads
    );

    let mut per_event: Vec<EventOut> = Vec::with_capacity(n_events);
    const STEP_CHUNK: usize = 64;

    for ev in 0..n_events {
        let ev_id = event_ids[ev] as usize;
        let off = offsets[ev] as usize;
        let cnt = counts[ev] as usize;
        let path = format!("{}/occ_{:04}.bin", GEOS_DIR, ev_id);
        let grid_tables = match GeosGrid::load(&path) {
            Ok(g) => {
                let tables = g.build_shell_tables(&fb_o3, &fb_air, &fb_t);
                Some((g, tables))
            }
            Err(e) => {
                fallback_events.fetch_add(1, Ordering::Relaxed);
                eprintln!("[WARN] event #{:04} fallback ({}): {}", ev_id, path, e);
                None
            }
        };

        let mut f_hh = vec![0.0_f32; cnt];
        let mut f_hu = vec![0.0_f32; cnt];
        let mut i_hh = vec![0.0_f32; cnt];
        let mut i_hu = vec![0.0_f32; cnt];
        let mut e_spec_5nm = vec![0.0_f32; cnt * N_WL_5NM];
        let mut e_toa_5nm = [0.0_f32; N_WL_5NM];

        let mut sum_wt = [0.0_f64; N_SHELLS];
        let mut sum_vmr = [0.0_f64; N_SHELLS];
        let mut sum_nd = [0.0_f64; N_SHELLS];
        let mut min_vmr = [f64::INFINITY; N_SHELLS];
        let mut max_vmr = [f64::NEG_INFINITY; N_SHELLS];
        let mut min_nd = [f64::INFINITY; N_SHELLS];
        let mut max_nd = [f64::NEG_INFINITY; N_SHELLS];

        for c0 in (0..cnt).step_by(STEP_CHUNK) {
            let c1 = (c0 + STEP_CHUNK).min(cnt);
            let mut r_min = u64::MAX;
            let mut r_max = 0u64;
            for j in c0..c1 {
                let g = off + j;
                if ray_cnt[g] > 0 {
                    r_min = r_min.min(ray_off[g]);
                    r_max = r_max.max(ray_off[g] + ray_cnt[g]);
                }
            }
            let (ray_w, seg_off, seg_cnt, seg_lat, seg_lon, seg_sh, seg_ds, s_base): (Vec<f32>, Vec<u64>, Vec<u64>, Vec<u16>, Vec<u16>, Vec<u8>, Vec<f32>, usize) = if r_min < r_max {
                let rr = (r_min as usize)..(r_max as usize);
                let rw: Vec<f32> = v_ray_w.get_values(rr.clone())?;
                let so: Vec<u64> = v_seg_off.get_values(rr.clone())?;
                let sc: Vec<u64> = v_seg_cnt.get_values(rr)?;
                let mut s_min = u64::MAX;
                let mut s_max = 0u64;
                for (&o, &c) in so.iter().zip(sc.iter()) {
                    if c > 0 { s_min = s_min.min(o); s_max = s_max.max(o + c); }
                }
                if s_min < s_max {
                    let sr = (s_min as usize)..(s_max as usize);
                    (
                        rw, so, sc,
                        v_seg_lat.get_values(sr.clone())?,
                        v_seg_lon.get_values(sr.clone())?,
                        v_seg_sh.get_values(sr.clone())?,
                        v_seg_ds.get_values(sr)?,
                        s_min as usize,
                    )
                } else {
                    (rw, so, sc, Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0)
                }
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0)
            };
            let r_base = if r_min < r_max { r_min as usize } else { 0 };

            let chunk_res: Vec<_> = pool.install(|| {
                (c0..c1).into_par_iter().map(|j| {
                    let g = off + j;
                    let pu = phi_unatt[g];
                    let dt = epoch + Duration::milliseconds((time_sec[g] * 1000.0) as i64);
                    let hr = dt.hour() as u32;
                    let ih = grid_tables.as_ref().and_then(|(gg, _)| gg.hours.iter().position(|&h| h == hr)).unwrap_or(0);

                    let mut trans_sum = [0.0_f64; N_WL];
                    let mut tau_q = [0.0_f64; N_WL];
                    let mut e_spec = [0.0_f64; N_WL];
                    let mut hh_int = [0.0_f64; N_WL];
                    let mut hu_int = [0.0_f64; N_WL];
                    let mut c_wt = [0.0_f64; N_SHELLS];
                    let mut c_vmr = [0.0_f64; N_SHELLS];
                    let mut c_nd = [0.0_f64; N_SHELLS];
                    let mut c_min_v = [f64::INFINITY; N_SHELLS];
                    let mut c_max_v = [f64::NEG_INFINITY; N_SHELLS];
                    let mut c_min_n = [f64::INFINITY; N_SHELLS];
                    let mut c_max_n = [f64::NEG_INFINITY; N_SHELLS];

                    let rc = ray_cnt[g] as usize;
                    if rc > 0 {
                        let r0 = (ray_off[g] as usize) - r_base;
                        for rq in r0..(r0 + rc) {
                            let wq = ray_w[rq] as f64;
                            let sc = seg_cnt[rq] as usize;
                            tau_q.fill(0.0);
                            if sc > 0 {
                                let s0 = (seg_off[rq] as usize) - s_base;
                                for sk in s0..(s0 + sc) {
                                    let sh = (seg_sh[sk] as usize).min(N_SHELLS - 1);
                                    let ds_km = seg_ds[sk] as f64;
                                    let ds_cm = ds_km * 1.0e5;
                                    let (no3, nair, tk) = if let Some((ref gg, (ref so3, ref sair, ref st))) = grid_tables {
                                        let iy = gg.lat_map[(seg_lat[sk] as usize).min(GEOS_NLAT - 1)];
                                        let ix = gg.lon_map[(seg_lon[sk] as usize).min(GEOS_NLON - 1)];
                                        let b = ((ih * gg.n_lat + iy) * gg.n_lon + ix) * N_SHELLS + sh;
                                        (so3[b] as f64, sair[b] as f64, st[b] as f64)
                                    } else {
                                        (fb_o3[sh], fb_air[sh], fb_t[sh])
                                    };
                                    let wt = wq * ds_km;
                                    let vmr = if nair > 0.0 { no3 / nair } else { 0.0 };
                                    c_wt[sh] += wt;
                                    c_vmr[sh] += wt * vmr;
                                    c_nd[sh] += wt * no3;
                                    if vmr < c_min_v[sh] { c_min_v[sh] = vmr; }
                                    if vmr > c_max_v[sh] { c_max_v[sh] = vmr; }
                                    if no3 < c_min_n[sh] { c_min_n[sh] = no3; }
                                    if no3 > c_max_n[sh] { c_max_n[sh] = no3; }

                                    let tc = tk.clamp(o3_temps[0], *o3_temps.last().unwrap());
                                    let tidx = o3_temps.partition_point(|&v| v < tc).saturating_sub(1).min(o3_temps.len().saturating_sub(2));
                                    let tfrac = if o3_temps.len() > 1 { (tc - o3_temps[tidx]) / (o3_temps[tidx + 1] - o3_temps[tidx]).max(1e-9) } else { 0.0 };
                                    let row0 = &o3_rows[tidx];
                                    let row1 = &o3_rows[(tidx + 1).min(o3_rows.len() - 1)];
                                    let c0t = 1.0 - tfrac;
                                    for w in 0..N_WL {
                                        tau_q[w] += ds_cm * (no3 * (c0t * row0[w] + tfrac * row1[w]) + nair * sig_r[w]);
                                    }
                                }
                            }
                            for w in 0..N_WL {
                                trans_sum[w] += wq * (-tau_q[w].min(500.0)).exp();
                            }
                        }
                    }

                    let dx = r_sun_all[3 * g] - r_s_all[3 * g];
                    let dy = r_sun_all[3 * g + 1] - r_s_all[3 * g + 1];
                    let dz = r_sun_all[3 * g + 2] - r_s_all[3 * g + 2];
                    let scale_d = (AU_KM / (dx * dx + dy * dy + dz * dz).sqrt()).powi(2);
                    for w in 0..N_WL {
                        let e_val = (e0_1au[w] * scale_d) * (pu + trans_sum[w]);
                        e_spec[w] = e_val;
                        hh_int[w] = e_val * t_fs[w] * r_sic[w];
                        hu_int[w] = e_val * t_px[w] * r_sic[w];
                    }
                    let mut es5 = [0.0_f32; N_WL_5NM];
                    for k in 0..N_WL_5NM { es5[k] = e_spec[k * 5] as f32; }
                    (
                        j,
                        trapz(&wl[0..=170], &e_spec[0..=170]) as f32,
                        trapz(&wl[100..=170], &e_spec[100..=170]) as f32,
                        (A_DET_M2 * G_ALPHA * trapz(&wl, &hh_int)) as f32,
                        (A_DET_M2 * G_ALPHA * trapz(&wl, &hu_int)) as f32,
                        es5,
                        scale_d,
                        c_wt, c_vmr, c_nd, c_min_v, c_max_v, c_min_n, c_max_n,
                    )
                }).collect()
            });

            for (j, fhh_v, fhu_v, ihh_v, ihu_v, es5, scale_d, c_wt, c_vmr, c_nd, c_min_v, c_max_v, c_min_n, c_max_n) in chunk_res {
                f_hh[j] = fhh_v; f_hu[j] = fhu_v; i_hh[j] = ihh_v; i_hu[j] = ihu_v;
                e_spec_5nm[j * N_WL_5NM..(j + 1) * N_WL_5NM].copy_from_slice(&es5);
                if j == 0 {
                    for k in 0..N_WL_5NM { e_toa_5nm[k] = (e0_1au[k * 5] * scale_d) as f32; }
                }
                for m in 0..N_SHELLS {
                    sum_wt[m] += c_wt[m]; sum_vmr[m] += c_vmr[m]; sum_nd[m] += c_nd[m];
                    if c_min_v[m] < min_vmr[m] { min_vmr[m] = c_min_v[m]; }
                    if c_max_v[m] > max_vmr[m] { max_vmr[m] = c_max_v[m]; }
                    if c_min_n[m] < min_nd[m] { min_nd[m] = c_min_n[m]; }
                    if c_max_n[m] > max_nd[m] { max_nd[m] = c_max_n[m]; }
                }
            }
        }

        let mut o3_vmr_mean = [0.0_f32; N_SHELLS];
        let mut o3_vmr_max_dev = [0.0_f32; N_SHELLS];
        let mut o3_nd_mean = [0.0_f32; N_SHELLS];
        let mut o3_nd_max_dev = [0.0_f32; N_SHELLS];
        for m in 0..N_SHELLS {
            if sum_wt[m] > 0.0 {
                let vm = sum_vmr[m] / sum_wt[m];
                let nm = sum_nd[m] / sum_wt[m];
                o3_vmr_mean[m] = vm as f32;
                o3_vmr_max_dev[m] = (max_vmr[m] - vm).abs().max((vm - min_vmr[m]).abs()) as f32;
                o3_nd_mean[m] = nm as f32;
                o3_nd_max_dev[m] = (max_nd[m] - nm).abs().max((nm - min_nd[m]).abs()) as f32;
            }
        }
        println!("   Finished 3D forward event #{:04} ({} steps)", ev_id, cnt);
        per_event.push(EventOut { f_hh, f_hu, i_hh, i_hu, e_spec_5nm, e_toa_5nm, o3_vmr_mean, o3_vmr_max_dev, o3_nd_mean, o3_nd_max_dev });
    }

    let mut out = netcdf::create(OUT_NC)?;
    out.add_attribute("title", "TDS-01 HH/Hu 3D Voxel Forward Model (GEOS-CF v2 v72)")?;
    out.add_dimension("event", n_events)?;
    out.add_dimension("step", n_steps)?;
    out.add_dimension("shell", N_SHELLS)?;
    out.add_dimension("wl_5nm", N_WL_5NM)?;

    out.add_variable::<u32>("event_id", &["event"])?.put_values(&event_ids, ..)?;
    out.add_variable::<u64>("step_offset", &["event"])?.put_values(&offsets, ..)?;
    out.add_variable::<u64>("step_count", &["event"])?.put_values(&counts, ..)?;

    let mut all_fhh = Vec::with_capacity(n_steps);
    let mut all_fhu = Vec::with_capacity(n_steps);
    let mut all_ihh = Vec::with_capacity(n_steps);
    let mut all_ihu = Vec::with_capacity(n_steps);
    let mut all_espec = Vec::with_capacity(n_steps * N_WL_5NM);
    let mut all_etoa = Vec::with_capacity(n_events * N_WL_5NM);
    let mut all_vmr = Vec::with_capacity(n_events * N_SHELLS);
    let mut all_vmr_dev = Vec::with_capacity(n_events * N_SHELLS);
    let mut all_nd = Vec::with_capacity(n_events * N_SHELLS);
    let mut all_nd_dev = Vec::with_capacity(n_events * N_SHELLS);

    for ev_o in &per_event {
        all_fhh.extend_from_slice(&ev_o.f_hh);
        all_fhu.extend_from_slice(&ev_o.f_hu);
        all_ihh.extend_from_slice(&ev_o.i_hh);
        all_ihu.extend_from_slice(&ev_o.i_hu);
        all_espec.extend_from_slice(&ev_o.e_spec_5nm);
        all_etoa.extend_from_slice(&ev_o.e_toa_5nm);
        all_vmr.extend_from_slice(&ev_o.o3_vmr_mean);
        all_vmr_dev.extend_from_slice(&ev_o.o3_vmr_max_dev);
        all_nd.extend_from_slice(&ev_o.o3_nd_mean);
        all_nd_dev.extend_from_slice(&ev_o.o3_nd_max_dev);
    }

    out.add_variable::<f32>("F_HH_Wm2", &["step"])?.put_values(&all_fhh, ..)?;
    out.add_variable::<f32>("F_Hu_Wm2", &["step"])?.put_values(&all_fhu, ..)?;
    out.add_variable::<f32>("I_ph_HH_A", &["step"])?.put_values(&all_ihh, ..)?;
    out.add_variable::<f32>("I_ph_Hu_A", &["step"])?.put_values(&all_ihu, ..)?;
    out.add_variable::<f32>("E_spec_5nm", &["step", "wl_5nm"])?.put_values(&all_espec, ..)?;
    out.add_variable::<f32>("E_toa_5nm", &["event", "wl_5nm"])?.put_values(&all_etoa, ..)?;
    out.add_variable::<f32>("o3_vmr_mean", &["event", "shell"])?.put_values(&all_vmr, ..)?;
    out.add_variable::<f32>("o3_vmr_max_dev", &["event", "shell"])?.put_values(&all_vmr_dev, ..)?;
    out.add_variable::<f32>("o3_nd_mean", &["event", "shell"])?.put_values(&all_nd, ..)?;
    out.add_variable::<f32>("o3_nd_max_dev", &["event", "shell"])?.put_values(&all_nd_dev, ..)?;

    println!("Done! Wrote 3D voxel forward model to {} (fallbacks={}).", OUT_NC, fallback_events.load(Ordering::Relaxed));
    Ok(())
}
