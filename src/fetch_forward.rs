use anyhow::{Context, Result};
use chrono::{DateTime, Datelike, Duration, TimeZone, Timelike, Utc};
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration as StdDuration;

const GEO_NC: &str = "tds01_occultations.nc";
const O3_DIR: &str = "forward_data/o3_xsec";
const GEOS_DIR: &str = "forward_data/geos_cf";
const PROXY_YEAR: i32 = 2026;
const N_LEV: usize = 72;

const MPI_BASE: &str = "https://www.uv-vis-spectral-atlas-mainz.org/uvvis_data/cross_sections/Ozone/";
const MPI_TEMPS_K: [i32; 11] = [193, 203, 213, 223, 233, 243, 253, 263, 273, 283, 293];

const GEOS_BASE: &str = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/v2/ana";
const CHM_DS: &str = "chm_inst_1hr_glo_L1440x721_v72";
const MET_DS: &str = "met_inst_1hr_glo_L1440x721_v72";

#[derive(Serialize, Deserialize, Debug)]
struct GeosEventCache {
    event_id: usize,
    proxy_utc: String,
    lat_idx_range: [usize; 2],
    lon_idx_range: [usize; 2],
    n_grid_points: usize,
    alt_km: Vec<f64>,
    press_hpa: Vec<f64>,
    o3_vmr: Vec<f64>,
    temp_k: Vec<f64>,
    source: String,
}

fn fetch_mpi_mainz_o3(client: &Client) -> Result<()> {
    fs::create_dir_all(O3_DIR)?;
    let pb = ProgressBar::new(MPI_TEMPS_K.len() as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "1. MPI-Mainz O3 [{bar:30.cyan/blue}] {pos}/{len} ({eta} left) {msg}",
        )?
        .progress_chars("#>-"),
    );

    let ok_count = AtomicUsize::new(0);
    let fail_count = AtomicUsize::new(0);
    MPI_TEMPS_K.par_iter().for_each(|&temp| {
        let out_path = format!("{}/o3_{}K.txt", O3_DIR, temp);
        if Path::new(&out_path).exists() && fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0) > 10_000 {
            ok_count.fetch_add(1, Ordering::Relaxed);
            pb.set_message(format!("ok={} fail={}", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
            pb.inc(1);
            return;
        }
        let fname = format!("O3_Serdyuchenko(2014)_{}K_213-1100nm(2013%20version).txt", temp);
        let url = format!("{}{}", MPI_BASE, fname);
        let mut ok = false;
        if let Ok(resp) = client.get(&url).send() {
            if resp.status().is_success() {
                if let Ok(bytes) = resp.bytes() {
                    if bytes.len() > 10_000 && fs::write(&out_path, &bytes).is_ok() {
                        ok = true;
                    }
                }
            }
        }
        if ok { ok_count.fetch_add(1, Ordering::Relaxed); } else { fail_count.fetch_add(1, Ordering::Relaxed); }
        pb.set_message(format!("ok={} fail={}", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
        pb.inc(1);
    });
    pb.finish_with_message(format!("done (ok={} fail={})", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
    Ok(())
}

#[inline]
fn lat_to_idx(lat_deg: f64) -> usize {
    (((lat_deg + 90.0) / 0.25).round() as isize).clamp(0, 720) as usize
}

#[inline]
fn lon_to_idx(lon_deg: f64) -> usize {
    let wrapped = (lon_deg + 180.0).rem_euclid(360.0);
    ((wrapped / 0.25).round() as isize).clamp(0, 1439) as usize
}

fn fetch_opendap_ascii(
    client: &Client,
    url: &str,
    var: &str,
    t_idx: usize,
    lat0: usize,
    lat_step: usize,
    lat1: usize,
    lon0: usize,
    lon_step: usize,
    lon1: usize,
) -> Result<Vec<f64>, String> {
    let req_url = format!(
        "{}.ascii?{}[{}][0:{}][{}:{}:{}][{}:{}:{}]",
        url, var, t_idx, N_LEV - 1, lat0, lat_step, lat1, lon0, lon_step, lon1
    );
    let mut last_err = String::from("unknown error");
    for attempt in 0..6 {
        if attempt > 0 {
            thread::sleep(StdDuration::from_secs(3 * attempt as u64));
        }
        let resp = match client.get(&req_url).send() {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => { last_err = format!("HTTP {}", r.status()); continue; }
            Err(e) => { last_err = format!("{}", e); continue; }
        };
        let body = match resp.text() {
            Ok(b) => b,
            Err(e) => { last_err = format!("read error: {}", e); continue; }
        };
        if body.contains("Error {") {
            last_err = "OPeNDAP server Error".to_string();
            continue;
        }
        let mut vals = Vec::new();
        let mut in_data = false;
        for line in body.lines() {
            let s = line.trim();
            if s.is_empty() { continue; }
            if s.starts_with(var) && s.contains('[') {
                in_data = true;
                if let Some((_, rest)) = s.split_once(',') {
                    for tok in rest.split(',') {
                        if let Ok(v) = tok.trim().parse::<f64>() {
                            vals.push(if v.is_finite() && v.abs() < 1e14 { v } else { f64::NAN });
                        }
                    }
                }
                continue;
            }
            if in_data {
                if s.starts_with("time") || s.starts_with("lev") || s.starts_with("lat") || s.starts_with("lon") {
                    break;
                }
                for tok in s.split(',') {
                    let t = tok.trim();
                    if t.starts_with('[') { continue; }
                    if let Ok(v) = t.parse::<f64>() {
                        vals.push(if v.is_finite() && v.abs() < 1e14 { v } else { f64::NAN });
                    }
                }
            }
        }
        if !vals.is_empty() {
            return Ok(vals);
        }
        last_err = "parsed 0 values".to_string();
    }
    Err(last_err)
}

fn avg_profile(raw: &[f64], lats: &[usize], n_lon: usize, scale: f64) -> Vec<f64> {
    let n_pts = lats.len() * n_lon;
    let slice = &raw[raw.len() - N_LEV * n_pts..];
    let mut prof = vec![f64::NAN; N_LEV];
    for lev in 0..N_LEV {
        let (mut sum, mut w_sum) = (0.0, 0.0);
        for (iy, &la_idx) in lats.iter().enumerate() {
            let lat_rad = (-90.0 + (la_idx as f64) * 0.25).to_radians();
            let w = lat_rad.cos().max(0.01);
            for ix in 0..n_lon {
                let v = slice[lev * n_pts + iy * n_lon + ix];
                if v.is_finite() {
                    sum += w * v;
                    w_sum += w;
                }
            }
        }
        if w_sum > 0.0 {
            prof[lev] = (sum / w_sum) * scale;
        }
    }
    prof
}

fn main() -> Result<()> {
    let client = Client::builder().timeout(StdDuration::from_secs(90)).build()?;
    fetch_mpi_mainz_o3(&client)?;
    fs::create_dir_all(GEOS_DIR)?;

    let file = netcdf::open(GEO_NC).with_context(|| format!("Cannot open {}", GEO_NC))?;
    let n_events = file.dimension("event").unwrap().len();
    let offsets: Vec<u64> = file.variable("step_offset").unwrap().get_values(..)?;
    let counts: Vec<u64> = file.variable("step_count").unwrap().get_values(..)?;
    let time_sec: Vec<f64> = file.variable("time_sec").unwrap().get_values(..)?;
    let phi_atm: Vec<f64> = file.variable("phi_atm").unwrap().get_values(..)?;
    let c_lat: Vec<f64> = file.variable("centroid_lat_deg").unwrap().get_values(..)?;
    let c_lon: Vec<f64> = file.variable("centroid_lon_deg").unwrap().get_values(..)?;

    let epoch: DateTime<Utc> = Utc.with_ymd_and_hms(2027, 1, 15, 10, 31, 0).unwrap();

    let event_jobs: Vec<(usize, String, usize, usize, usize, usize, usize)> = (0..n_events)
        .map(|ev| {
            let off = offsets[ev] as usize;
            let cnt = counts[ev] as usize;
            let (mut lat_min, mut lat_max, mut lon_min, mut lon_max) =
                (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            let mut lons = Vec::new();
            for j in off..(off + cnt) {
                if phi_atm[j] > 0.0 {
                    lat_min = lat_min.min(c_lat[j]);
                    lat_max = lat_max.max(c_lat[j]);
                    lon_min = lon_min.min(c_lon[j]);
                    lon_max = lon_max.max(c_lon[j]);
                    lons.push(c_lon[j]);
                }
            }
            if !lat_min.is_finite() {
                lat_min = c_lat[off]; lat_max = c_lat[off];
                lon_min = c_lon[off]; lon_max = c_lon[off];
            }
            if lon_max - lon_min > 180.0 && !lons.is_empty() {
                let (mut ss, mut sc) = (0.0, 0.0);
                for &lo in &lons { let r = lo.to_radians(); ss += r.sin(); sc += r.cos(); }
                let mean_lon = ss.atan2(sc).to_degrees();
                lon_min = (mean_lon - 2.0).max(-180.0);
                lon_max = (mean_lon + 2.0).min(180.0);
            }
            let la0 = lat_to_idx((lat_min - 1.0).max(-90.0));
            let la1 = lat_to_idx((lat_max + 1.0).min(90.0));
            let lo0 = lon_to_idx(lon_min - 1.0);
            let lo1 = lon_to_idx(lon_max + 1.0);
            let (lo0, lo1) = if lo0 <= lo1 { (lo0, lo1) } else { (lo1, lo0) };

            let t_mid = time_sec[off + cnt / 2];
            let dt = epoch + Duration::milliseconds((t_mid * 1000.0) as i64);
            let proxy_str = format!("{:04}-{:02}-{:02}T{:02}:00:00Z", PROXY_YEAR, dt.month(), dt.day(), dt.hour());
            (ev, proxy_str, dt.hour() as usize, la0, la1, lo0, lo1)
        })
        .collect();

    let pb = ProgressBar::new(n_events as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "2. GEOS-CF v2 (v72) [{bar:28.green/black}] {pos}/{len} ({elapsed_precise} | ETA {eta}) {msg}",
        )?
        .progress_chars("#>-"),
    );

    let ok_count = AtomicUsize::new(0);
    let fail_count = AtomicUsize::new(0);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    pool.install(|| {
        event_jobs.par_iter().for_each(|(ev, proxy_str, hour, la0, la1, lo0, lo1)| {
            let out_path = format!("{}/occ_{:04}.json", GEOS_DIR, ev);
            if Path::new(&out_path).exists() {
                if let Ok(txt) = fs::read_to_string(&out_path) {
                    if txt.contains("GEOS-CF v2 v72") {
                        ok_count.fetch_add(1, Ordering::Relaxed);
                        pb.set_message(format!("ok={} fail={}", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
                        pb.inc(1);
                        return;
                    }
                }
            }
            let chm_url = format!("{}/{}", GEOS_BASE, CHM_DS);
            let met_url = format!("{}/{}", GEOS_BASE, MET_DS);

            // Stride large boxes so each axis stays compact (~<= 10 points for v72)
            let la_step = ((la1 - la0) / 8).max(1);
            let lo_step = ((lo1 - lo0) / 10).max(1);
            let lats: Vec<usize> = (*la0..=*la1).step_by(la_step).collect();
            let lons: Vec<usize> = (*lo0..=*lo1).step_by(lo_step).collect();
            let n_pts = lats.len() * lons.len();
            let need = N_LEV * n_pts;

            let o3_r = fetch_opendap_ascii(&client, &chm_url, "o3", *hour, *la0, la_step, *la1, *lo0, lo_step, *lo1);
            thread::sleep(StdDuration::from_millis(250));
            let t_r  = fetch_opendap_ascii(&client, &met_url, "t",  *hour, *la0, la_step, *la1, *lo0, lo_step, *lo1);
            thread::sleep(StdDuration::from_millis(250));
            let pl_r = fetch_opendap_ascii(&client, &met_url, "pl", *hour, *la0, la_step, *la1, *lo0, lo_step, *lo1);
            thread::sleep(StdDuration::from_millis(250));
            let zl_r = fetch_opendap_ascii(&client, &met_url, "zl", *hour, *la0, la_step, *la1, *lo0, lo_step, *lo1);

            let (alt_km, press_hpa, o3_vmr, temp_k, src) = match (o3_r, t_r, pl_r, zl_r) {
                (Ok(o3_raw), Ok(t_raw), Ok(pl_raw), Ok(zl_raw))
                    if o3_raw.len() >= need && t_raw.len() >= need && pl_raw.len() >= need && zl_raw.len() >= need =>
                {
                    let o3_p = avg_profile(&o3_raw, &lats, lons.len(), 1.0);
                    let t_p  = avg_profile(&t_raw,  &lats, lons.len(), 1.0);
                    let pl_p = avg_profile(&pl_raw, &lats, lons.len(), 0.01);  // Pa -> hPa
                    let zl_p = avg_profile(&zl_raw, &lats, lons.len(), 0.001); // m  -> km

                    // Sort ascending by altitude (surface -> top of atmosphere)
                    let mut rows: Vec<(f64, f64, f64, f64)> = (0..N_LEV)
                        .filter_map(|k| {
                            if zl_p[k].is_finite() && pl_p[k].is_finite() && o3_p[k].is_finite() && t_p[k].is_finite() {
                                Some((zl_p[k], pl_p[k], o3_p[k], t_p[k]))
                            } else {
                                None
                            }
                        })
                        .collect();
                    rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

                    ok_count.fetch_add(1, Ordering::Relaxed);
                    let label = if la_step > 1 || lo_step > 1 {
                        "GEOS-CF v2 v72 (2026 proxy, strided)"
                    } else {
                        "GEOS-CF v2 v72 (2026 proxy)"
                    };
                    (
                        rows.iter().map(|r| r.0).collect(),
                        rows.iter().map(|r| r.1).collect(),
                        rows.iter().map(|r| r.2).collect(),
                        rows.iter().map(|r| r.3).collect(),
                        label.to_string(),
                    )
                }
                (o3_r, t_r, pl_r, zl_r) => {
                    let f = fail_count.fetch_add(1, Ordering::Relaxed) + 1;
                    if f <= 10 {
                        pb.println(format!(
                            "   [FAIL #{:04}] o3={} t={} pl={} zl={}",
                            ev,
                            o3_r.as_ref().map(|v| format!("{}/{}", v.len(), need)).unwrap_or_else(|e| e.clone()),
                            t_r.as_ref().map(|v| format!("{}/{}", v.len(), need)).unwrap_or_else(|e| e.clone()),
                            pl_r.as_ref().map(|v| format!("{}/{}", v.len(), need)).unwrap_or_else(|e| e.clone()),
                            zl_r.as_ref().map(|v| format!("{}/{}", v.len(), need)).unwrap_or_else(|e| e.clone()),
                        ));
                    }
                    (vec![], vec![], vec![], vec![], "unavailable".to_string())
                }
            };

            let cache = GeosEventCache {
                event_id: *ev,
                proxy_utc: proxy_str.clone(),
                lat_idx_range: [*la0, *la1],
                lon_idx_range: [*lo0, *lo1],
                n_grid_points: n_pts,
                alt_km,
                press_hpa,
                o3_vmr,
                temp_k,
                source: src,
            };
            if let Ok(js) = serde_json::to_string(&cache) {
                let _ = fs::write(&out_path, js);
            }
            pb.set_message(format!("ok={} fail={}", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
            pb.inc(1);
        });
    });

    pb.finish_with_message(format!("done (ok={} fail={})", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
    Ok(())
}
