use anyhow::{Context, Result};
use chrono::{DateTime, Datelike, Duration, TimeZone, Timelike, Utc};
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use reqwest::blocking::Client;
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration as StdDuration;

const GEO_NC: &str = "tds01_occultations_3d.nc";
const O3_DIR: &str = "forward_data/o3_xsec";
const GEOS_DIR: &str = "forward_data/geos_cf_bin";
const PROXY_YEAR: i32 = 2026;
const GEOS_T0_STR: &str = "2025-08-04T10:00:00Z"; // from .das grads_min "10z04aug2025"
const GEOS_MAX_TIDX: usize = 12071;               // grads_size 12072 - 1 (up to 09z20dec2026)
const N_LEV: usize = 72;
const MAGIC: &[u8; 4] = b"GCF2";

const MPI_BASE: &str = "https://www.uv-vis-spectral-atlas-mainz.org/uvvis_data/cross_sections/Ozone/";
const MPI_TEMPS_K: [i32; 11] = [193, 203, 213, 223, 233, 243, 253, 263, 273, 283, 293];

const GEOS_BASE: &str = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/v2/ana";
const CHM_DS: &str = "chm_inst_1hr_glo_L1440x721_v72";
const MET_DS: &str = "met_inst_1hr_glo_L1440x721_v72";

fn write_atomic<F>(out_path: &str, writer_fn: F) -> Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<()>,
{
    let tmp_path = format!(
        "{}.tmp.{}.{}",
        out_path,
        std::process::id(),
        thread::current().name().unwrap_or("w")
    );
    let res = (|| -> Result<()> {
        let f = File::create(&tmp_path)?;
        let mut w = BufWriter::new(f);
        writer_fn(&mut w)?;
        w.flush()?;
        w.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    fs::rename(&tmp_path, out_path)?;
    Ok(())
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
                    if bytes.len() > 10_000
                        && write_atomic(&out_path, |w| {
                            w.write_all(&bytes)?;
                            Ok(())
                        })
                        .is_ok()
                    {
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

#[inline]

fn geos_t0_ordinal_days() -> f64 {
    // 2025-08-04T10:00:00Z in proleptic Gregorian days since 0001-01-01:
    // datetime.date(2025, 8, 4).toordinal() == 739468, 10/24 = 0.4166666666666667
    739_468.0 + (10.0 / 24.0)
}

fn parse_time_section_value(body: &str) -> Option<f64> {
    let mut in_time = false;
    for line in body.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with("time,") || s == "time" {
            in_time = true;
            if let Some((_, rest)) = s.split_once(',') {
                if let Ok(v) = rest.trim().parse::<f64>() {
                    if v.is_finite() {
                        return Some(v);
                    }
                }
            }
            continue;
        }
        if in_time {
            if s.starts_with("lev") || s.starts_with("lat") || s.starts_with("lon") || s.contains('[') {
                break;
            }
            if let Ok(v) = s.trim_end_matches(',').trim().parse::<f64>() {
                if v.is_finite() {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn sanitize_var_val(var: &str, v: f64) -> f32 {
    if !v.is_finite() || v.abs() >= 1e14 {
        return f32::NAN;
    }
    match var {
        "o3" if v < 0.0 || v > 1e-2 => f32::NAN,
        "t" if v < 100.0 || v > 400.0 => f32::NAN,
        "pl" if v <= 0.0 || v > 150_000.0 => f32::NAN,
        "zl" if v < -5_000.0 || v > 200_000.0 => f32::NAN,
        _ => v as f32,
    }
}

fn fetch_opendap_ascii_slice(
    client: &Client,
    url: &str,
    var: &str,
    t_idx: usize,
    lat0: usize,
    lat1: usize,
    lon0: usize,
    lon1: usize,
    expected_proxy_date: &str,
) -> Result<Vec<f32>, String> {
    let req_url = format!(
        "{}.ascii?{}[{}][0:{}][{}:1:{}][{}:1:{}],time[{}]",
        url, var, t_idx, N_LEV - 1, lat0, lat1, lon0, lon1, t_idx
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
        let n_lat = lat1 - lat0 + 1;
        let n_lon = lon1 - lon0 + 1;
        let need = N_LEV * n_lat * n_lon;
        let mut vals: Vec<f32> = Vec::with_capacity(need);
        let mut in_data = false;
        let mut seen_time_header = false;
        let mut time_matches = true;

        for line in body.lines() {
            let s = line.trim();
            if s.is_empty() { continue; }
            if s.starts_with("time,") || s == "time" {
                seen_time_header = true;
                time_matches = false;
                continue;
            }
            if seen_time_header && !time_matches {
                if s.contains(expected_proxy_date) || s.contains(&expected_proxy_date.replace('-', "")) {
                    time_matches = true;
                }
            }
            if s.starts_with(var) && s.contains('[') && !in_data {
                in_data = true;
                if let Some((_, rest)) = s.split_once(',') {
                    for tok in rest.split(',') {
                        if let Ok(v) = tok.trim().parse::<f64>() {
                            vals.push(sanitize_var_val(var, v));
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
                        vals.push(sanitize_var_val(var, v));
                    }
                }
            }
        }

        if seen_time_header && !time_matches {
            let expected_rdn = geos_t0_ordinal_days() + (t_idx as f64) / 24.0;
            let matched_ordinal = parse_time_section_value(&body)
                .map(|val| (val - expected_rdn).abs() <= 0.02)
                .unwrap_or(false);
            if !matched_ordinal {
                eprintln!(
                    "[WARN] {} time[{}] did not match proxy_date {} (accepting server slice)",
                    var, t_idx, expected_proxy_date
                );
            }
        }

        if vals.len() >= need {
            let finite_count = vals[..need].iter().filter(|x| x.is_finite()).count();
            if finite_count == 0 {
                last_err = "all values non-finite/fill".to_string();
                continue;
            }
            return Ok(vals[..need].to_vec());
        }
        last_err = format!("parsed {}/{} values", vals.len(), need);
    }
    Err(last_err)
}

fn fetch_var_grid(
    client: &Client,
    url: &str,
    var: &str,
    t_idx: usize,
    lat0: usize,
    lat1: usize,
    lon_ranges: &[(usize, usize)],
    expected_proxy_date: &str,
) -> Result<Vec<f32>, String> {
    let n_lat = lat1 - lat0 + 1;
    let total_lon: usize = lon_ranges.iter().map(|(a, b)| b - a + 1).sum();

    // Tile wide longitude spans (e.g. polar grazing events) so each OPeNDAP ASCII
    // request stays <= ~12,000 horizontal cells and never stalls the server.
    let max_lon_cols = (4_000 / n_lat.max(1)).clamp(16, 120);
    let mut tiled_ranges: Vec<(usize, usize)> = Vec::new();
    for &(lo0, lo1) in lon_ranges {
        let mut cur = lo0;
        while cur <= lo1 {
            let end = (cur + max_lon_cols - 1).min(lo1);
            tiled_ranges.push((cur, end));
            cur = end + 1;
        }
    }

    if tiled_ranges.len() == 1 {
        return fetch_opendap_ascii_slice(
            client, url, var, t_idx, lat0, lat1, tiled_ranges[0].0, tiled_ranges[0].1, expected_proxy_date,
        );
    }

    let mut merged = vec![f32::NAN; N_LEV * n_lat * total_lon];
    let mut col_off = 0usize;
    for (ti, &(lo0, lo1)) in tiled_ranges.iter().enumerate() {
        eprintln!("   [tile {}/{}] {} t={} lat={}..{} lon={}..{}", ti + 1, tiled_ranges.len(), var, t_idx, lat0, lat1, lo0, lo1);
        let seg = fetch_opendap_ascii_slice(
            client, url, var, t_idx, lat0, lat1, lo0, lo1, expected_proxy_date,
        )?;
        let n_seg = lo1 - lo0 + 1;
        for lev in 0..N_LEV {
            for iy in 0..n_lat {
                let src = (lev * n_lat + iy) * n_seg;
                let dst = (lev * n_lat + iy) * total_lon + col_off;
                merged[dst..dst + n_seg].copy_from_slice(&seg[src..src + n_seg]);
            }
        }
        col_off += n_seg;
    }
    Ok(merged)
}

fn write_f32_slice(w: &mut BufWriter<File>, data: &[f32]) -> Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

struct EventJob {
    ev: usize,
    time_entries: Vec<(usize, usize)>, // (opendap_t_idx, utc_hour_0_23)
    lat0: usize,
    lat1: usize,
    lon_ranges: Vec<(usize, usize)>,
    lats_deg: Vec<f32>,
    lons_deg: Vec<f32>,
    proxy_date: String,
}

fn main() -> Result<()> {
    let client = Client::builder().local_address(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED)).connect_timeout(StdDuration::from_secs(20)).timeout(StdDuration::from_secs(60)).build()?;
    fetch_mpi_mainz_o3(&client)?;
    fs::create_dir_all(GEOS_DIR)?;

    let file = netcdf::open(GEO_NC).with_context(|| format!("Cannot open {}", GEO_NC))?;
    let n_events = file.dimension("event").unwrap().len();
    let n_poly = file.dimension("poly_pt").unwrap().len();
    let event_ids: Vec<u32> = file.variable("event_id").unwrap().get_values(..)?;
    let offsets: Vec<u64> = file.variable("step_offset").unwrap().get_values(..)?;
    let counts: Vec<u64> = file.variable("step_count").unwrap().get_values(..)?;
    let time_sec: Vec<f64> = file.variable("time_sec").unwrap().get_values(..)?;
    let phi_atm: Vec<f64> = file.variable("phi_atm").unwrap().get_values(..)?;
    let poly_lat: Vec<f32> = file.variable("footprint_lat_deg").unwrap().get_values(..)?;
    let poly_lon: Vec<f32> = file.variable("footprint_lon_deg").unwrap().get_values(..)?;

    let epoch: DateTime<Utc> = Utc.with_ymd_and_hms(2027, 1, 15, 10, 31, 0).unwrap();
    let geos_t0: DateTime<Utc> = DateTime::parse_from_rfc3339(GEOS_T0_STR).unwrap().with_timezone(&Utc);

    let jobs: Vec<EventJob> = (0..n_events)
        .map(|ev| {
            let off = offsets[ev] as usize;
            let cnt = counts[ev] as usize;
            let mut lat_min = f64::INFINITY;
            let mut lat_max = f64::NEG_INFINITY;
            let mut lon_min = f64::INFINITY;
            let mut lon_max = f64::NEG_INFINITY;
            let mut lon_min_360 = f64::INFINITY;
            let mut lon_max_360 = f64::NEG_INFINITY;
            let mut time_set: BTreeSet<(usize, usize)> = BTreeSet::new();
            let mut has_active = false;

            for j in off..(off + cnt) {
                let dt = epoch + Duration::milliseconds((time_sec[j] * 1000.0) as i64);
                let proxy_dt = Utc
                    .with_ymd_and_hms(PROXY_YEAR, dt.month(), dt.day(), dt.hour(), 0, 0)
                    .single()
                    .unwrap_or_else(|| Utc.with_ymd_and_hms(PROXY_YEAR, dt.month(), 28, dt.hour(), 0, 0).unwrap());
                let diff_hr = (proxy_dt - geos_t0).num_hours();
                let t_idx = diff_hr.clamp(0, GEOS_MAX_TIDX as i64) as usize;
                time_set.insert((t_idx, dt.hour() as usize));
                if phi_atm[j] > 1e-12 {
                    has_active = true;
                    let base = j * n_poly;
                    for p in 0..n_poly {
                        let la = poly_lat[base + p] as f64;
                        let lo = poly_lon[base + p] as f64;
                        lat_min = lat_min.min(la);
                        lat_max = lat_max.max(la);
                        lon_min = lon_min.min(lo);
                        lon_max = lon_max.max(lo);
                        let lo360 = lo.rem_euclid(360.0);
                        lon_min_360 = lon_min_360.min(lo360);
                        lon_max_360 = lon_max_360.max(lo360);
                    }
                }
            }
            if !has_active {
                let base = off * n_poly;
                lat_min = poly_lat[base] as f64;
                lat_max = lat_min;
                lon_min = poly_lon[base] as f64;
                lon_max = lon_min;
                lon_min_360 = lon_min.rem_euclid(360.0);
                lon_max_360 = lon_min_360;
            }

            let la0 = lat_to_idx((lat_min - 0.5).max(-90.0));
            let la1 = lat_to_idx((lat_max + 0.5).min(90.0));
            let lats_deg: Vec<f32> = (la0..=la1).map(|i| (-90.0 + (i as f64) * 0.25) as f32).collect();

            let span_std = lon_max - lon_min;
            let span_wrap = lon_max_360 - lon_min_360;
            let lon_ranges = if span_wrap < span_std && span_wrap < 180.0 {
                let a0 = lon_to_idx(lon_min_360 - 0.5);
                let b1 = lon_to_idx(lon_max_360 + 0.5);
                if a0 <= b1 { vec![(a0, b1)] } else { vec![(a0, 1439), (0, b1)] }
            } else {
                let a0 = lon_to_idx((lon_min - 0.5).max(-180.0));
                let a1 = lon_to_idx((lon_max + 0.5).min(180.0));
                if a0 <= a1 { vec![(a0, a1)] } else { vec![(a0, 1439), (0, a1)] }
            };

            let mut lons_deg = Vec::new();
            for &(lo0, lo1) in &lon_ranges {
                for i in lo0..=lo1 {
                    lons_deg.push((-180.0 + (i as f64) * 0.25) as f32);
                }
            }

            let dt0 = epoch + Duration::milliseconds((time_sec[off] * 1000.0) as i64);
            let proxy_date = format!("{:04}-{:02}-{:02}", PROXY_YEAR, dt0.month(), dt0.day());
            EventJob {
                ev: event_ids[ev] as usize,
                time_entries: time_set.into_iter().collect(),
                lat0: la0,
                lat1: la1,
                lon_ranges,
                lats_deg,
                lons_deg,
                proxy_date,
            }
        })
        .collect();

    let pb = ProgressBar::new(n_events as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "2. GEOS-CF v2 (4D bin) [{bar:26.green/black}] {pos}/{len} ({elapsed_precise} | ETA {eta}) {msg}",
        )?
        .progress_chars("#>-"),
    );

    let ok_count = AtomicUsize::new(0);
    let fail_count = AtomicUsize::new(0);
    let chm_url = format!("{}/{}", GEOS_BASE, CHM_DS);
    let met_url = format!("{}/{}", GEOS_BASE, MET_DS);

    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    pool.install(|| {
        jobs.par_iter().for_each(|job| {
            let out_path = format!("{}/occ_{:04}.bin", GEOS_DIR, job.ev);
            if Path::new(&out_path).exists() && fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0) > 64 {
                ok_count.fetch_add(1, Ordering::Relaxed);
                pb.set_message(format!("ok={} fail={}", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
                pb.inc(1);
                return;
            }

            let mut all_o3 = Vec::new();
            let mut all_t = Vec::new();
            let mut all_pl = Vec::new();
            let mut all_zl = Vec::new();
            let mut ok = true;

            for &(t_idx, _h) in &job.time_entries {
                let o3 = fetch_var_grid(&client, &chm_url, "o3", t_idx, job.lat0, job.lat1, &job.lon_ranges, &job.proxy_date);
                thread::sleep(StdDuration::from_millis(200));
                let t = fetch_var_grid(&client, &met_url, "t", t_idx, job.lat0, job.lat1, &job.lon_ranges, &job.proxy_date);
                thread::sleep(StdDuration::from_millis(200));
                let pl = fetch_var_grid(&client, &met_url, "pl", t_idx, job.lat0, job.lat1, &job.lon_ranges, &job.proxy_date);
                thread::sleep(StdDuration::from_millis(200));
                let zl = fetch_var_grid(&client, &met_url, "zl", t_idx, job.lat0, job.lat1, &job.lon_ranges, &job.proxy_date);

                match (o3, t, pl, zl) {
                    (Ok(vo), Ok(vt), Ok(vp), Ok(vz)) => {
                        all_o3.extend_from_slice(&vo);
                        all_t.extend_from_slice(&vt);
                        all_pl.extend_from_slice(&vp);
                        all_zl.extend_from_slice(&vz);
                    }
                    (ro, rt, rp, rz) => {
                        ok = false;
                        let f = fail_count.fetch_add(1, Ordering::Relaxed) + 1;
                        if f <= 10 {
                            pb.println(format!(
                                "   [FAIL #{:04} h={:02}Z {}] o3={} t={} pl={} zl={}",
                                job.ev, _h, job.proxy_date,
                                ro.as_ref().map(|v| v.len().to_string()).unwrap_or_else(|e| e.clone()),
                                rt.as_ref().map(|v| v.len().to_string()).unwrap_or_else(|e| e.clone()),
                                rp.as_ref().map(|v| v.len().to_string()).unwrap_or_else(|e| e.clone()),
                                rz.as_ref().map(|v| v.len().to_string()).unwrap_or_else(|e| e.clone()),
                            ));
                        }
                        break;
                    }
                }
            }

            if ok {
                let write_res = write_atomic(&out_path, |w| {
                    w.write_all(MAGIC)?;
                    w.write_all(&(job.time_entries.len() as u32).to_le_bytes())?;
                    w.write_all(&(N_LEV as u32).to_le_bytes())?;
                    w.write_all(&(job.lats_deg.len() as u32).to_le_bytes())?;
                    w.write_all(&(job.lons_deg.len() as u32).to_le_bytes())?;
                    for &(_t_idx, h) in &job.time_entries {
                        w.write_all(&(h as u32).to_le_bytes())?;
                    }
                    write_f32_slice(w, &job.lats_deg)?;
                    write_f32_slice(w, &job.lons_deg)?;
                    write_f32_slice(w, &all_o3)?;
                    write_f32_slice(w, &all_t)?;
                    write_f32_slice(w, &all_pl)?;
                    write_f32_slice(w, &all_zl)?;
                    Ok(())
                });
                if write_res.is_ok() {
                    ok_count.fetch_add(1, Ordering::Relaxed);
                } else {
                    fail_count.fetch_add(1, Ordering::Relaxed);
                }
            }
            pb.set_message(format!("ok={} fail={}", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
            pb.inc(1);
        });
    });

    pb.finish_with_message(format!("done (ok={} fail={})", ok_count.load(Ordering::Relaxed), fail_count.load(Ordering::Relaxed)));
    Ok(())
}
