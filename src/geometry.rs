use anyhow::{Context, Result};
use nalgebra::Vector3;
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};

// ============================================================================
// PHYSICAL & GEODETIC CONSTANTS (WGS-84 & IAU SOLAR)
// ============================================================================
const EPH_PATH: &str = "/mnt/c/Users/Kishore Karthick/Downloads/FINAL_STK_eph.e";
const SOLAR_BIN_PATH: &str = "solar_de440.bin";
const RELIEF_BIN_PATH: &str = "relief_etopo2022_egm2008.bin";
const OUTPUT_NC_PATH: &str = "tds01_occultations_3d.nc";
const GEOS_DLAT: f64 = 0.25;
const GEOS_DLON: f64 = 0.25;
const GEOS_NLAT: usize = 721;
const GEOS_NLON: usize = 1440;

const WGS84_A: f64 = 6378.137;
const WGS84_F: f64 = 1.0 / 298.257223563;
const WGS84_B: f64 = WGS84_A * (1.0 - WGS84_F);
const WGS84_E2: f64 = 2.0 * WGS84_F - WGS84_F * WGS84_F;
const WGS84_EP2: f64 = (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B);

const R_SUN: f64 = 695700.0;
const H_ATM: f64 = 70.0;
const N_SHELLS: usize = 70;
const H_TOPO_MAX: f64 = 8.85;
const L_MAX: f64 = 947.4998680738694; // sqrt((a + 70)^2 - a^2)
const DT_STEP: f64 = 0.300;           // 300 ms sampling cadence for NetCDF4
const WEB_STRIDE: usize = 5;          // 1.5 s cadence for compact GitHub Pages JSON
const N_POLY_PTS: usize = 128;        // Footprint boundary polygon points
const BATCH_SIZE: usize = 1;         // Stream 16 events/batch to cap RAM < 250 MB

// ============================================================================
// 1. NATURAL CUBIC SPLINE INTERPOLATION & THOMAS ALGORITHM
// ============================================================================
pub struct CubicSpline1D {
    t: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl CubicSpline1D {
    pub fn new(t: Vec<f64>, q: &[f64]) -> Self {
        let n = t.len() - 1;
        let mut dt = vec![0.0; n];
        for k in 0..n {
            dt[k] = t[k + 1] - t[k];
        }

        let m = n - 1;
        let mut sub = vec![0.0; m];
        let mut diag = vec![0.0; m];
        let mut sup = vec![0.0; m];
        let mut rhs = vec![0.0; m];

        for i in 0..m {
            let k = i + 1;
            sub[i] = dt[k - 1];
            diag[i] = 2.0 * (dt[k - 1] + dt[k]);
            sup[i] = dt[k];
            rhs[i] = 6.0 * ((q[k + 1] - q[k]) / dt[k] - (q[k] - q[k - 1]) / dt[k - 1]);
        }

        // Thomas Algorithm O(N)
        for i in 1..m {
            let w = sub[i] / diag[i - 1];
            diag[i] -= w * sup[i - 1];
            rhs[i] -= w * rhs[i - 1];
        }
        let mut m_full = vec![0.0; n + 1];
        m_full[n - 1] = rhs[m - 1] / diag[m - 1];
        for i in (0..m - 1).rev() {
            m_full[i + 1] = (rhs[i] - sup[i] * m_full[i + 2]) / diag[i];
        }

        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        let mut c = vec![0.0; n];
        let mut d = vec![0.0; n];
        for k in 0..n {
            a[k] = q[k];
            c[k] = 0.5 * m_full[k];
            d[k] = (m_full[k + 1] - m_full[k]) / (6.0 * dt[k]);
            b[k] = (q[k + 1] - q[k]) / dt[k] - (dt[k] / 6.0) * (2.0 * m_full[k] + m_full[k + 1]);
        }
        Self { t, a, b, c, d }
    }

    #[inline]
    pub fn eval(&self, t_val: f64) -> f64 {
        let idx = match self.t.binary_search_by(|probe| probe.partial_cmp(&t_val).unwrap()) {
            Ok(i) => i.min(self.a.len() - 1),
            Err(i) => i.saturating_sub(1).min(self.a.len() - 1),
        };
        let tau = t_val - self.t[idx];
        self.a[idx] + tau * (self.b[idx] + tau * (self.c[idx] + tau * self.d[idx]))
    }
}

pub struct TrajectorySpline {
    x: CubicSpline1D,
    y: CubicSpline1D,
    z: CubicSpline1D,
}

impl TrajectorySpline {
    pub fn new(t: &[f64], pts: &[Vector3<f64>]) -> Self {
        let xs: Vec<f64> = pts.iter().map(|v| v.x).collect();
        let ys: Vec<f64> = pts.iter().map(|v| v.y).collect();
        let zs: Vec<f64> = pts.iter().map(|v| v.z).collect();
        Self {
            x: CubicSpline1D::new(t.to_vec(), &xs),
            y: CubicSpline1D::new(t.to_vec(), &ys),
            z: CubicSpline1D::new(t.to_vec(), &zs),
        }
    }

    #[inline]
    pub fn pos(&self, t: f64) -> Vector3<f64> {
        Vector3::new(self.x.eval(t), self.y.eval(t), self.z.eval(t))
    }
}

// ============================================================================
// 2. ECI TOD -> ECEF ITRF ROTATION & BOWRING WGS-84 GEODETIC TRANSFORM
// ============================================================================
#[inline]
pub fn gmst_rad(t_sec: f64) -> f64 {
    // ScenarioEpoch: 15-Jan-2027 10:31:00.000 UTC -> JD 2461420.9381944445
    let jd = 2461420.9381944445 + t_sec / 86400.0;
    let d = jd - 2451545.0;
    let t_ut1 = d / 36525.0;
    let gmst_deg = 280.46061837
        + 360.98564736629 * d
        + 0.000387933 * t_ut1 * t_ut1
        - (t_ut1 * t_ut1 * t_ut1) / 38710000.0;
    gmst_deg.rem_euclid(360.0).to_radians()
}

#[inline]
pub fn tod_to_ecef(r_tod: Vector3<f64>, t_sec: f64) -> Vector3<f64> {
    let (s, c) = gmst_rad(t_sec).sin_cos();
    Vector3::new(c * r_tod.x + s * r_tod.y, -s * r_tod.x + c * r_tod.y, r_tod.z)
}

#[inline]
pub fn ecef_to_wgs84(r: Vector3<f64>) -> (f64, f64, f64) {
    let p = (r.x * r.x + r.y * r.y).sqrt();
    let lon = r.y.atan2(r.x);
    let psi = (r.z * WGS84_A).atan2(p * WGS84_B);
    let (s_psi, c_psi) = psi.sin_cos();
    let lat = (r.z + WGS84_EP2 * WGS84_B * s_psi.powi(3))
        .atan2(p - WGS84_E2 * WGS84_A * c_psi.powi(3));
    let (s_lat, c_lat) = lat.sin_cos();
    let n_phi = WGS84_A / (1.0 - WGS84_E2 * s_lat * s_lat).sqrt();
    let h = p / c_lat - n_phi;
    (lat, lon, h)
}

#[inline]
fn chief_ray_state(
    sc: &TrajectorySpline,
    sun: &TrajectorySpline,
    t: f64,
) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>, Vector3<f64>, f64, f64, f64) {
    let r_s = sc.pos(t);
    let r_sun = sun.pos(t);
    let d_vec = r_sun - r_s;
    let d = d_vec.norm();
    let u_hat = d_vec / d;
    let s_tp = -(r_s.dot(&u_hat));
    let r_tp = r_s + s_tp * u_hat;
    let theta_sun = (R_SUN / d).asin();
    let (_, _, h_tp) = ecef_to_wgs84(tod_to_ecef(r_tp, t));
    (r_s, r_sun, u_hat, r_tp, s_tp, h_tp, theta_sun)
}

// ============================================================================
// 3. BRENT ROOT-FINDING & 1D MINIMIZATION
// ============================================================================
pub fn brent_root<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let (mut fa, mut fb) = (f(a), f(b));
    let (mut c, mut fc) = (a, fa);
    let (mut d, mut e) = (b - a, b - a);
    for _ in 0..100 {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a; fc = fa; d = b - a; e = d;
        }
        if fc.abs() < fb.abs() {
            a = b; b = c; c = a;
            fa = fb; fb = fc; fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return b;
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r0 = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r0) - (b - a) * (r0 - 1.0)),
                    (q0 - 1.0) * (r0 - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            if 2.0 * p < (3.0 * xm * q - (tol1 * q).abs()).min((e * q).abs()) {
                e = d; d = p / q;
            } else {
                d = xm; e = d;
            }
        } else {
            d = xm; e = d;
        }
        a = b; fa = fb;
        b += if d.abs() > tol1 { d } else { tol1.copysign(xm) };
        fb = f(b);
    }
    b
}

pub fn brent_min<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64, tol: f64) -> (f64, f64) {
    let gold = 0.38196601125010515;
    let mut x = a + gold * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut d, mut e) = (0.0_f64, 0.0_f64);

    for _ in 0..80 {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-9;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= (tol2 - 0.5 * (b - a)) {
            return (x, fx);
        }
        let mut p = 0.0;
        let mut q = 0.0;
        let mut r = 0.0;
        if e.abs() > tol1 {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 { p = -p; } else { q = -q; }
            r = e; e = d;
        }
        let u = if p.abs() < (0.5 * q * r).abs() && p > q * (a - x) && p < q * (b - x) {
            d = p / q;
            let u_tmp = x + d;
            if (u_tmp - a) < tol2 || (b - u_tmp) < tol2 {
                x + tol1.copysign(xm - x)
            } else {
                u_tmp
            }
        } else {
            e = if x >= xm { a - x } else { b - x };
            d = gold * e;
            x + d
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x { a = x; } else { b = x; }
            v = w; fv = fw; w = x; fw = fx; x = u; fx = fu;
        } else {
            if u < x { a = u; } else { b = u; }
            if fu <= fw || w == x {
                v = w; fv = fw; w = u; fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u; fv = fu;
            }
        }
    }
    (x, fx)
}

// ============================================================================
// 4. EVENT BOUNDARY DETECTION & REGIME CLASSIFICATION
// ============================================================================
#[derive(Clone, Debug)]
pub struct OccultationWindow {
    pub event_id: usize,
    pub regime: u8, // 0 = Ingress (Sunset), 1 = Egress (Sunrise), 2 = Grazing Skim
    pub t_start: f64,
    pub t_end: f64,
}

fn detect_occultation_windows(
    sc: &TrajectorySpline,
    sun: &TrajectorySpline,
    t_min: f64,
    t_max: f64,
) -> Vec<OccultationWindow> {
    let f_top = |t: f64| -> f64 {
        let (_, _, _, _, s_tp, h_tp, th) = chief_ray_state(sc, sun, t);
        if s_tp <= 0.0 { 1e5 } else { h_tp - (H_ATM + s_tp * th) }
    };
    let f_bot = |t: f64| -> f64 {
        let (_, _, _, _, s_tp, h_tp, th) = chief_ray_state(sc, sun, t);
        if s_tp <= 0.0 { 1e5 } else { h_tp + s_tp * th }
    };

    #[derive(Clone, Copy)]
    struct BoundaryRoot {
        t: f64,
        is_top: bool,
        h_dot: f64,
    }

    let dt_coarse = 10.0;
    let n_grid = ((t_max - t_min) / dt_coarse).floor() as usize;
    let mut roots: Vec<BoundaryRoot> = Vec::new();

    let mut t_prev = t_min;
    let mut ft_prev = f_top(t_prev);
    let mut fb_prev = f_bot(t_prev);

    for i in 1..=n_grid {
        let t_curr = (t_min + (i as f64) * dt_coarse).min(t_max);
        let ft_curr = f_top(t_curr);
        let fb_curr = f_bot(t_curr);

        if ft_prev.abs() < 500.0 && ft_curr.abs() < 500.0 && ft_prev * ft_curr <= 0.0 {
            let t_star = brent_root(&f_top, t_prev, t_curr, 1e-4);
            let (_, _, _, _, _, h_p, _) = chief_ray_state(sc, sun, t_star - 0.05);
            let (_, _, _, _, _, h_n, _) = chief_ray_state(sc, sun, t_star + 0.05);
            roots.push(BoundaryRoot { t: t_star, is_top: true, h_dot: (h_n - h_p) / 0.1 });
        }
        if fb_prev.abs() < 500.0 && fb_curr.abs() < 500.0 && fb_prev * fb_curr <= 0.0 {
            let t_star = brent_root(&f_bot, t_prev, t_curr, 1e-4);
            let (_, _, _, _, _, h_p, _) = chief_ray_state(sc, sun, t_star - 0.05);
            let (_, _, _, _, _, h_n, _) = chief_ray_state(sc, sun, t_star + 0.05);
            roots.push(BoundaryRoot { t: t_star, is_top: false, h_dot: (h_n - h_p) / 0.1 });
        }

        t_prev = t_curr;
        ft_prev = ft_curr;
        fb_prev = fb_curr;
    }

    roots.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());

    let mut windows = Vec::new();
    let mut idx = 0;
    while idx + 1 < roots.len() {
        let r0 = roots[idx];
        let r1 = roots[idx + 1];
        if r0.is_top && !r1.is_top && r0.h_dot < 0.0 {
            windows.push(OccultationWindow { event_id: windows.len(), regime: 0, t_start: r0.t, t_end: r1.t });
            idx += 2;
        } else if !r0.is_top && r1.is_top && r0.h_dot > 0.0 {
            windows.push(OccultationWindow { event_id: windows.len(), regime: 1, t_start: r0.t, t_end: r1.t });
            idx += 2;
        } else if r0.is_top && r1.is_top && r0.h_dot < 0.0 && r1.h_dot > 0.0 {
            windows.push(OccultationWindow { event_id: windows.len(), regime: 2, t_start: r0.t, t_end: r1.t });
            idx += 2;
        } else {
            idx += 1;
        }
    }
    windows
}

// ============================================================================
// 5. POLAR GAUSS-LEGENDRE QUADRATURE & RELIEF GRID
// ============================================================================
pub struct PolarQuadGrid {
    pub nodes: Vec<(f64, f64, f64)>, // (xi, eta, w / pi)
}

impl PolarQuadGrid {
    pub fn new(n_rho: usize, n_theta: usize) -> Self {
        let (gl_x, gl_w) = gauss_legendre_nodes(n_rho);
        let mut nodes = Vec::with_capacity(n_rho * n_theta);
        let d_theta = 2.0 * PI / (n_theta as f64);
        for i in 0..n_rho {
            let rho = 0.5 * (gl_x[i] + 1.0);
            let w_rho = 0.5 * gl_w[i] * rho;
            for j in 0..n_theta {
                let th = (j as f64 + 0.5) * d_theta;
                let (s, c) = th.sin_cos();
                nodes.push((rho * c, rho * s, (w_rho * d_theta) / PI));
            }
        }
        Self { nodes }
    }
}

fn gauss_legendre_nodes(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let m = (n + 1) / 2;
    for i in 0..m {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        loop {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j - 1) as f64 * z * p2 - (j - 1) as f64 * p3) / (j as f64);
            }
            let pp = (n as f64) * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() < 1e-15 {
                x[i] = -z;
                x[n - 1 - i] = z;
                w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
                w[n - 1 - i] = w[i];
                break;
            }
        }
    }
    (x, w)
}

pub struct ReliefGrid {
    pub n_lat: usize,
    pub n_lon: usize,
    pub h_surf_km: Vec<f32>,
}

impl ReliefGrid {
    pub fn load(path: &str) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("Missing {}", path))?;
        let mut hdr = [0u8; 8];
        file.read_exact(&mut hdr)?;
        let n_lat = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let n_lon = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let mut buf = vec![0u8; n_lat * n_lon * 4];
        file.read_exact(&mut buf)?;
        let h_surf_km: Vec<f32> = buf
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(Self { n_lat, n_lon, h_surf_km })
    }

    #[inline]
    pub fn sample_km(&self, lat_rad: f64, lon_rad: f64) -> f64 {
        let lat_deg = lat_rad.to_degrees().clamp(-90.0, 90.0);
        let lon_deg = lon_rad.to_degrees().rem_euclid(360.0) - 180.0;
        let fy = (lat_deg + 90.0) / 180.0 * ((self.n_lat - 1) as f64);
        let fx = (lon_deg + 180.0) / 360.0 * ((self.n_lon - 1) as f64);
        let y0 = (fy.floor() as usize).min(self.n_lat - 2);
        let x0 = (fx.floor() as usize).min(self.n_lon - 2);
        let dy = fy - y0 as f64;
        let dx = fx - x0 as f64;
        let idx = |r: usize, c: usize| self.h_surf_km[r * self.n_lon + c] as f64;
        (1.0 - dy) * ((1.0 - dx) * idx(y0, x0) + dx * idx(y0, x0 + 1))
            + dy * ((1.0 - dx) * idx(y0 + 1, x0) + dx * idx(y0 + 1, x0 + 1))
    }
}

// ============================================================================
// 6. INSTANTANEOUS SHELL SLANT PATHS, 2D FOOTPRINT & CENTROID EVALUATION
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct VoxelSeg {
    pub lat_idx: u16,
    pub lon_idx: u16,
    pub shell_idx: u8,
    pub ds_km: f32,
}

#[derive(Clone, Debug)]
pub struct ActiveRayRecord {
    pub xi: f32,
    pub eta: f32,
    pub weight: f32,
    pub h_min_km: f32,
    pub s_out_km: f32,
    pub s_in_km: f32,
    pub segs: Vec<VoxelSeg>,
}

#[inline]
fn lat_to_geos_idx(lat_deg: f64) -> u16 {
    (((lat_deg + 90.0) / GEOS_DLAT).round() as isize).clamp(0, (GEOS_NLAT - 1) as isize) as u16
}

#[inline]
fn lon_to_geos_idx(lon_deg: f64) -> u16 {
    let wrapped = (lon_deg + 180.0).rem_euclid(360.0);
    ((wrapped / GEOS_DLON).round() as isize).clamp(0, (GEOS_NLON - 1) as isize) as u16
}

fn trace_ray_voxel_segments(
    r_s_ecef: Vector3<f64>,
    u_ecef: Vector3<f64>,
    s_out_70: f64,
    s_in_70: f64,
    shell_roots: &[(f64, f64); N_SHELLS],
) -> Vec<VoxelSeg> {
    if !(s_in_70 > s_out_70 && s_out_70.is_finite() && s_in_70.is_finite()) {
        return Vec::new();
    }
    let mut breaks: Vec<f64> = Vec::with_capacity(2 + N_SHELLS * 2 + 128);
    breaks.push(s_out_70);
    breaks.push(s_in_70);
    for &(so, si) in shell_roots {
        if so.is_finite() && so > s_out_70 && so < s_in_70 {
            breaks.push(so);
        }
        if si.is_finite() && si > s_out_70 && si < s_in_70 {
            breaks.push(si);
        }
    }

    // Sample candidate grid-boundary crossings along [s_out_70, s_in_70] at ~2.5 km spacing
    // and refine each sign/cell transition with bisection so all traversed voxels are captured.
    let chord_len = s_in_70 - s_out_70;
    let n_probe = ((chord_len / 2.5).ceil() as usize).clamp(16, 1024);
    let mut prev_s = s_out_70;
    let (prev_la, prev_lo, _) = ecef_to_wgs84(r_s_ecef + prev_s * u_ecef);
    let mut prev_li = lat_to_geos_idx(prev_la.to_degrees());
    let mut prev_oi = lon_to_geos_idx(prev_lo.to_degrees());

    for k in 1..=n_probe {
        let cur_s = s_out_70 + (k as f64) * chord_len / (n_probe as f64);
        let (cur_la, cur_lo, _) = ecef_to_wgs84(r_s_ecef + cur_s * u_ecef);
        let cur_li = lat_to_geos_idx(cur_la.to_degrees());
        let cur_oi = lon_to_geos_idx(cur_lo.to_degrees());
        if cur_li != prev_li || cur_oi != prev_oi {
            let mut a = prev_s;
            let mut b = cur_s;
            let (la_a, lo_a, _) = ecef_to_wgs84(r_s_ecef + a * u_ecef);
            let li_a = lat_to_geos_idx(la_a.to_degrees());
            let oi_a = lon_to_geos_idx(lo_a.to_degrees());
            for _ in 0..10 {
                let mid = 0.5 * (a + b);
                let (la_m, lo_m, _) = ecef_to_wgs84(r_s_ecef + mid * u_ecef);
                if lat_to_geos_idx(la_m.to_degrees()) == li_a && lon_to_geos_idx(lo_m.to_degrees()) == oi_a {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            breaks.push(0.5 * (a + b));
        }
        prev_s = cur_s;
        prev_li = cur_li;
        prev_oi = cur_oi;
    }

    breaks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    breaks.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    let mut segs: Vec<VoxelSeg> = Vec::with_capacity(breaks.len().saturating_sub(1));
    for w in breaks.windows(2) {
        let ds = w[1] - w[0];
        if ds <= 1e-6 {
            continue;
        }
        let s_mid = 0.5 * (w[0] + w[1]);
        let (lat_rad, lon_rad, h_km) = ecef_to_wgs84(r_s_ecef + s_mid * u_ecef);
        if !(0.0..H_ATM).contains(&h_km) {
            continue;
        }
        let sh = (h_km.floor() as usize).min(N_SHELLS - 1) as u8;
        let li = lat_to_geos_idx(lat_rad.to_degrees());
        let oi = lon_to_geos_idx(lon_rad.to_degrees());
        if let Some(last) = segs.last_mut() {
            if last.lat_idx == li && last.lon_idx == oi && last.shell_idx == sh {
                last.ds_km += ds as f32;
                continue;
            }
        }
        segs.push(VoxelSeg {
            lat_idx: li,
            lon_idx: oi,
            shell_idx: sh,
            ds_km: ds as f32,
        });
    }
    segs
}

pub struct TimestepRecord {
    pub time_sec: f64,
    pub r_s_tod: [f64; 3],
    pub r_sun_tod: [f64; 3],
    pub r_tp_tod: [f64; 3],
    pub h_tp_km: f64,
    pub s_tp_km: f64,
    pub theta_sun_rad: f64,
    pub phi_unatt: f64,
    pub phi_blocked: f64,
    pub phi_terrain: f64,
    pub phi_atm: f64,
    pub shell_phi: [f32; N_SHELLS],
    pub shell_slant_km: [f32; N_SHELLS],
    pub centroid_lat_deg: f64,
    pub centroid_lon_deg: f64,
    pub poly_lat_deg: [f32; N_POLY_PTS],
    pub poly_lon_deg: [f32; N_POLY_PTS],
    pub active_rays: Vec<ActiveRayRecord>,
}

#[inline]
fn ellipsoid_chord_roots(r_s_ecef: Vector3<f64>, u_ecef: Vector3<f64>, h_m: f64) -> Option<(f64, f64)> {
    let inv_a = 1.0 / (WGS84_A + h_m);
    let inv_b = 1.0 / (WGS84_B + h_m);
    let dr = Vector3::new(r_s_ecef.x * inv_a, r_s_ecef.y * inv_a, r_s_ecef.z * inv_b);
    let du = Vector3::new(u_ecef.x * inv_a, u_ecef.y * inv_a, u_ecef.z * inv_b);
    let a = du.norm_squared();
    let b = dr.dot(&du);
    let c = dr.norm_squared() - 1.0;
    let disc = b * b - a * c;
    if disc <= 0.0 {
        None
    } else {
        let sq = disc.sqrt();
        Some(((-b - sq) / a, (-b + sq) / a)) // (s_out, s_in)
    }
}

#[inline]
fn unit_sphere_vec(lat_rad: f64, lon_rad: f64) -> Vector3<f64> {
    let (slat, clat) = lat_rad.sin_cos();
    let (slon, clon) = lon_rad.sin_cos();
    Vector3::new(clat * clon, clat * slon, slat)
}

fn evaluate_timestep(
    t: f64,
    sc: &TrajectorySpline,
    sun: &TrajectorySpline,
    quad: &PolarQuadGrid,
    relief: &ReliefGrid,
) -> TimestepRecord {
    let (r_s, r_sun, u_hat, r_tp, s_tp, h_tp, theta_sun) = chief_ray_state(sc, sun, t);
    let e2_hat = r_tp.normalize();
    let e1_hat = e2_hat.cross(&u_hat).normalize();

    let r_s_ecef = tod_to_ecef(r_s, t);
    let u_ecef = tod_to_ecef(u_hat, t);
    let e1_ecef = tod_to_ecef(e1_hat, t);
    let e2_ecef = tod_to_ecef(e2_hat, t);

    let s_near = (s_tp - L_MAX).max(1.0);
    let s_far = s_tp + L_MAX;

    let mut phi_unatt = 0.0;
    let mut phi_blocked = 0.0;
    let mut phi_terrain = 0.0;
    let mut phi_atm = 0.0;
    let mut shell_phi = [0.0_f64; N_SHELLS];
    let mut shell_slant_km = [0.0_f64; N_SHELLS];

    // Active ray bundle B_active(t) (Eq. 1.43)
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct ActiveRay {
        xi: f64,
        eta: f64,
        u_ray: Vector3<f64>,
        s_out_70: f64,
        s_in_70: f64,
    }
    let mut active_bundle: Vec<ActiveRay> = Vec::with_capacity(quad.nodes.len());
    let mut active_ray_records: Vec<ActiveRayRecord> = Vec::with_capacity(quad.nodes.len());

    for &(xi, eta, w) in &quad.nodes {
        let dir = u_ecef + theta_sun * (xi * e1_ecef + eta * e2_ecef);
        let u_ray = dir.normalize();

        let (_, h_min) = brent_min(
            |s| ecef_to_wgs84(r_s_ecef + s * u_ray).2,
            s_near,
            s_far,
            1e-3,
        );

        if h_min >= H_ATM {
            phi_unatt += w;
            continue;
        }
        if h_min < 0.0 {
            phi_blocked += w;
            continue;
        }
        if h_min <= H_TOPO_MAX {
            let clearance = |s: f64| -> f64 {
                let (lat, lon, h) = ecef_to_wgs84(r_s_ecef + s * u_ray);
                h - relief.sample_km(lat, lon)
            };
            // Coarse scan across [s_near, s_far] to bracket the deepest ridge/valley
            const N_SCAN: usize = 64;
            let ds = (s_far - s_near) / (N_SCAN as f64);
            let mut best_i = 0usize;
            let mut best_dh = f64::INFINITY;
            for i in 0..=N_SCAN {
                let dh = clearance(s_near + (i as f64) * ds);
                if dh < best_dh {
                    best_dh = dh;
                    best_i = i;
                }
            }
            let s_a = s_near + (best_i.saturating_sub(1) as f64) * ds;
            let s_b = (s_near + ((best_i + 1).min(N_SCAN) as f64) * ds).min(s_far);
            let (_, dh_clear) = brent_min(clearance, s_a, s_b, 1e-2);
            if dh_clear < 0.0 || best_dh < 0.0 {
                phi_terrain += w;
                phi_blocked += w;
                continue;
            }
        }

        // Ray traverses atmosphere unobstructed
        phi_atm += w;

        let mut chord_len = [0.0; N_SHELLS + 1];
        let mut shell_roots = [(f64::NAN, f64::NAN); N_SHELLS];
        let mut s_out_70 = s_near;
        let mut s_in_70 = s_far;
        for m in 1..=N_SHELLS {
            let h_m = m as f64;
            if h_min < h_m {
                if let Some((s_out, s_in)) = ellipsoid_chord_roots(r_s_ecef, u_ray, h_m) {
                    shell_roots[m - 1] = (s_out, s_in);
                    chord_len[m] = (s_in - s_out).max(0.0);
                    if m == N_SHELLS {
                        s_out_70 = s_out;
                        s_in_70 = s_in;
                    }
                }
            }
        }

        active_bundle.push(ActiveRay {
            xi,
            eta,
            u_ray,
            s_out_70,
            s_in_70,
        });

        let segs = trace_ray_voxel_segments(r_s_ecef, u_ray, s_out_70, s_in_70, &shell_roots);
        active_ray_records.push(ActiveRayRecord {
            xi: xi as f32,
            eta: eta as f32,
            weight: w as f32,
            h_min_km: h_min as f32,
            s_out_km: s_out_70 as f32,
            s_in_km: s_in_70 as f32,
            segs,
        });

        for m in 1..=N_SHELLS {
            let h_m = m as f64;
            if h_min < h_m {
                shell_phi[m - 1] += w;
                let ds_m = (chord_len[m] - chord_len[m - 1]).max(0.0);
                shell_slant_km[m - 1] += w * ds_m;
            }
        }
    }

    // ========================================================================
    // SECTION 1.5: TRUE 2D GROUND FOOTPRINT dG(t) VIA LOCAL-FRAME CONVEX HULL
    // ========================================================================
    let (tp_lat, tp_lon, _) = ecef_to_wgs84(tod_to_ecef(r_tp, t));
    let (s_la, c_la) = tp_lat.sin_cos();
    let (s_lo, c_lo) = tp_lon.sin_cos();
    let u_up = Vector3::new(c_la * c_lo, c_la * s_lo, s_la);
    let u_east = Vector3::new(-s_lo, c_lo, 0.0);
    let u_north = u_up.cross(&u_east);

    let mut raw_pts: Vec<(f64, f64)> = Vec::with_capacity(N_POLY_PTS);

    if !active_bundle.is_empty() {
        const N_CHORD_SAMPLES: usize = 9;
        let mut pts_2d: Vec<(f64, f64)> = Vec::with_capacity(active_bundle.len() * N_CHORD_SAMPLES);

        for ar in &active_bundle {
            for j in 0..N_CHORD_SAMPLES {
                let frac = (j as f64) / ((N_CHORD_SAMPLES - 1) as f64);
                let s = ar.s_out_70 + frac * (ar.s_in_70 - ar.s_out_70);
                let (lat, lon, _) = ecef_to_wgs84(r_s_ecef + s * ar.u_ray);
                let p_hat = unit_sphere_vec(lat, lon);
                let d_vec = p_hat - u_up;
                pts_2d.push((d_vec.dot(&u_east) * WGS84_A, d_vec.dot(&u_north) * WGS84_A));
            }
        }

        // Andrew's Monotone Chain 2D Convex Hull (guaranteed simple CCW loop)
        pts_2d.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap()
                .then_with(|| a.1.partial_cmp(&b.1).unwrap())
        });
        pts_2d.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);

        let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| -> f64 {
            (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
        };

        let mut hull: Vec<(f64, f64)> = Vec::with_capacity(pts_2d.len() * 2);
        for &pt in &pts_2d {
            while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
                hull.pop();
            }
            hull.push(pt);
        }
        let lower_len = hull.len();
        for &pt in pts_2d.iter().rev().skip(1) {
            while hull.len() > lower_len
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0
            {
                hull.pop();
            }
            hull.push(pt);
        }
        hull.pop();

        for (xe, yn) in hull {
            let p_vec = (u_up + (xe / WGS84_A) * u_east + (yn / WGS84_A) * u_north).normalize();
            let lat = p_vec.z.atan2((p_vec.x * p_vec.x + p_vec.y * p_vec.y).sqrt());
            let lon = p_vec.y.atan2(p_vec.x);
            raw_pts.push((lat, lon));
        }
    }

    if raw_pts.is_empty() {
        raw_pts.push((tp_lat, tp_lon));
    }

    // Resample closed perimeter dG(t) uniformly in cumulative surface arc-length
    let mut poly_lat = [0.0_f32; N_POLY_PTS];
    let mut poly_lon = [0.0_f32; N_POLY_PTS];
    let n_raw = raw_pts.len();

    if n_raw >= 3 {
        let mut cum_l = Vec::with_capacity(n_raw + 1);
        cum_l.push(0.0);
        for i in 0..n_raw {
            let (la0, lo0) = raw_pts[i];
            let (la1, lo1) = raw_pts[(i + 1) % n_raw];
            let seg = (unit_sphere_vec(la1, lo1) - unit_sphere_vec(la0, lo0)).norm() * WGS84_A;
            cum_l.push(cum_l[i] + seg);
        }
        let total_l = *cum_l.last().unwrap();

        if total_l > 1e-6 {
            let mut seg_idx = 0;
            for k in 0..N_POLY_PTS {
                let target_l = (k as f64 / N_POLY_PTS as f64) * total_l;
                while seg_idx + 1 < n_raw && cum_l[seg_idx + 1] < target_l {
                    seg_idx += 1;
                }
                let l0 = cum_l[seg_idx];
                let l1 = cum_l[seg_idx + 1];
                let alpha = if (l1 - l0) > 1e-12 { (target_l - l0) / (l1 - l0) } else { 0.0 };
                let u0 = unit_sphere_vec(raw_pts[seg_idx].0, raw_pts[seg_idx].1);
                let u1 = unit_sphere_vec(raw_pts[(seg_idx + 1) % n_raw].0, raw_pts[(seg_idx + 1) % n_raw].1);
                let u_interp = ((1.0 - alpha) * u0 + alpha * u1).normalize();
                poly_lat[k] = u_interp.z.atan2((u_interp.x * u_interp.x + u_interp.y * u_interp.y).sqrt()).to_degrees() as f32;
                poly_lon[k] = u_interp.y.atan2(u_interp.x).to_degrees() as f32;
            }
        } else {
            for k in 0..N_POLY_PTS {
                poly_lat[k] = raw_pts[0].0.to_degrees() as f32;
                poly_lon[k] = raw_pts[0].1.to_degrees() as f32;
            }
        }
    } else {
        for k in 0..N_POLY_PTS {
            poly_lat[k] = raw_pts[0].0.to_degrees() as f32;
            poly_lon[k] = raw_pts[0].1.to_degrees() as f32;
        }
    }

    // Eq. (1.48): Geodetic Footprint Centroid P_geom(t) via Composite Simpson's 1/3 Rule
    let mut u_sum = Vector3::zeros();
    let mut w_total = 0.0;
    for k in 0..=N_POLY_PTS {
        let idx = k % N_POLY_PTS;
        let r_hat = unit_sphere_vec((poly_lat[idx] as f64).to_radians(), (poly_lon[idx] as f64).to_radians());
        let w_simp = if k == 0 || k == N_POLY_PTS {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        u_sum += w_simp * r_hat;
        w_total += w_simp;
    }
    let u_avg = u_sum / w_total;
    let c_lat = u_avg.z.atan2((u_avg.x * u_avg.x + u_avg.y * u_avg.y).sqrt()).to_degrees();
    let c_lon = u_avg.y.atan2(u_avg.x).to_degrees();

    let mut shell_phi_f32 = [0.0_f32; N_SHELLS];
    let mut shell_slant_f32 = [0.0_f32; N_SHELLS];
    for m in 0..N_SHELLS {
        shell_phi_f32[m] = shell_phi[m] as f32;
        shell_slant_f32[m] = shell_slant_km[m] as f32;
    }

    TimestepRecord {
        time_sec: t,
        r_s_tod: [r_s.x, r_s.y, r_s.z],
        r_sun_tod: [r_sun.x, r_sun.y, r_sun.z],
        r_tp_tod: [r_tp.x, r_tp.y, r_tp.z],
        h_tp_km: h_tp,
        s_tp_km: s_tp,
        theta_sun_rad: theta_sun,
        phi_unatt,
        phi_blocked,
        phi_terrain,
        phi_atm,
        shell_phi: shell_phi_f32,
        shell_slant_km: shell_slant_f32,
        centroid_lat_deg: c_lat,
        centroid_lon_deg: c_lon,
        poly_lat_deg: poly_lat,
        poly_lon_deg: poly_lon,
        active_rays: active_ray_records,
    }
}

// ============================================================================
// 7. FILE I/O: STK EPHEMERIS, DE440 SOLAR BIN, STREAMING NETCDF4 & WEB JSON
// ============================================================================
fn load_stk_ephemeris(path: &str) -> Result<(Vec<f64>, Vec<Vector3<f64>>)> {
    let file = File::open(path).with_context(|| format!("Cannot open {}", path))?;
    let reader = BufReader::new(file);
    let mut times = Vec::with_capacity(190_000);
    let mut pos = Vec::with_capacity(190_000);
    let mut in_block = false;

    for line in reader.lines() {
        let l = line?;
        let s = l.trim();
        if s.is_empty() { continue; }
        if s.starts_with("EphemerisTimePosVel") { in_block = true; continue; }
        if s.starts_with("END") { break; }
        if in_block {
            let p: Vec<&str> = s.split_whitespace().collect();
            if p.len() >= 4 {
                if let Ok(t_val) = p[0].parse::<f64>() {
                    times.push(t_val);
                    pos.push(Vector3::new(p[1].parse()?, p[2].parse()?, p[3].parse()?));
                }
            }
        }
    }
    Ok((times, pos))
}

fn load_solar_bin(path: &str, n_pts: usize) -> Result<Vec<Vector3<f64>>> {
    let mut file = File::open(path).with_context(|| format!("Cannot open {}", path))?;
    let mut buf = vec![0u8; n_pts * 3 * 8];
    file.read_exact(&mut buf)?;
    Ok(buf
        .chunks_exact(24)
        .map(|c| {
            Vector3::new(
                f64::from_le_bytes(c[0..8].try_into().unwrap()),
                f64::from_le_bytes(c[8..16].try_into().unwrap()),
                f64::from_le_bytes(c[16..24].try_into().unwrap()),
            )
        })
        .collect())
}

#[derive(Serialize)]
struct WebEventIndexItem {
    event_id: usize,
    regime: &'static str,
    t_start_sec: f64,
    t_end_sec: f64,
    duration_sec: f64,
    min_h_tp_km: f64,
    mean_r_s_km: f64,
    centroid_track: Vec<[f64; 2]>,
}

#[derive(Serialize)]
struct WebEventDetail {
    event_id: usize,
    regime: &'static str,
    t_start_sec: f64,
    t_end_sec: f64,
    steps: Vec<WebStepDetail>,
}

#[derive(Serialize)]
struct WebStepDetail {
    t: f64,
    r_s: [f64; 3],
    r_sun: [f64; 3],
    h_tp: f64,
    s_tp: f64,
    th_sun: f64,
    p_unatt: f64,
    p_block: f64,
    phi_terrain: f64,
    p_atm: f64,
    c_lat: f64,
    c_lon: f64,
    s_phi: Vec<f32>,
    s_ds: Vec<f32>,
    poly: Vec<[f32; 2]>,
}

fn main() -> Result<()> {
    println!("1. Loading STK ephemeris & JPL DE440 solar positions...");
    let (times, sc_pos) = load_stk_ephemeris(EPH_PATH)?;
    let sun_pos = load_solar_bin(SOLAR_BIN_PATH, times.len())?;
    let relief = ReliefGrid::load(RELIEF_BIN_PATH)?;

    println!("2. Fitting natural cubic splines via Thomas algorithm...");
    let sc_spline = TrajectorySpline::new(&times, &sc_pos);
    let sun_spline = TrajectorySpline::new(&times, &sun_pos);
    drop(sc_pos);
    drop(sun_pos);

    println!("3. Detecting & classifying occultation boundaries via Brent's algorithm...");
    let mut windows = detect_occultation_windows(&sc_spline, &sun_spline, times[0], *times.last().unwrap());
    let mut is_subset = false;
    if let Ok(list) = std::env::var("TDS01_EVENTS") {
        let keep: std::collections::HashSet<usize> = list
            .split(',')
            .filter_map(|x| x.trim().parse::<usize>().ok())
            .collect();
        if !keep.is_empty() {
            windows.retain(|w| keep.contains(&w.event_id));
            is_subset = true;
        }
    } else if let Ok(n) = std::env::var("TDS01_MAX_EVENTS") {
        if let Ok(lim) = n.parse::<usize>() {
            windows.truncate(lim.min(windows.len()));
            is_subset = true;
        }
    }
    println!("   Found {} occultation events.", windows.len());

    let mut ev_id = Vec::with_capacity(windows.len());
    let mut ev_regime = Vec::with_capacity(windows.len());
    let mut ev_t0 = Vec::with_capacity(windows.len());
    let mut ev_t1 = Vec::with_capacity(windows.len());
    let mut ev_offset = Vec::with_capacity(windows.len());
    let mut ev_count = Vec::with_capacity(windows.len());
    let mut running_offset: u64 = 0;

    for w in &windows {
        let n_steps = ((w.t_end - w.t_start) / DT_STEP).ceil() as u64 + 1;
        ev_id.push(w.event_id as u32);
        ev_regime.push(w.regime);
        ev_t0.push(w.t_start);
        ev_t1.push(w.t_end);
        ev_offset.push(running_offset);
        ev_count.push(n_steps);
        running_offset += n_steps;
    }
    let total_steps = running_offset as usize;
    println!("4. Pre-allocating NetCDF4 file ({}, {} total steps)...", OUTPUT_NC_PATH, total_steps);

    let mut file = netcdf::create(OUTPUT_NC_PATH)?;
    file.add_attribute("title", "TDS-01 HH Payload Solar Occultation Geometric Dataset")?;
    file.add_attribute("scenario_epoch_utc", "2027-01-15T10:31:00.000Z")?;
    file.add_attribute("sampling_cadence_sec", DT_STEP)?;
    file.add_attribute("atmosphere_top_km", H_ATM)?;

    file.add_dimension("event", windows.len())?;
    file.add_dimension("step", total_steps)?;
    file.add_dimension("ray", 0)?;
    file.add_dimension("seg", 0)?;
    file.add_dimension("shell", N_SHELLS)?;
    file.add_dimension("poly_pt", N_POLY_PTS)?;
    file.add_dimension("xyz", 3)?;

    file.add_variable::<u32>("event_id", &["event"])?.put_values(&ev_id, ..)?;
    file.add_variable::<u8>("regime", &["event"])?.put_values(&ev_regime, ..)?;
    file.add_variable::<f64>("t_start_sec", &["event"])?.put_values(&ev_t0, ..)?;
    file.add_variable::<f64>("t_end_sec", &["event"])?.put_values(&ev_t1, ..)?;
    file.add_variable::<u64>("step_offset", &["event"])?.put_values(&ev_offset, ..)?;
    file.add_variable::<u64>("step_count", &["event"])?.put_values(&ev_count, ..)?;

    let shell_alts: Vec<f32> = (1..=N_SHELLS).map(|m| m as f32).collect();
    file.add_variable::<f32>("shell_top_km", &["shell"])?.put_values(&shell_alts, ..)?;

    file.add_variable::<f64>("time_sec", &["step"])?;
    file.add_variable::<f64>("h_tp_km", &["step"])?;
    file.add_variable::<f64>("s_tp_km", &["step"])?;
    file.add_variable::<f64>("theta_sun_rad", &["step"])?;
    file.add_variable::<f64>("phi_unatt", &["step"])?;
    file.add_variable::<f64>("phi_blocked", &["step"])?;
    file.add_variable::<f64>("phi_terrain", &["step"])?;
    file.add_variable::<f64>("phi_atm", &["step"])?;
    file.add_variable::<u64>("ray_offset", &["step"])?;
    file.add_variable::<u64>("ray_count", &["step"])?;
    file.add_variable::<f64>("centroid_lat_deg", &["step"])?;
    file.add_variable::<f64>("centroid_lon_deg", &["step"])?;
    file.add_variable::<f64>("r_s_tod_km", &["step", "xyz"])?;
    file.add_variable::<f64>("r_sun_tod_km", &["step", "xyz"])?;
    file.add_variable::<f64>("r_tp_tod_km", &["step", "xyz"])?;
    file.add_variable::<f32>("shell_phi", &["step", "shell"])?;
    file.add_variable::<f32>("shell_slant_km", &["step", "shell"])?;
    file.add_variable::<f32>("footprint_lat_deg", &["step", "poly_pt"])?;
    file.add_variable::<f32>("footprint_lon_deg", &["step", "poly_pt"])?;
    file.add_variable::<f32>("ray_xi", &["ray"])?;
    file.add_variable::<f32>("ray_eta", &["ray"])?;
    file.add_variable::<f32>("ray_weight", &["ray"])?;
    file.add_variable::<f32>("ray_h_min_km", &["ray"])?;
    file.add_variable::<f32>("ray_s_out_km", &["ray"])?;
    file.add_variable::<f32>("ray_s_in_km", &["ray"])?;
    file.add_variable::<u64>("seg_offset", &["ray"])?;
    file.add_variable::<u64>("seg_count", &["ray"])?;
    file.add_variable::<u16>("seg_lat_idx", &["seg"])?;
    file.add_variable::<u16>("seg_lon_idx", &["seg"])?;
    file.add_variable::<u8>("seg_shell_idx", &["seg"])?;
    file.add_variable::<f32>("seg_ds_km", &["seg"])?;

    let quad = PolarQuadGrid::new(24, 48); // 1,152 rays/step
    fs::create_dir_all("web_data/events")?;
    let mut index_items = Vec::with_capacity(windows.len());
    let mut global_ray_cursor: u64 = 0;
    let mut global_seg_cursor: u64 = 0;

    println!(
        "5. Streaming evaluation in batches of {} events across {} CPU threads...",
        BATCH_SIZE,
        rayon::current_num_threads()
    );

    const STEP_CHUNK: usize = 64;
    for (ev_idx, w) in windows.iter().enumerate() {
        let ev_start_step = ev_offset[ev_idx] as usize;
        let n_steps = ev_count[ev_idx] as usize;
        let regime_str = match w.regime {
            0 => "Ingress",
            1 => "Egress",
            _ => "Grazing",
        };
        let mut min_h = f64::INFINITY;
        let mut sum_rs = 0.0_f64;
        let mut track: Vec<[f64; 2]> = Vec::new();
        let mut web_steps: Vec<WebStepDetail> = Vec::new();

        for chunk_start in (0..n_steps).step_by(STEP_CHUNK) {
            let chunk_end = (chunk_start + STEP_CHUNK).min(n_steps);
            let steps: Vec<TimestepRecord> = (chunk_start..chunk_end)
                .into_par_iter()
                .map(|j| {
                    let t = (w.t_start + (j as f64) * DT_STEP).min(w.t_end);
                    evaluate_timestep(t, &sc_spline, &sun_spline, &quad, &relief)
                })
                .collect();

            let c_len = steps.len();
            let mut b_time = Vec::with_capacity(c_len);
            let mut b_htp = Vec::with_capacity(c_len);
            let mut b_stp = Vec::with_capacity(c_len);
            let mut b_th = Vec::with_capacity(c_len);
            let mut b_punatt = Vec::with_capacity(c_len);
            let mut b_pblock = Vec::with_capacity(c_len);
            let mut b_pterrain = Vec::with_capacity(c_len);
            let mut b_patm = Vec::with_capacity(c_len);
            let mut b_clat = Vec::with_capacity(c_len);
            let mut b_clon = Vec::with_capacity(c_len);
            let mut b_rs = Vec::with_capacity(c_len * 3);
            let mut b_rsun = Vec::with_capacity(c_len * 3);
            let mut b_rtp = Vec::with_capacity(c_len * 3);
            let mut b_sphi = Vec::with_capacity(c_len * N_SHELLS);
            let mut b_sds = Vec::with_capacity(c_len * N_SHELLS);
            let mut b_plat = Vec::with_capacity(c_len * N_POLY_PTS);
            let mut b_plon = Vec::with_capacity(c_len * N_POLY_PTS);
            let mut b_ray_off = Vec::with_capacity(c_len);
            let mut b_ray_cnt = Vec::with_capacity(c_len);
            let mut b_rxi = Vec::new();
            let mut b_reta = Vec::new();
            let mut b_rw = Vec::new();
            let mut b_rhmin = Vec::new();
            let mut b_rsout = Vec::new();
            let mut b_rsin = Vec::new();
            let mut b_seg_off = Vec::new();
            let mut b_seg_cnt = Vec::new();
            let mut b_slat = Vec::new();
            let mut b_slon = Vec::new();
            let mut b_ssh = Vec::new();
            let mut b_sds_seg = Vec::new();

            for (local_i, st) in steps.iter().enumerate() {
                let global_j = chunk_start + local_i;
                if st.h_tp_km < min_h { min_h = st.h_tp_km; }
                sum_rs += Vector3::from(st.r_s_tod).norm();
                if global_j % WEB_STRIDE == 0 {
                    track.push([(st.centroid_lat_deg * 1e4).round() / 1e4, (st.centroid_lon_deg * 1e4).round() / 1e4]);
                    web_steps.push(WebStepDetail {
                        t: (st.time_sec * 1e3).round() / 1e3,
                        r_s: st.r_s_tod,
                        r_sun: st.r_sun_tod,
                        h_tp: (st.h_tp_km * 1e3).round() / 1e3,
                        s_tp: (st.s_tp_km * 1e2).round() / 1e2,
                        th_sun: st.theta_sun_rad,
                        p_unatt: (st.phi_unatt * 1e5).round() / 1e5,
                        p_block: (st.phi_blocked * 1e5).round() / 1e5,
                        phi_terrain: (st.phi_terrain * 1e5).round() / 1e5,
                        p_atm: (st.phi_atm * 1e5).round() / 1e5,
                        c_lat: (st.centroid_lat_deg * 1e4).round() / 1e4,
                        c_lon: (st.centroid_lon_deg * 1e4).round() / 1e4,
                        s_phi: st.shell_phi.to_vec(),
                        s_ds: st.shell_slant_km.to_vec(),
                        poly: (0..N_POLY_PTS).step_by(2).map(|p| [st.poly_lat_deg[p], st.poly_lon_deg[p]]).collect(),
                    });
                }

                b_time.push(st.time_sec);
                b_htp.push(st.h_tp_km);
                b_stp.push(st.s_tp_km);
                b_th.push(st.theta_sun_rad);
                b_punatt.push(st.phi_unatt);
                b_pblock.push(st.phi_blocked);
                b_pterrain.push(st.phi_terrain);
                b_patm.push(st.phi_atm);
                b_clat.push(st.centroid_lat_deg);
                b_clon.push(st.centroid_lon_deg);
                b_rs.extend_from_slice(&st.r_s_tod);
                b_rsun.extend_from_slice(&st.r_sun_tod);
                b_rtp.extend_from_slice(&st.r_tp_tod);
                b_sphi.extend_from_slice(&st.shell_phi);
                b_sds.extend_from_slice(&st.shell_slant_km);
                b_plat.extend_from_slice(&st.poly_lat_deg);
                b_plon.extend_from_slice(&st.poly_lon_deg);

                b_ray_off.push(global_ray_cursor);
                b_ray_cnt.push(st.active_rays.len() as u64);
                for ar in &st.active_rays {
                    b_rxi.push(ar.xi);
                    b_reta.push(ar.eta);
                    b_rw.push(ar.weight);
                    b_rhmin.push(ar.h_min_km);
                    b_rsout.push(ar.s_out_km);
                    b_rsin.push(ar.s_in_km);
                    b_seg_off.push(global_seg_cursor);
                    b_seg_cnt.push(ar.segs.len() as u64);
                    for sg in &ar.segs {
                        b_slat.push(sg.lat_idx);
                        b_slon.push(sg.lon_idx);
                        b_ssh.push(sg.shell_idx);
                        b_sds_seg.push(sg.ds_km);
                    }
                    global_seg_cursor += ar.segs.len() as u64;
                }
                global_ray_cursor += st.active_rays.len() as u64;
            }

            let s_range = (ev_start_step + chunk_start)..(ev_start_step + chunk_end);
            file.variable_mut("time_sec").unwrap().put_values(&b_time, s_range.clone())?;
            file.variable_mut("h_tp_km").unwrap().put_values(&b_htp, s_range.clone())?;
            file.variable_mut("s_tp_km").unwrap().put_values(&b_stp, s_range.clone())?;
            file.variable_mut("theta_sun_rad").unwrap().put_values(&b_th, s_range.clone())?;
            file.variable_mut("phi_unatt").unwrap().put_values(&b_punatt, s_range.clone())?;
            file.variable_mut("phi_blocked").unwrap().put_values(&b_pblock, s_range.clone())?;
            file.variable_mut("phi_terrain").unwrap().put_values(&b_pterrain, s_range.clone())?;
            file.variable_mut("phi_atm").unwrap().put_values(&b_patm, s_range.clone())?;
            file.variable_mut("centroid_lat_deg").unwrap().put_values(&b_clat, s_range.clone())?;
            file.variable_mut("centroid_lon_deg").unwrap().put_values(&b_clon, s_range.clone())?;
            file.variable_mut("r_s_tod_km").unwrap().put_values(&b_rs, (s_range.clone(), ..))?;
            file.variable_mut("r_sun_tod_km").unwrap().put_values(&b_rsun, (s_range.clone(), ..))?;
            file.variable_mut("r_tp_tod_km").unwrap().put_values(&b_rtp, (s_range.clone(), ..))?;
            file.variable_mut("shell_phi").unwrap().put_values(&b_sphi, (s_range.clone(), ..))?;
            file.variable_mut("shell_slant_km").unwrap().put_values(&b_sds, (s_range.clone(), ..))?;
            file.variable_mut("footprint_lat_deg").unwrap().put_values(&b_plat, (s_range.clone(), ..))?;
            file.variable_mut("footprint_lon_deg").unwrap().put_values(&b_plon, (s_range.clone(), ..))?;
            file.variable_mut("ray_offset").unwrap().put_values(&b_ray_off, s_range.clone())?;
            file.variable_mut("ray_count").unwrap().put_values(&b_ray_cnt, s_range)?;

            let r_n = b_rw.len();
            if r_n > 0 {
                let r_start = (global_ray_cursor as usize) - r_n;
                let r_range = r_start..(r_start + r_n);
                file.variable_mut("ray_xi").unwrap().put_values(&b_rxi, r_range.clone())?;
                file.variable_mut("ray_eta").unwrap().put_values(&b_reta, r_range.clone())?;
                file.variable_mut("ray_weight").unwrap().put_values(&b_rw, r_range.clone())?;
                file.variable_mut("ray_h_min_km").unwrap().put_values(&b_rhmin, r_range.clone())?;
                file.variable_mut("ray_s_out_km").unwrap().put_values(&b_rsout, r_range.clone())?;
                file.variable_mut("ray_s_in_km").unwrap().put_values(&b_rsin, r_range.clone())?;
                file.variable_mut("seg_offset").unwrap().put_values(&b_seg_off, r_range.clone())?;
                file.variable_mut("seg_count").unwrap().put_values(&b_seg_cnt, r_range)?;
            }

            let sg_n = b_sds_seg.len();
            if sg_n > 0 {
                let sg_start = (global_seg_cursor as usize) - sg_n;
                let sg_range = sg_start..(sg_start + sg_n);
                file.variable_mut("seg_lat_idx").unwrap().put_values(&b_slat, sg_range.clone())?;
                file.variable_mut("seg_lon_idx").unwrap().put_values(&b_slon, sg_range.clone())?;
                file.variable_mut("seg_shell_idx").unwrap().put_values(&b_ssh, sg_range.clone())?;
                file.variable_mut("seg_ds_km").unwrap().put_values(&b_sds_seg, sg_range)?;
            }
        }

        index_items.push(WebEventIndexItem {
            event_id: w.event_id,
            regime: regime_str,
            t_start_sec: w.t_start,
            t_end_sec: w.t_end,
            duration_sec: w.t_end - w.t_start,
            min_h_tp_km: (min_h * 1e3).round() / 1e3,
            mean_r_s_km: ((sum_rs / n_steps as f64) * 1e2).round() / 1e2,
            centroid_track: track,
        });
        let detail = WebEventDetail {
            event_id: w.event_id,
            regime: regime_str,
            t_start_sec: w.t_start,
            t_end_sec: w.t_end,
            steps: web_steps,
        };
        fs::write(format!("web_data/events/occ_{:04}.json", w.event_id), serde_json::to_string(&detail)?)?;
        println!("   Completed {}/{} events (#{:04}, {} steps)...", ev_idx + 1, windows.len(), w.event_id, n_steps);
    }

    if !is_subset || !std::path::Path::new("web_data/events_index.json").exists() {
        fs::write("web_data/events_index.json", serde_json::to_string(&index_items)?)?;
    }
    println!("Done! Generated {} and web_data/ (with events_index.json).", OUTPUT_NC_PATH);
    Ok(())
}
