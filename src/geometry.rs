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
const OUTPUT_NC_PATH: &str = "tds01_occultations.nc";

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
const BATCH_SIZE: usize = 16;         // Stream 16 events/batch to cap RAM < 250 MB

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
    pub phi_atm: f64,
    pub shell_phi: [f32; N_SHELLS],
    pub shell_slant_km: [f32; N_SHELLS],
    pub centroid_lat_deg: f64,
    pub centroid_lon_deg: f64,
    pub poly_lat_deg: [f32; N_POLY_PTS],
    pub poly_lon_deg: [f32; N_POLY_PTS],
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
    let mut phi_atm = 0.0;
    let mut shell_phi = [0.0_f64; N_SHELLS];
    let mut shell_slant_km = [0.0_f64; N_SHELLS];

    // Active ray bundle B_active(t) (Eq. 1.43)
    #[derive(Clone, Copy)]
    struct ActiveRay {
        xi: f64,
        eta: f64,
        u_ray: Vector3<f64>,
        s_out_70: f64,
        s_in_70: f64,
    }
    let mut active_bundle: Vec<ActiveRay> = Vec::with_capacity(quad.nodes.len());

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
            let (_, dh_clear) = brent_min(
                |s| {
                    let (lat, lon, h) = ecef_to_wgs84(r_s_ecef + s * u_ray);
                    h - relief.sample_km(lat, lon)
                },
                s_near,
                s_far,
                1e-2,
            );
            if dh_clear < 0.0 {
                phi_blocked += w;
                continue;
            }
        }

        // Ray traverses atmosphere unobstructed
        phi_atm += w;

        let mut chord_len = [0.0; N_SHELLS + 1];
        let mut s_out_70 = s_near;
        let mut s_in_70 = s_far;
        for m in 1..=N_SHELLS {
            let h_m = m as f64;
            if h_min < h_m {
                if let Some((s_out, s_in)) = ellipsoid_chord_roots(r_s_ecef, u_ray, h_m) {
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
    // SECTION 1.5: CONTINUOUS CYCLIC 2D GROUND FOOTPRINT dG(t) & P_geom(t)
    // ========================================================================
    let mut raw_pts: Vec<(f64, f64)> = Vec::with_capacity(N_POLY_PTS * 2);

    if !active_bundle.is_empty() {
        let mut xi_min_val = f64::INFINITY;
        let mut xi_max_val = f64::NEG_INFINITY;
        for ar in &active_bundle {
            if ar.xi < xi_min_val { xi_min_val = ar.xi; }
            if ar.xi > xi_max_val { xi_max_val = ar.xi; }
        }

        if (xi_max_val - xi_min_val) > 1e-4 {
            const N_ARC_SAMPLES: usize = 36;
            let mut top_arc: Vec<(Vector3<f64>, f64, f64)> = Vec::with_capacity(N_ARC_SAMPLES + 1);
            let mut bot_arc: Vec<(Vector3<f64>, f64, f64)> = Vec::with_capacity(N_ARC_SAMPLES + 1);

            let eval_hmin = |xi_v: f64, eta_v: f64| -> (Vector3<f64>, f64) {
                let u_r = (u_ecef + theta_sun * (xi_v * e1_ecef + eta_v * e2_ecef)).normalize();
                let (_, hm) = brent_min(|s| ecef_to_wgs84(r_s_ecef + s * u_r).2, s_near, s_far, 1e-3);
                (u_r, hm)
            };

            for k in 0..=N_ARC_SAMPLES {
                let frac = (k as f64) / (N_ARC_SAMPLES as f64);
                let xi = xi_min_val + frac * (xi_max_val - xi_min_val);
                let eta_lim = (1.0 - xi * xi).max(0.0).sqrt();

                // Find an interior active seed eta_mid on this vertical slice
                let mut seed_eta: Option<f64> = None;
                let mut best_dxi = f64::INFINITY;
                for ar in &active_bundle {
                    let dxi = (ar.xi - xi).abs();
                    if dxi < best_dxi && ar.eta.abs() <= eta_lim {
                        best_dxi = dxi;
                        seed_eta = Some(ar.eta);
                    }
                }

                let eta_mid = match seed_eta {
                    Some(em) => {
                        let (_, hm) = eval_hmin(xi, em);
                        if (0.0..H_ATM).contains(&hm) { em } else { continue; }
                    }
                    None => continue,
                };

                // Bisect upward for upper boundary (h_min = H_ATM or eta = +eta_lim)
                let mut lo_t = eta_mid;
                let mut hi_t = eta_lim;
                let (_, hm_hit) = eval_hmin(xi, hi_t);
                let eta_t = if hm_hit < H_ATM {
                    hi_t
                } else {
                    for _ in 0..14 {
                        let mid = 0.5 * (lo_t + hi_t);
                        let (_, hm) = eval_hmin(xi, mid);
                        if hm < H_ATM { lo_t = mid; } else { hi_t = mid; }
                    }
                    lo_t
                };

                // Bisect downward for lower boundary (h_min = 0 km or eta = -eta_lim)
                let mut lo_b = -eta_lim;
                let mut hi_b = eta_mid;
                let (_, hm_lob) = eval_hmin(xi, lo_b);
                let eta_b = if hm_lob >= 0.0 {
                    lo_b
                } else {
                    for _ in 0..14 {
                        let mid = 0.5 * (lo_b + hi_b);
                        let (_, hm) = eval_hmin(xi, mid);
                        if hm >= 0.0 { hi_b = mid; } else { lo_b = mid; }
                    }
                    hi_b
                };

                let u_top = (u_ecef + theta_sun * (xi * e1_ecef + eta_t * e2_ecef)).normalize();
                let u_bot = (u_ecef + theta_sun * (xi * e1_ecef + eta_b * e2_ecef)).normalize();

                if let (Some((so_t, si_t)), Some((so_b, si_b))) = (
                    ellipsoid_chord_roots(r_s_ecef, u_top, H_ATM),
                    ellipsoid_chord_roots(r_s_ecef, u_bot, H_ATM),
                ) {
                    top_arc.push((u_top, so_t, si_t));
                    bot_arc.push((u_bot, so_b, si_b));
                }
            }

            if top_arc.len() >= 2 {
                // 1. Gamma_out(t): left (xi_-) -> right (xi_+) along upper exit face (Eq. 1.46)
                for &(u_ray, s_out, _) in &top_arc {
                    let (lat, lon, _) = ecef_to_wgs84(r_s_ecef + s_out * u_ray);
                    raw_pts.push((lat, lon));
                }

                // 2. Gamma_right(t): exit -> entry along rightmost cross-track ray (xi_+, eta_+)
                let (u_rt, so_rt, _) = *top_arc.last().unwrap();
                let (u_rb, _, si_rb) = *bot_arc.last().unwrap();
                const N_LAT_STEPS: usize = 24;
                for j in 1..=N_LAT_STEPS {
                    let frac = (j as f64) / (N_LAT_STEPS as f64);
                    let s = so_rt + frac * (si_rb - so_rt);
                    let u_blend = ((1.0 - frac) * u_rt + frac * u_rb).normalize();
                    let (lat, lon, _) = ecef_to_wgs84(r_s_ecef + s * u_blend);
                    raw_pts.push((lat, lon));
                }

                // 3. Gamma_in(t): right (xi_+) -> left (xi_-) along lower entry face (Eq. 1.47)
                for &(u_ray, _, s_in) in bot_arc.iter().rev().skip(1) {
                    let (lat, lon, _) = ecef_to_wgs84(r_s_ecef + s_in * u_ray);
                    raw_pts.push((lat, lon));
                }

                // 4. Gamma_left(t): entry -> exit along leftmost cross-track ray (xi_-, eta_-)
                let (u_lb, _, si_lb) = *bot_arc.first().unwrap();
                let (u_lt, so_lt, _) = *top_arc.first().unwrap();
                for j in 1..N_LAT_STEPS {
                    let frac = (j as f64) / (N_LAT_STEPS as f64);
                    let s = si_lb + frac * (so_lt - si_lb);
                    let u_blend = ((1.0 - frac) * u_lb + frac * u_lt).normalize();
                    let (lat, lon, _) = ecef_to_wgs84(r_s_ecef + s * u_blend);
                    raw_pts.push((lat, lon));
                }
            }
        }

        if raw_pts.is_empty() {
            let ar = active_bundle[0];
            for j in 0..32 {
                let s = ar.s_out_70 + (j as f64 / 32.0) * (ar.s_in_70 - ar.s_out_70);
                let (lat, lon, _) = ecef_to_wgs84(r_s_ecef + s * ar.u_ray);
                raw_pts.push((lat, lon));
            }
        }
    }

    if raw_pts.is_empty() {
        let (lat, lon, _) = ecef_to_wgs84(tod_to_ecef(r_tp, t));
        raw_pts.push((lat, lon));
    }

    // Resample closed perimeter dG(t) uniformly in cumulative surface arc-length l
    // into N_POLY_PTS = 128 points so Composite Simpson's 1/3 Rule has uniform dl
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
                let lat_i = u_interp.z.atan2((u_interp.x * u_interp.x + u_interp.y * u_interp.y).sqrt());
                let lon_i = u_interp.y.atan2(u_interp.x);
                poly_lat[k] = lat_i.to_degrees() as f32;
                poly_lon[k] = lon_i.to_degrees() as f32;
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
        phi_atm,
        shell_phi: shell_phi_f32,
        shell_slant_km: shell_slant_f32,
        centroid_lat_deg: c_lat,
        centroid_lon_deg: c_lon,
        poly_lat_deg: poly_lat,
        poly_lon_deg: poly_lon,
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
    let windows = detect_occultation_windows(&sc_spline, &sun_spline, times[0], *times.last().unwrap());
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
    file.add_variable::<f64>("phi_atm", &["step"])?;
    file.add_variable::<f64>("centroid_lat_deg", &["step"])?;
    file.add_variable::<f64>("centroid_lon_deg", &["step"])?;
    file.add_variable::<f64>("r_s_tod_km", &["step", "xyz"])?;
    file.add_variable::<f64>("r_sun_tod_km", &["step", "xyz"])?;
    file.add_variable::<f64>("r_tp_tod_km", &["step", "xyz"])?;
    file.add_variable::<f32>("shell_phi", &["step", "shell"])?;
    file.add_variable::<f32>("shell_slant_km", &["step", "shell"])?;
    file.add_variable::<f32>("footprint_lat_deg", &["step", "poly_pt"])?;
    file.add_variable::<f32>("footprint_lon_deg", &["step", "poly_pt"])?;

    let quad = PolarQuadGrid::new(24, 48); // 1,152 rays/step
    fs::create_dir_all("web_data/events")?;
    let mut index_items = Vec::with_capacity(windows.len());

    println!(
        "5. Streaming evaluation in batches of {} events across {} CPU threads...",
        BATCH_SIZE,
        rayon::current_num_threads()
    );

    for (batch_idx, chunk) in windows.chunks(BATCH_SIZE).enumerate() {
        let batch_results: Vec<Vec<TimestepRecord>> = chunk
            .par_iter()
            .map(|w| {
                let n_steps = ((w.t_end - w.t_start) / DT_STEP).ceil() as usize + 1;
                (0..n_steps)
                    .map(|j| {
                        let t = (w.t_start + (j as f64) * DT_STEP).min(w.t_end);
                        evaluate_timestep(t, &sc_spline, &sun_spline, &quad, &relief)
                    })
                    .collect()
            })
            .collect();

        let batch_start_step = ev_offset[batch_idx * BATCH_SIZE] as usize;
        let batch_step_count: usize = batch_results.iter().map(|v| v.len()).sum();

        let mut b_time = Vec::with_capacity(batch_step_count);
        let mut b_htp = Vec::with_capacity(batch_step_count);
        let mut b_stp = Vec::with_capacity(batch_step_count);
        let mut b_th = Vec::with_capacity(batch_step_count);
        let mut b_punatt = Vec::with_capacity(batch_step_count);
        let mut b_pblock = Vec::with_capacity(batch_step_count);
        let mut b_patm = Vec::with_capacity(batch_step_count);
        let mut b_clat = Vec::with_capacity(batch_step_count);
        let mut b_clon = Vec::with_capacity(batch_step_count);
        let mut b_rs = Vec::with_capacity(batch_step_count * 3);
        let mut b_rsun = Vec::with_capacity(batch_step_count * 3);
        let mut b_rtp = Vec::with_capacity(batch_step_count * 3);
        let mut b_sphi = Vec::with_capacity(batch_step_count * N_SHELLS);
        let mut b_sds = Vec::with_capacity(batch_step_count * N_SHELLS);
        let mut b_plat = Vec::with_capacity(batch_step_count * N_POLY_PTS);
        let mut b_plon = Vec::with_capacity(batch_step_count * N_POLY_PTS);

        for (w, steps) in chunk.iter().zip(batch_results.iter()) {
            for st in steps {
                b_time.push(st.time_sec);
                b_htp.push(st.h_tp_km);
                b_stp.push(st.s_tp_km);
                b_th.push(st.theta_sun_rad);
                b_punatt.push(st.phi_unatt);
                b_pblock.push(st.phi_blocked);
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
            }

            let regime_str = match w.regime {
                0 => "Ingress",
                1 => "Egress",
                _ => "Grazing",
            };
            let min_h = steps.iter().map(|s| s.h_tp_km).fold(f64::INFINITY, f64::min);
            let mean_rs = steps.iter().map(|s| Vector3::from(s.r_s_tod).norm()).sum::<f64>() / (steps.len() as f64);
            let track: Vec<[f64; 2]> = steps
                .iter()
                .step_by(WEB_STRIDE)
                .map(|s| [(s.centroid_lat_deg * 1e4).round() / 1e4, (s.centroid_lon_deg * 1e4).round() / 1e4])
                .collect();

            index_items.push(WebEventIndexItem {
                event_id: w.event_id,
                regime: regime_str,
                t_start_sec: w.t_start,
                t_end_sec: w.t_end,
                duration_sec: w.t_end - w.t_start,
                min_h_tp_km: (min_h * 1e3).round() / 1e3,
                mean_r_s_km: (mean_rs * 1e2).round() / 1e2,
                centroid_track: track,
            });

            let web_steps: Vec<WebStepDetail> = steps
                .iter()
                .step_by(WEB_STRIDE)
                .map(|s| WebStepDetail {
                    t: (s.time_sec * 1e3).round() / 1e3,
                    r_s: s.r_s_tod,
                    r_sun: s.r_sun_tod,
                    h_tp: (s.h_tp_km * 1e3).round() / 1e3,
                    s_tp: (s.s_tp_km * 1e2).round() / 1e2,
                    th_sun: s.theta_sun_rad,
                    p_unatt: (s.phi_unatt * 1e5).round() / 1e5,
                    p_block: (s.phi_blocked * 1e5).round() / 1e5,
                    p_atm: (s.phi_atm * 1e5).round() / 1e5,
                    c_lat: (s.centroid_lat_deg * 1e4).round() / 1e4,
                    c_lon: (s.centroid_lon_deg * 1e4).round() / 1e4,
                    s_phi: s.shell_phi.to_vec(),
                    s_ds: s.shell_slant_km.to_vec(),
                    poly: (0..N_POLY_PTS)
                        .step_by(2)
                        .map(|p| [s.poly_lat_deg[p], s.poly_lon_deg[p]])
                        .collect(),
                })
                .collect();

            let detail = WebEventDetail {
                event_id: w.event_id,
                regime: regime_str,
                t_start_sec: w.t_start,
                t_end_sec: w.t_end,
                steps: web_steps,
            };
            let json_path = format!("web_data/events/occ_{:04}.json", w.event_id);
            fs::write(json_path, serde_json::to_string(&detail)?)?;
        }

        let s_range = batch_start_step..(batch_start_step + batch_step_count);
        file.variable_mut("time_sec").unwrap().put_values(&b_time, s_range.clone())?;
        file.variable_mut("h_tp_km").unwrap().put_values(&b_htp, s_range.clone())?;
        file.variable_mut("s_tp_km").unwrap().put_values(&b_stp, s_range.clone())?;
        file.variable_mut("theta_sun_rad").unwrap().put_values(&b_th, s_range.clone())?;
        file.variable_mut("phi_unatt").unwrap().put_values(&b_punatt, s_range.clone())?;
        file.variable_mut("phi_blocked").unwrap().put_values(&b_pblock, s_range.clone())?;
        file.variable_mut("phi_atm").unwrap().put_values(&b_patm, s_range.clone())?;
        file.variable_mut("centroid_lat_deg").unwrap().put_values(&b_clat, s_range.clone())?;
        file.variable_mut("centroid_lon_deg").unwrap().put_values(&b_clon, s_range.clone())?;
        file.variable_mut("r_s_tod_km").unwrap().put_values(&b_rs, (s_range.clone(), ..))?;
        file.variable_mut("r_sun_tod_km").unwrap().put_values(&b_rsun, (s_range.clone(), ..))?;
        file.variable_mut("r_tp_tod_km").unwrap().put_values(&b_rtp, (s_range.clone(), ..))?;
        file.variable_mut("shell_phi").unwrap().put_values(&b_sphi, (s_range.clone(), ..))?;
        file.variable_mut("shell_slant_km").unwrap().put_values(&b_sds, (s_range.clone(), ..))?;
        file.variable_mut("footprint_lat_deg").unwrap().put_values(&b_plat, (s_range.clone(), ..))?;
        file.variable_mut("footprint_lon_deg").unwrap().put_values(&b_plon, (s_range, ..))?;

        println!(
            "   Completed {}/{} events...",
            (batch_idx * BATCH_SIZE + chunk.len()),
            windows.len()
        );
    }

    fs::write("web_data/events_index.json", serde_json::to_string(&index_items)?)?;
    println!("Done! Generated {} and web_data/ (with events_index.json).", OUTPUT_NC_PATH);
    Ok(())
}
