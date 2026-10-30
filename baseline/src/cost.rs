//! Edge cost function: an operation-by-operation mirror of router/kernels.cu so that CPU and GPU
//! produce bit-identical costs (no FMA contraction in Rust; only IEEE + - * / sqrt are used).
//!
//! Edge cost = composite trapezoid rule (weights 1/4, 1/2, 1/4) over power at three shared sample points (start node, edge
//! midpoint, end node). `build_samples` tabulates the weather once per (member, sample point, time
//! index); `edge_cost` then only reads the table. With an ensemble the cost is the member-weighted sum,
//! and hard limits are a pointwise chance constraint (at most cmax violating members per sample point).

use rayon::prelude::*;

pub const INF_COST: f32 = 3.0e38;
pub const NO_PRED: u16 = 0xFFFF;

const K_HULL: f32 = 4.134483888679617;
const K_AERO: f32 = 0.153125;
const K_WAVE: f32 = 11.139517721321859;
const K_SAIL: f32 = 0.85903125;
const COS_ONSET: f32 = 0.98480775301220806;
const SIN_ONSET: f32 = 0.17364817766693033;
const SAIL_NL: f32 = 0.15;
const NF: usize = 5; // interpolated per sample: u10, v10, swh, cos mwd, sin mwd
pub(crate) const NWI: usize = 2; // wind fields per cell (wind grid, wscale x the wave grid)
pub(crate) const NWA: usize = 3; // wave fields per cell (wave grid)

/// Degree-10 polynomial in x = sqrt((1 - c) / 2) for exp(-WAVE_DECAY * acos(c)^3)
/// (router/fit_wave_factor.py), highest degree first.
const WAVE_POLY: [f32; 11] = [
    18.80246925354004,
    -83.29104614257812,
    149.3550567626953,
    -147.18109130859375,
    91.7695083618164,
    -35.12371063232422,
    8.019221305847168,
    -3.4298839569091797,
    0.08224190771579742,
    -0.0025940649211406708,
    1.0000200271606445,
];

#[inline(always)]
pub fn wave_factor(c: f32) -> f32 {
    let c = c.max(-1.0).min(1.0);
    let x = ((1.0 - c) * 0.5).sqrt();
    let mut g = WAVE_POLY[0];
    for &p in &WAVE_POLY[1..] {
        g = g * x + p;
    }
    g.max(0.0)
}

/// Shaft power [kW] (before clamping at zero) from a tabulated sample a = (u10, v10, wave-from unit vector
/// east, north), b = (K_WAVE Hs^2, weather penalty or violation count); heading (hx, hy), speed vs,
/// hull = K_HULL vs^3, v15 = vs^1.5.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn sample_power(a: &[f32; 4], b: &[f32; 2], hx: f32, hy: f32, vs: f32, hull: f32, v15: f32, wps: bool) -> f32 {
    let wc = -a[0] * hx - a[1] * hy;
    let ws = a[1] * hx - a[0] * hy;
    let ux = wc + vs;
    let uy = ws.abs();
    let aws2 = ux * ux + uy * uy;
    let aws = aws2.sqrt();
    let aero = K_AERO * aws * ux * vs;
    let wave = b[0] * wave_factor(a[2] * hx + a[3] * hy) * v15;
    let mut p = hull + aero + wave;
    if wps && aws > 0.0 {
        let s = (uy * COS_ONSET - ux * SIN_ONSET) / aws;
        let thrust = K_SAIL * aws2 * (s + SAIL_NL * s * s * s) * vs;
        p = p - thrust.max(0.0);
    }
    p
}

/// Cost [kWh incl. penalty] of sailing an edge of length `len` [m] in `k` slots, from the table
/// entries of its start, midpoint and end samples (member m at m * tab.n + i); +inf if the edge breaks a
/// hard limit (mirror of the candidate evaluation in relax_slab, kernels.cu).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn edge_cost(tab: &Samples, lim: &Limits, weights: &[f32], i0: usize, i1: usize, i2: usize, k: i32, dt_h: f32, len: f32, hx: f32, hy: f32, wps: bool) -> f32 {
    let dur_h = k as f32 * dt_h;
    let vs = len / (dur_h * 3600.0);
    let hull = K_HULL * vs * vs * vs;
    let v15 = vs * vs.sqrt();
    let c = dur_h * 0.25;
    let mut acc = 0.0f32;
    let (mut n0, mut n1, mut n2) = (0i32, 0i32, 0i32);
    for (m, &wm) in weights.iter().enumerate() {
        if wm == 0.0 && !lim.hard {
            continue;
        }
        let o = m * tab.n;
        let (b0, b1, b2) = (&tab.b[o + i0], &tab.b[o + i1], &tab.b[o + i2]);
        let (mut v0, mut v1, mut v2) = (b0[1] > 0.0, b1[1] > 0.0, b2[1] > 0.0);
        if wm != 0.0 || (lim.hard && lim.p_max < INF_COST) {
            let g0 = sample_power(&tab.a[o + i0], b0, hx, hy, vs, hull, v15, wps);
            let g1 = sample_power(&tab.a[o + i1], b1, hx, hy, vs, hull, v15, wps);
            let g2 = sample_power(&tab.a[o + i2], b2, hx, hy, vs, hull, v15, wps);
            let (mut p0, mut p1, mut p2) = (g0.max(0.0), g1.max(0.0), g2.max(0.0));
            if lim.hard {
                v0 = v0 || g0 > lim.p_max;
                v1 = v1 || g1 > lim.p_max;
                v2 = v2 || g2 > lim.p_max;
            } else {
                p0 = p0 + b0[1];
                p1 = p1 + b1[1];
                p2 = p2 + b2[1];
                if lim.p_max < INF_COST {
                    if g0 > lim.p_max {
                        p0 = p0 + lim.pen_kw;
                    }
                    if g1 > lim.p_max {
                        p1 = p1 + lim.pen_kw;
                    }
                    if g2 > lim.p_max {
                        p2 = p2 + lim.pen_kw;
                    }
                }
            }
            acc = acc + wm * (p0 + 2.0 * p1 + p2);
        }
        if lim.hard {
            n0 += v0 as i32;
            n1 += v1 as i32;
            n2 += v2 as i32;
            if n0 > lim.cmax || n1 > lim.cmax || n2 > lim.cmax {
                return f32::INFINITY;
            }
        }
    }
    acc * c
}

/// Limits with a fallback (kernels.cu, lex): (violation, energy) of an edge. Violation: lex = 1, member 0's
/// relative excess max(TWS/tws_max, Hs/hs_max, P/p_max) - 1; lex = 2, the share of members violating a
/// limit above eps; positive part, integrated with the energy's trapezoid rule.
#[allow(clippy::too_many_arguments)]
pub fn edge_cost_lex(tab: &Samples, lim: &Limits, weights: &[f32], i0: usize, i1: usize, i2: usize, k: i32, dt_h: f32, len: f32, hx: f32, hy: f32, wps: bool) -> (f32, f32) {
    let dur_h = k as f32 * dt_h;
    let vs = len / (dur_h * 3600.0);
    let hull = K_HULL * vs * vs * vs;
    let v15 = vs * vs.sqrt();
    let c = dur_h * 0.25;
    let mut acc = 0.0f32;
    let mut vk = 0.0f32;
    let (mut n0, mut n1, mut n2) = (0i32, 0i32, 0i32);
    for (m, &wm) in weights.iter().enumerate() {
        let safety = (lim.lex == 2 && (lim.spow || !lim.vox)) || (lim.lex != 0 && m == 0);
        if wm == 0.0 && !safety {
            continue;
        }
        let o = m * tab.n;
        let (b0, b1, b2) = (&tab.b[o + i0], &tab.b[o + i1], &tab.b[o + i2]);
        let g0 = sample_power(&tab.a[o + i0], b0, hx, hy, vs, hull, v15, wps);
        let g1 = sample_power(&tab.a[o + i1], b1, hx, hy, vs, hull, v15, wps);
        let g2 = sample_power(&tab.a[o + i2], b2, hx, hy, vs, hull, v15, wps);
        let (p0, p1, p2) = (g0.max(0.0), g1.max(0.0), g2.max(0.0));
        if lim.lex == 2 {
            let sp = lim.spow;
            n0 += (b0[1] > 0.0 || (sp && g0 > lim.p_max)) as i32;
            n1 += (b1[1] > 0.0 || (sp && g1 > lim.p_max)) as i32;
            n2 += (b2[1] > 0.0 || (sp && g2 > lim.p_max)) as i32;
            if !sp && m == 0 {
                let x0 = (g0 / lim.p_max - 1.0).max(0.0);
                let x1 = (g1 / lim.p_max - 1.0).max(0.0);
                let x2 = (g2 / lim.p_max - 1.0).max(0.0);
                vk = (x0 + 2.0 * x1 + x2) * c;
            }
        } else if m == 0 {
            let x0 = b0[1].max(g0 / lim.p_max - 1.0).max(0.0);
            let x1 = b1[1].max(g1 / lim.p_max - 1.0).max(0.0);
            let x2 = b2[1].max(g2 / lim.p_max - 1.0).max(0.0);
            vk = (x0 + 2.0 * x1 + x2) * c;
        }
        acc = acc + wm * (p0 + 2.0 * p1 + p2);
    }
    if lim.lex == 2 {
        let fm = weights.len() as f32;
        let x0 = (n0 as f32 / fm - lim.eps).max(0.0);
        let x1 = (n1 as f32 / fm - lim.eps).max(0.0);
        let x2 = (n2 as f32 / fm - lim.eps).max(0.0);
        vk = (x0 + 2.0 * x1 + x2) * c + vk;
    }
    (vk, acc * c)
}

/// Wind [M, nframes, nlat_w, nlon_w, 2] and waves [M, nframes, nlat, nlon, 3] on grids sharing their
/// origin, wind index = wscale * wave index. A time `hrs` hours after departure sits at fraction
/// hfr[h] + hfs[h] (hrs - h) past frame hfa[h], h = floor(hrs) (Weather.hour_table, splatter/weather.py).
pub struct Weather<'a> {
    pub wind: &'a [f32],
    pub wave: &'a [f32],
    pub m: usize,
    pub nframes: usize,
    pub nlat: usize,
    pub nlon: usize,
    pub nlat_w: usize,
    pub nlon_w: usize,
    pub wscale: f32,
    pub hfa: &'a [i32],
    pub hfr: &'a [f32],
    pub hfs: &'a [f32],
}

impl Weather<'_> {
    #[inline(always)]
    pub(crate) fn frame_pos(&self, hrs: f32) -> (usize, f32) {
        let fh = hrs.floor();
        let h = fh as usize;
        (self.hfa[h] as usize, self.hfr[h] + self.hfs[h] * (hrs - fh))
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_grid<const NC: usize>(g: &[f32], nlat: usize, nlon: usize, f: usize, i0: usize, j0: usize, ai: f32, aj: f32, out: &mut [f32]) {
    let base = f * nlat * nlon * NC;
    let p00 = base + (i0 * nlon + j0) * NC;
    let p01 = p00 + NC;
    let p10 = p00 + nlon * NC;
    let p11 = p10 + NC;
    let (bi, bj) = (1.0 - ai, 1.0 - aj);
    for c in 0..NC {
        let a = g[p00 + c] * bj + g[p01 + c] * aj;
        let b = g[p10 + c] * bj + g[p11 + c] * aj;
        out[c] = a * bi + b * ai;
    }
}

/// Hard limits: true if TWS and Hs stay within the limits at the evaluator's sample points on the edge
/// (mirror of edge_within_limits in kernels.cu): midpoints of n = ceil(k dt / fine_h) sub-steps, positions
/// linear in grid index between the end nodes (fi0, fj0) -> (fi1, fj1), departure at slot ts.
#[allow(clippy::too_many_arguments)]
pub fn edge_within_limits(w: &Weather, lim: &Limits, dt_h: f32, fine_h: f32, fi0: f32, fj0: f32, fi1: f32, fj1: f32, ts: i32, k: i32) -> bool {
    let dur = k as f32 * dt_h;
    let n = ((dur / fine_h - 1.0e-4f32).ceil() as i32).max(1);
    let tws_max2 = lim.tws_max * lim.tws_max;
    for i in 0..n {
        let f = (i as f32 + 0.5) / n as f32;
        let (fi, fj) = (fi0 + (fi1 - fi0) * f, fj0 + (fj1 - fj0) * f);
        let hrs = (ts as f32 + f * k as f32) * dt_h;
        let (fa, at) = w.frame_pos(hrs);
        let (wfi, wfj) = (w.wscale * fi, w.wscale * fj);
        let (i0f, j0f, wi0f, wj0f) = (fi.floor(), fj.floor(), wfi.floor(), wfj.floor());
        let (i0, j0, wi0, wj0) = (i0f as usize, j0f as usize, wi0f as usize, wj0f as usize);
        let (ai, aj, wai, waj) = (fi - i0f, fj - j0f, wfi - wi0f, wfj - wj0f);
        let (mut a, mut b) = ([0.0f32; NWA], [0.0f32; NWA]);
        sample_grid::<NWI>(w.wind, w.nlat_w, w.nlon_w, fa, wi0, wj0, wai, waj, &mut a[..NWI]);
        sample_grid::<NWI>(w.wind, w.nlat_w, w.nlon_w, fa + 1, wi0, wj0, wai, waj, &mut b[..NWI]);
        let (u, v) = (a[0] + (b[0] - a[0]) * at, a[1] + (b[1] - a[1]) * at);
        if u * u + v * v > tws_max2 {
            return false;
        }
        sample_grid::<NWA>(w.wave, w.nlat, w.nlon, fa, i0, j0, ai, aj, &mut a);
        sample_grid::<NWA>(w.wave, w.nlat, w.nlon, fa + 1, i0, j0, ai, aj, &mut b);
        if a[0] + (b[0] - a[0]) * at > lim.hs_max {
            return false;
        }
    }
    true
}

pub struct Limits {
    pub pen_kw: f32, // soft limits: penalty [kW] per violated limit (0 with hard limits)
    pub tws_max: f32,
    pub hs_max: f32,
    pub p_max: f32,
    pub hard: bool,
    pub cmax: i32, // hard limits: violating members allowed per sample point
    pub lex: i32,  // limits with a fallback: 0 off, 1 member 0's relative excess, 2 member share above eps
    pub eps: f32,  // lex = 2: allowed share of violating members
    pub vox: bool, // the voxel bound checks TWS and Hs (voxel.rs); the samples then check power only
    pub spow: bool, // lex = 2: a member over p_max counts in the share (else member 0's excess over p_max adds)
}


/// Sample point geometry and time windows (see router/lattice.py).
pub struct Points<'a> {
    pub fi: &'a [f32],
    pub fj: &'a [f32],
    pub tsc: &'a [f32],
    pub lo: &'a [i32],
    pub hi: &'a [i32],
    pub off: &'a [i64],
}

/// Weather samples, member-major: member m, entry i at m * n + i.
pub struct Samples {
    pub a: Vec<[f32; 4]>,
    pub b: Vec<[f32; 2]>,
    pub n: usize,
}

/// Tabulate the weather of every member at every sample point p and time index tau in [lo[p], hi[p]]
/// (hours = tau * tsc[p]); mirror of build_samples in kernels.cu.
pub fn build_samples(w: &Weather, lim: &Limits, pts: &Points, n: usize) -> Samples {
    let np = pts.fi.len();
    let mut s = Samples { a: Vec::with_capacity(n * w.m), b: Vec::with_capacity(n * w.m), n };
    for m in 0..w.m {
        let wind = &w.wind[m * w.nframes * w.nlat_w * w.nlon_w * NWI..(m + 1) * w.nframes * w.nlat_w * w.nlon_w * NWI];
        let wave = &w.wave[m * w.nframes * w.nlat * w.nlon * NWA..(m + 1) * w.nframes * w.nlat * w.nlon * NWA];
        let rows = build_member(w, wind, wave, lim, pts, np);
        for (p, (ra, rb)) in rows.into_iter().enumerate() {
            assert_eq!((s.a.len() - m * n) as i64, pts.off[p]);
            s.a.extend(ra);
            s.b.extend(rb);
        }
        assert_eq!(s.a.len(), (m + 1) * n);
    }
    s
}

#[allow(clippy::type_complexity)]
fn build_member(w: &Weather, wind: &[f32], wave: &[f32], lim: &Limits, pts: &Points, np: usize) -> Vec<(Vec<[f32; 4]>, Vec<[f32; 2]>)> {
    (0..np)
        .into_par_iter()
        .map(|p| {
            let (lo, hi) = (pts.lo[p], pts.hi[p]);
            let cap = (hi - lo + 1).max(0) as usize;
            let (mut ra, mut rb) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
            let (fi, fj) = (pts.fi[p], pts.fj[p]);
            let (wfi, wfj) = (w.wscale * fi, w.wscale * fj);
            let (i0f, j0f, wi0f, wj0f) = (fi.floor(), fj.floor(), wfi.floor(), wfj.floor());
            let (i0, j0, wi0, wj0) = (i0f as usize, j0f as usize, wi0f as usize, wj0f as usize);
            let (ai, aj, wai, waj) = (fi - i0f, fj - j0f, wfi - wi0f, wfj - wj0f);
            let tws_max2 = lim.tws_max * lim.tws_max;
            let mut fa_cached = i64::MIN / 2;
            let (mut wa, mut wb) = ([0.0f32; NF], [0.0f32; NF]);
            for tau in lo..=hi {
                let (fau, at) = w.frame_pos(tau as f32 * pts.tsc[p]);
                let fa = fau as i64;
                if fa != fa_cached {
                    if fa == fa_cached + 1 {
                        wa = wb;
                    } else {
                        sample_grid::<NWI>(wind, w.nlat_w, w.nlon_w, fau, wi0, wj0, wai, waj, &mut wa[..NWI]);
                        sample_grid::<NWA>(wave, w.nlat, w.nlon, fau, i0, j0, ai, aj, &mut wa[NWI..]);
                    }
                    sample_grid::<NWI>(wind, w.nlat_w, w.nlon_w, fau + 1, wi0, wj0, wai, waj, &mut wb[..NWI]);
                    sample_grid::<NWA>(wave, w.nlat, w.nlon, fau + 1, i0, j0, ai, aj, &mut wb[NWI..]);
                    fa_cached = fa;
                }
                let mut x = [0.0f32; NF];
                for c in 0..NF {
                    x[c] = wa[c] + (wb[c] - wa[c]) * at;
                }
                // waves come FROM mwd: from-vector (east, north) = (sin mwd, cos mwd) = (x4, x3)
                let cn = (x[3] * x[3] + x[4] * x[4]).sqrt();
                let (mut de, mut dn) = (0.0f32, 1.0f32);
                if cn > 0.0 {
                    de = x[4] / cn;
                    dn = x[3] / cn;
                }
                // soft limits: penalty pen_kw per violated limit; hard limits: the number violated;
                // lex: the largest relative excess of TWS and Hs (positive part)
                let add = if lim.hard { 1.0f32 } else { lim.pen_kw };
                let mut pen = 0.0f32;
                let (mut tws2, mut hs) = (x[0] * x[0] + x[1] * x[1], x[2]);
                if lim.vox {
                    (tws2, hs) = (0.0, 0.0); // the voxel bound checks the weather limits
                }
                if lim.lex != 0 {
                    pen = (tws2.sqrt() / lim.tws_max).max(hs / lim.hs_max) - 1.0;
                    pen = pen.max(0.0);
                } else {
                    if tws2 > tws_max2 {
                        pen = pen + add;
                    }
                    if hs > lim.hs_max {
                        pen = pen + add;
                    }
                }
                ra.push([x[0], x[1], de, dn]);
                rb.push([K_WAVE * x[2] * x[2], pen]);
            }
            (ra, rb)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trig-free f32 formulation must agree with the official SWOPP3 model.
    #[test]
    fn matches_official_model() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // The wave factor polynomial has |error| < 1e-4 (absolute), so the deviation is bounded
        // by 1e-4 of the total power plus 1e-4 of the head-sea wave term K_WAVE Hs^2 v^1.5.
        let (mut max_rel, mut max_abs) = (0.0f64, 0.0f64);
        for _ in 0..200_000 {
            let tws = next() * 25.0;
            let twa = next() * 360.0 - 180.0;
            let hs = next() * 8.0;
            let mwa = next() * 360.0 - 180.0;
            let v = 1.0 + next() * 6.0;
            // heading north, (hx, hy) = (0, 1): wc = -v10, ws = -u10, cos(mwa) = wave-from north component
            let (tr, mr) = (twa.to_radians(), mwa.to_radians());
            let a = [(-tws * tr.sin()) as f32, (-tws * tr.cos()) as f32, mr.sin() as f32, mr.cos() as f32];
            let b = [K_WAVE * hs as f32 * hs as f32, 0.0];
            let vf = v as f32;
            let wave_scale = K_WAVE as f64 * hs * hs * v.powf(1.5);
            for wps in [true, false] {
                let ours = sample_power(&a, &b, 0.0, 1.0, vf, K_HULL * vf * vf * vf, vf * vf.sqrt(), wps).max(0.0) as f64;
                let theirs = if wps {
                    swopp3_performance_model::predict_with_wps(tws, twa, hs, mwa, v)
                } else {
                    swopp3_performance_model::predict_no_wps(tws, twa, hs, mwa, v)
                };
                let err = (ours - theirs).abs();
                max_abs = max_abs.max(err);
                max_rel = max_rel.max(err / (theirs.abs().max(50.0) + wave_scale));
            }
        }
        println!("vs official model: max abs deviation {max_abs:.3} kW, max relative (to power + wave scale) {max_rel:e}");
        assert!(max_rel < 1e-4, "{max_rel}");
    }

    #[test]
    fn wave_factor_accuracy() {
        let decay = 0.2893518518518519f64;
        let mut max_err = 0.0f64;
        for i in 0..=100_000 {
            let c = -1.0 + 2.0 * i as f64 / 100_000.0;
            let exact = (-decay * c.acos().powi(3)).exp();
            max_err = max_err.max((wave_factor(c as f32) as f64 - exact).abs());
        }
        println!("max abs error of wave factor: {max_err:e}");
        assert!(max_err < 1e-4, "{max_err}");
    }
}
