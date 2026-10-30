//! Voxel bound of the weather limits along each edge's track (mirror of node_excess, voxel_reduce and
//! voxel_violation in kernels.cu; splatter/voxel.py builds the edge footprints).

use crate::cost::{sample_grid, Weather, INF_COST, NWA, NWI};
use rayon::prelude::*;

/// Refined space-time grid: vnb time bins of vdtb hours from departure, vni x vnj cells of the wind grid
/// refined vr times, origin (vi0, vj0) in wind grid index.
pub struct VoxGrid {
    pub vdtb: f32,
    pub vnb: usize,
    pub vni: usize,
    pub vnj: usize,
    pub vi0: i32,
    pub vj0: i32,
    pub vr: i32,
}

/// Member m's largest relative excess max(TWS / tws_max, Hs / hs_max) - 1 at every node of the grid.
fn node_excess(w: &Weather, vg: &VoxGrid, m: usize, tws_max: f32, hs_max: f32) -> Vec<f32> {
    let (na, nb) = (vg.vni + 1, vg.vnj + 1);
    let wind = &w.wind[m * w.nframes * w.nlat_w * w.nlon_w * NWI..];
    let wave = &w.wave[m * w.nframes * w.nlat * w.nlon * NWA..];
    (0..(vg.vnb + 1) * na * nb)
        .into_par_iter()
        .map(|idx| {
            let (n, rem) = (idx / (na * nb), idx % (na * nb));
            let wfi = vg.vi0 as f32 + (rem / nb) as f32 / vg.vr as f32;
            let wfj = vg.vj0 as f32 + (rem % nb) as f32 / vg.vr as f32;
            let (fi, fj) = (wfi / w.wscale, wfj / w.wscale);
            let wi0 = (wfi.floor() as i32).min(w.nlat_w as i32 - 2);
            let wj0 = (wfj.floor() as i32).min(w.nlon_w as i32 - 2);
            let i0 = (fi.floor() as i32).min(w.nlat as i32 - 2);
            let j0 = (fj.floor() as i32).min(w.nlon as i32 - 2);
            let (wai, waj) = (wfi - wi0 as f32, wfj - wj0 as f32);
            let (ai, aj) = (fi - i0 as f32, fj - j0 as f32);
            let (wi0, wj0, i0, j0) = (wi0 as usize, wj0 as usize, i0 as usize, j0 as usize);
            let (fa, at) = w.frame_pos(n as f32 * vg.vdtb);
            let (mut x, mut y) = ([0.0f32; NWI + NWA], [0.0f32; NWI + NWA]);
            sample_grid::<NWI>(wind, w.nlat_w, w.nlon_w, fa, wi0, wj0, wai, waj, &mut x[..NWI]);
            sample_grid::<NWA>(wave, w.nlat, w.nlon, fa, i0, j0, ai, aj, &mut x[NWI..]);
            sample_grid::<NWI>(wind, w.nlat_w, w.nlon_w, fa + 1, wi0, wj0, wai, waj, &mut y[..NWI]);
            sample_grid::<NWA>(wave, w.nlat, w.nlon, fa + 1, i0, j0, ai, aj, &mut y[NWI..]);
            let u = x[0] + (y[0] - x[0]) * at;
            let v = x[1] + (y[1] - x[1]) * at;
            let h = x[2] + (y[2] - x[2]) * at;
            ((u * u + v * v).sqrt() / tws_max).max(h / hs_max) - 1.0
        })
        .collect()
}

/// The bound grid [vnb, vni, vnj]: with one member (lex = 1) the positive part of member 0's voxel maximum;
/// with a member share (lex = 2) the number of members whose voxel maximum is positive.
pub fn bound_grid(w: &Weather, vg: &VoxGrid, lex: i32, tws_max: f32, hs_max: f32) -> Vec<f32> {
    let (na, nb) = (vg.vni + 1, vg.vnj + 1);
    let mut out = vec![0.0f32; vg.vnb * vg.vni * vg.vnj];
    let members: Vec<usize> = if lex == 1 { vec![0] } else { (0..w.m).collect() };
    for m in members {
        let nx = node_excess(w, vg, m, tws_max, hs_max);
        out.par_iter_mut().enumerate().for_each(|(idx, o)| {
            let (n, rem) = (idx / (vg.vni * vg.vnj), idx % (vg.vni * vg.vnj));
            let (a, b) = (rem / vg.vnj, rem % vg.vnj);
            let mut x = -INF_COST;
            for dn in 0..2 {
                for da in 0..2 {
                    for db in 0..2 {
                        x = x.max(nx[((n + dn) * na + a + da) * nb + b + db]);
                    }
                }
            }
            if lex == 2 {
                *o += if x > 0.0 { 1.0 } else { 0.0 };
            } else {
                *o = x.max(0.0);
            }
        });
    }
    out
}

/// Edge footprints: pieces eoff[e]..eoff[e + 1], each a cell of the refined grid and the fractions [s0, s1]
/// of the edge spent in it.
pub struct Footprints {
    pub eoff: Vec<i32>,
    pub cell: Vec<i32>,
    pub s0: Vec<f32>,
    pub s1: Vec<f32>,
}

/// Violation of the weather limits along edge e departing at slot ts in k slots (kernels.cu voxel_violation).
#[allow(clippy::too_many_arguments)]
pub fn voxel_violation(vg: &VoxGrid, fp: &Footprints, bound: &[f32], lex: i32, m: usize, eps: f32, dt_h: f32, e: usize, ts: i32, k: i32) -> f32 {
    let mut acc = 0.0f32;
    let ncell = vg.vni * vg.vnj;
    for p in fp.eoff[e] as usize..fp.eoff[e + 1] as usize {
        let t0 = (ts as f32 + fp.s0[p] * k as f32) * dt_h;
        let t1 = (ts as f32 + fp.s1[p] * k as f32) * dt_h;
        let mut b = ((t0 / vg.vdtb).floor() as i32).min(vg.vnb as i32 - 1);
        loop {
            let bs = b as f32 * vg.vdtb;
            let be = (b + 1) as f32 * vg.vdtb;
            let lo = t0.max(bs);
            let hi = t1.min(be);
            if hi > lo {
                let g = bound[b as usize * ncell + fp.cell[p] as usize];
                let x = if lex == 2 { (g / m as f32 - eps).max(0.0) } else { g };
                acc = acc + (hi - lo) * x;
            }
            if be >= t1 || b + 1 >= vg.vnb as i32 {
                break;
            }
            b += 1;
        }
    }
    acc
}
