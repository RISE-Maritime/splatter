//! CPU baselines on the exact same time-expanded routing graph as the GPU solver.
//!
//!   baseline <instance_dir> dijkstra          binary-heap Dijkstra over (node, slot) states
//!   baseline <instance_dir> dp [threads]      time-slab DAG relaxation (GPU algorithm) on CPU cores
//!
//! Prints one JSON line: cost (and its f32 bit pattern), path, wall time, work counters.

mod cost;
mod voxel;

use cost::{build_samples, edge_cost, edge_cost_lex, edge_within_limits, Limits, Points, Samples, Weather, INF_COST, NO_PRED};
use rayon::prelude::*;
use voxel::{bound_grid, voxel_violation, Footprints, VoxGrid};
use serde::Deserialize;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct Header {
    #[serde(rename = "V")]
    v: usize,
    #[serde(rename = "DEG")]
    deg: usize,
    #[serde(rename = "T")]
    t: i32,
    start: usize,
    target: usize,
    nlat: usize,
    nlon: usize,
    nlat_w: usize,
    nlon_w: usize,
    nframes: usize,
    #[serde(rename = "M")]
    m: usize,
    wscale: f32,
    dt_h: f32,
    wps: i32,
    pen_kw: f32, // soft limits only (0 with hard limits), as the kernel parameters (splatter/gpu_solver.py)
    hard: i32,   // 1: limits are hard (at most cmax violating members per sample point)
    cmax: i32,
    substep: i32, // 1: hard limits with one member, also checked at the evaluator's sub-steps (edge_within_limits)
    fine_h: f32,
    tws_max: f32,
    hs_max: f32,
    p_max: f32,
    #[serde(default)]
    lex: i32, // limits with a fallback (kernels.cu): 0 off, 1 member 0's excess, 2 member share above eps
    #[serde(default)]
    eps: f32,
    #[serde(default)]
    vox: i32, // 1: the voxel bound checks TWS and Hs along each edge's track (Config.voxel, voxel.rs)
    #[serde(default)]
    vdtb: f32,
    #[serde(default)]
    vnb: usize,
    #[serde(default)]
    vni: usize,
    #[serde(default)]
    vnj: usize,
    #[serde(default)]
    vi0: i32,
    #[serde(default)]
    vj0: i32,
    #[serde(default)]
    vr: i32,
    #[serde(default)]
    spow: i32, // lex = 2: 1, a member over p_max counts in the share (Config.share_power)
    nsamples: usize,
}

struct Instance {
    h: Header,
    src: Vec<i32>,
    elen: Vec<f32>,
    emid: Vec<i32>,
    pfi: Vec<f32>,
    pfj: Vec<f32>,
    ptsc: Vec<f32>,
    plo: Vec<i32>,
    phi: Vec<i32>,
    poff: Vec<i64>,
    ehx: Vec<f32>,
    ehy: Vec<f32>,
    kmin: Vec<i16>,
    kmax: Vec<i16>,
    wlo: Vec<i32>,
    whi: Vec<i32>,
    wind: Vec<f32>,
    wave: Vec<f32>,
    hfa: Vec<i32>,
    hfr: Vec<f32>,
    hfs: Vec<f32>,
    weights: Vec<f32>,
    fp: Footprints,
}

fn read_bin<T: Copy + Default>(dir: &Path, name: &str) -> Vec<T> {
    let bytes = std::fs::read(dir.join(format!("{name}.bin"))).expect(name);
    let n = bytes.len() / std::mem::size_of::<T>();
    let mut out = vec![T::default(); n];
    // SAFETY: plain-old-data numeric types, little-endian host, sizes checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>());
    }
    out
}

impl Instance {
    fn load(dir: &Path) -> Self {
        let h: Header = serde_json::from_str(&std::fs::read_to_string(dir.join("header.json")).unwrap()).unwrap();
        Instance {
            src: read_bin(dir, "src"),
            elen: read_bin(dir, "elen"),
            emid: read_bin(dir, "emid"),
            pfi: read_bin(dir, "pfi"),
            pfj: read_bin(dir, "pfj"),
            ptsc: read_bin(dir, "ptsc"),
            plo: read_bin(dir, "plo"),
            phi: read_bin(dir, "phi"),
            poff: read_bin(dir, "poff"),
            ehx: read_bin(dir, "ehx"),
            ehy: read_bin(dir, "ehy"),
            kmin: read_bin(dir, "kmin"),
            kmax: read_bin(dir, "kmax"),
            wlo: read_bin(dir, "wlo"),
            whi: read_bin(dir, "whi"),
            wind: read_bin(dir, "wind"),
            wave: read_bin(dir, "wave"),
            hfa: read_bin(dir, "hfa"),
            hfr: read_bin(dir, "hfr"),
            hfs: read_bin(dir, "hfs"),
            weights: read_bin(dir, "weights"),
            fp: if h.vox != 0 {
                Footprints { eoff: read_bin(dir, "eoff"), cell: read_bin(dir, "pcell"), s0: read_bin(dir, "ps0"), s1: read_bin(dir, "ps1") }
            } else {
                Footprints { eoff: vec![], cell: vec![], s0: vec![], s1: vec![] }
            },
            h,
        }
    }

    /// Weather sample table for this instance (the solvers include this in their timing).
    fn samples(&self) -> Samples {
        let pts = Points { fi: &self.pfi, fj: &self.pfj, tsc: &self.ptsc, lo: &self.plo, hi: &self.phi, off: &self.poff };
        build_samples(&self.weather(), &self.limits(), &pts, self.h.nsamples)
    }

    /// Table index of sample point p at time index tau.
    #[inline(always)]
    fn sidx(&self, p: usize, tau: i32) -> usize {
        (self.poff[p] + (tau - self.plo[p]) as i64) as usize
    }

    /// Hard limits with one member: does edge u -> v, departing at ts, arriving at t, keep the limits at
    /// every sub-step?
    #[inline(always)]
    fn allowed(&self, w: &Weather, lim: &Limits, u: usize, v: usize, ts: i32, t: i32) -> bool {
        self.h.substep == 0
            || edge_within_limits(w, lim, self.h.dt_h, self.h.fine_h, self.pfi[u], self.pfj[u], self.pfi[v], self.pfj[v], ts, t - ts)
    }

    /// Edge cost departing u at ts, arriving at v (in-edge e) at t (+inf if it breaks a hard limit).
    #[inline(always)]
    fn cost(&self, tab: &Samples, lim: &Limits, e: usize, u: usize, v: usize, ts: i32, t: i32) -> f32 {
        let (i0, i1, i2) = (self.sidx(u, ts), self.sidx(self.emid[e] as usize, ts + t), self.sidx(v, t));
        edge_cost(tab, lim, &self.weights, i0, i1, i2, t - ts, self.h.dt_h, self.elen[e], self.ehx[e], self.ehy[e], self.h.wps != 0)
    }

    fn weather(&self) -> Weather<'_> {
        Weather {
            wind: &self.wind,
            wave: &self.wave,
            m: self.h.m,
            nframes: self.h.nframes,
            nlat: self.h.nlat,
            nlon: self.h.nlon,
            nlat_w: self.h.nlat_w,
            nlon_w: self.h.nlon_w,
            wscale: self.h.wscale,
            hfa: &self.hfa,
            hfr: &self.hfr,
            hfs: &self.hfs,
        }
    }

    fn limits(&self) -> Limits {
        Limits {
            pen_kw: self.h.pen_kw,
            tws_max: self.h.tws_max,
            hs_max: self.h.hs_max,
            p_max: self.h.p_max,
            hard: self.h.hard != 0,
            cmax: self.h.cmax,
            lex: self.h.lex,
            eps: self.h.eps,
            vox: self.h.vox != 0,
            spow: self.h.spow != 0,
        }
    }
}

struct Result {
    cost: f32,
    path: Vec<(usize, i32)>,
    secs: f64,
    counters: Vec<(&'static str, u64)>,
}

/// Dijkstra over time-expanded states s = t * V + v with lazy deletion; stops when (target, T) settles.
fn dijkstra(inst: &Instance) -> Result {
    let h = &inst.h;
    let (nv, deg) = (h.v, h.deg);
    let t0 = Instant::now();
    let tab = inst.samples();
    let (w, lim) = (inst.weather(), inst.limits());

    // forward adjacency from the in-edge lists: out[u] = [(v, e)]
    let mut out_start = vec![0usize; nv + 1];
    for e in 0..nv * deg {
        let u = inst.src[e];
        if u >= 0 {
            out_start[u as usize + 1] += 1;
        }
    }
    for i in 0..nv {
        out_start[i + 1] += out_start[i];
    }
    let mut fill = out_start.clone();
    let mut out_e = vec![0u32; out_start[nv]];
    for e in 0..nv * deg {
        let u = inst.src[e];
        if u >= 0 {
            out_e[fill[u as usize]] = e as u32;
            fill[u as usize] += 1;
        }
    }

    let nstates = nv * (h.t as usize + 1);
    let mut dist = vec![INF_COST; nstates];
    let mut pred = vec![NO_PRED; nstates];
    let mut done = vec![false; nstates];
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    let s0 = h.start;
    dist[s0] = 0.0;
    heap.push(Reverse((0f32.to_bits(), s0 as u32)));
    let goal = h.t as usize * nv + h.target;
    let (mut pops, mut settled, mut evals, mut pushes) = (0u64, 0u64, 0u64, 1u64);

    while let Some(Reverse((dbits, s))) = heap.pop() {
        pops += 1;
        let s = s as usize;
        if done[s] {
            continue;
        }
        done[s] = true;
        settled += 1;
        if s == goal {
            break;
        }
        let d = f32::from_bits(dbits);
        let (t, u) = ((s / nv) as i32, s % nv);
        for &e in &out_e[out_start[u]..out_start[u + 1]] {
            let e = e as usize;
            let v = e / deg;
            let (vlo, vhi) = (inst.wlo[v], inst.whi[v]);
            let (kmin, kmax) = (inst.kmin[e] as i32, inst.kmax[e] as i32);
            for k in kmin..=kmax {
                let t2 = t + k;
                if t2 < vlo || t2 > vhi {
                    continue;
                }
                let s2 = t2 as usize * nv + v;
                if done[s2] {
                    continue;
                }
                evals += 1;
                let nd = d + inst.cost(&tab, &lim, e, u, v, t, t2);
                if nd < dist[s2] && inst.allowed(&w, &lim, u, v, t, t2) {
                    dist[s2] = nd;
                    pred[s2] = (((e % deg) as u16) << 8) | k as u16;
                    heap.push(Reverse((nd.to_bits(), s2 as u32)));
                    pushes += 1;
                }
            }
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let path = backtrack(inst, &pred, nv);
    Result {
        cost: dist[goal],
        path,
        secs,
        counters: vec![("pops", pops), ("settled", settled), ("edge_evals", evals), ("pushes", pushes)],
    }
}

/// Slab width: the shortest edge duration, edges out of the start excluded (they leave at slot 0, which is
/// final before the first slab; gpu_solver.py).
fn slab_width(inst: &Instance) -> i32 {
    let live = |e: usize| inst.src[e] >= 0;
    let k = |out_of_start: bool| (0..inst.h.v * inst.h.deg)
        .filter(|&e| live(e) && (inst.src[e] as usize == inst.h.start) == out_of_start)
        .map(|e| inst.kmin[e] as i32).min();
    k(false).or(k(true)).unwrap()
}

/// Time-slab pull relaxation, parallel over (node, slot) within each slab (same as the CUDA kernel).
fn slab_dp(inst: &Instance) -> Result {
    let h = &inst.h;
    let (nv, deg) = (h.v, h.deg);
    let t0 = Instant::now();
    let tab = inst.samples();
    let (w, lim) = (inst.weather(), inst.limits());
    let live = |e: usize| inst.src[e] >= 0;
    let s_slab = slab_width(inst);
    let kmax_all = (0..nv * deg).filter(|&e| live(e)).map(|e| inst.kmax[e] as i32).max().unwrap();
    let r = (kmax_all + s_slab + 1) as usize;
    let mut ring = vec![INF_COST; r * nv];
    ring[h.start] = 0.0;
    let mut pred = vec![NO_PRED; nv * (h.t as usize + 1)];
    let mut evals_total = 0u64;

    let mut ts0 = 1;
    while ts0 <= h.t {
        let s = s_slab.min(h.t - ts0 + 1) as usize;
        let ring_ref = &ring;
        let pred_ref = &pred;
        let results: Vec<(f32, u16, u64)> = (0..s * nv)
            .into_par_iter()
            .map(|idx| {
                let v = idx % nv;
                let t = ts0 + (idx / nv) as i32;
                let mut best = INF_COST;
                let mut bp = NO_PRED;
                let mut evals = 0u64;
                if t >= inst.wlo[v] && t <= inst.whi[v] {
                    // seed with the winner for (v, t - S) (final, previous slab); see kernels.cu
                    let seed = if t - s_slab >= 0 { pred_ref[(t - s_slab) as usize * nv + v] } else { NO_PRED };
                    let mut order: Vec<(usize, i32, i32)> = Vec::with_capacity(deg + 1);
                    if seed != NO_PRED {
                        let (qs, ks) = ((seed >> 8) as usize, (seed & 0xFF) as i32);
                        order.push((qs, ks, ks));
                    }
                    for q in 0..deg {
                        order.push((q, i32::MIN, i32::MAX));
                    }
                    for (q, kl, kh) in order {
                        let e = v * deg + q;
                        let u = inst.src[e];
                        if u < 0 {
                            continue;
                        }
                        let u = u as usize;
                        let (ulo, uhi) = (inst.wlo[u], inst.whi[u]);
                        for k in ((inst.kmin[e] as i32).max(kl)..=(inst.kmax[e] as i32).min(kh)).rev() {
                            let ts = t - k;
                            if ts < ulo || ts > uhi {
                                continue;
                            }
                            let eu = ring_ref[(ts as usize % r) * nv + u];
                            if eu >= best {
                                continue;
                            }
                            evals += 1;
                            let cand = eu + inst.cost(&tab, &lim, e, u, v, ts, t);
                            if cand < best && inst.allowed(&w, &lim, u, v, ts, t) {
                                best = cand;
                                bp = ((q as u16) << 8) | k as u16;
                            }
                        }
                    }
                }
                (best, bp, evals)
            })
            .collect();
        for (idx, (best, bp, ev)) in results.into_iter().enumerate() {
            let v = idx % nv;
            let t = ts0 as usize + idx / nv;
            ring[(t % r) * nv + v] = best;
            pred[t * nv + v] = bp;
            evals_total += ev;
        }
        ts0 += s as i32;
    }
    let secs = t0.elapsed().as_secs_f64();
    let cost = ring[(h.t as usize % r) * nv + h.target];
    let path = backtrack(inst, &pred, nv);
    Result { cost, path, secs, counters: vec![("edge_evals", evals_total), ("slab", s_slab as u64)] }
}

/// slab_dp with limits with a fallback: the state cost is (violation, energy), ordered lexicographically
/// (kernels.cu, lex). Same seed-first order and strict improvement as slab_dp, so ties go the same way.
fn slab_dp_lex(inst: &Instance) -> Result {
    let h = &inst.h;
    let (nv, deg) = (h.v, h.deg);
    let t0 = Instant::now();
    let tab = inst.samples();
    let lim = inst.limits();
    let vg = VoxGrid { vdtb: h.vdtb, vnb: h.vnb, vni: h.vni, vnj: h.vnj, vi0: h.vi0, vj0: h.vj0, vr: h.vr };
    let bound = if h.vox != 0 { bound_grid(&inst.weather(), &vg, h.lex, h.tws_max, h.hs_max) } else { vec![] };
    let lex_ge = |a: (f32, f32), b: (f32, f32)| a.0 > b.0 || (a.0 == b.0 && a.1 >= b.1);
    let live = |e: usize| inst.src[e] >= 0;
    let s_slab = slab_width(inst);
    let kmax_all = (0..nv * deg).filter(|&e| live(e)).map(|e| inst.kmax[e] as i32).max().unwrap();
    let r = (kmax_all + s_slab + 1) as usize;
    let mut ring = vec![(INF_COST, INF_COST); r * nv];
    ring[h.start] = (0.0, 0.0);
    let mut pred = vec![NO_PRED; nv * (h.t as usize + 1)];
    let mut evals_total = 0u64;

    let mut ts0 = 1;
    while ts0 <= h.t {
        let s = s_slab.min(h.t - ts0 + 1) as usize;
        let ring_ref = &ring;
        let pred_ref = &pred;
        let results: Vec<((f32, f32), u16, u64)> = (0..s * nv)
            .into_par_iter()
            .map(|idx| {
                let v = idx % nv;
                let t = ts0 + (idx / nv) as i32;
                let mut best = (INF_COST, INF_COST);
                let mut bp = NO_PRED;
                let mut evals = 0u64;
                if t >= inst.wlo[v] && t <= inst.whi[v] {
                    let seed = if t - s_slab >= 0 { pred_ref[(t - s_slab) as usize * nv + v] } else { NO_PRED };
                    let mut order: Vec<(usize, i32, i32)> = Vec::with_capacity(deg + 1);
                    if seed != NO_PRED {
                        let (qs, ks) = ((seed >> 8) as usize, (seed & 0xFF) as i32);
                        order.push((qs, ks, ks));
                    }
                    for q in 0..deg {
                        order.push((q, i32::MIN, i32::MAX));
                    }
                    for (q, kl, kh) in order {
                        let e = v * deg + q;
                        let u = inst.src[e];
                        if u < 0 {
                            continue;
                        }
                        let u = u as usize;
                        let (ulo, uhi) = (inst.wlo[u], inst.whi[u]);
                        for k in ((inst.kmin[e] as i32).max(kl)..=(inst.kmax[e] as i32).min(kh)).rev() {
                            let ts = t - k;
                            if ts < ulo || ts > uhi {
                                continue;
                            }
                            let eu = ring_ref[(ts as usize % r) * nv + u];
                            if lex_ge(eu, best) {
                                continue;
                            }
                            // weather violation along the track (voxel bound), checked first as in kernels.cu
                            let mut vx = 0.0f32;
                            if h.vox != 0 {
                                vx = voxel_violation(&vg, &inst.fp, &bound, h.lex, h.m, h.eps, h.dt_h, e, ts, t - ts);
                                if lex_ge((eu.0 + vx, eu.1), best) {
                                    continue;
                                }
                            }
                            evals += 1;
                            let (i0, i1, i2) = (inst.sidx(u, ts), inst.sidx(inst.emid[e] as usize, ts + t), inst.sidx(v, t));
                            let (cv, ce) = edge_cost_lex(&tab, &lim, &inst.weights, i0, i1, i2, t - ts, h.dt_h, inst.elen[e], inst.ehx[e], inst.ehy[e], h.wps != 0);
                            let cand = (eu.0 + vx + cv, eu.1 + ce);
                            if !lex_ge(cand, best) {
                                best = cand;
                                bp = ((q as u16) << 8) | k as u16;
                            }
                        }
                    }
                }
                (best, bp, evals)
            })
            .collect();
        for (idx, (best, bp, ev)) in results.into_iter().enumerate() {
            let v = idx % nv;
            let t = ts0 as usize + idx / nv;
            ring[(t % r) * nv + v] = best;
            pred[t * nv + v] = bp;
            evals_total += ev;
        }
        ts0 += s as i32;
    }
    let secs = t0.elapsed().as_secs_f64();
    let (viol, cost) = ring[(h.t as usize % r) * nv + h.target];
    let path = backtrack(inst, &pred, nv);
    Result { cost, path, secs, counters: vec![("edge_evals", evals_total), ("violation_bits", viol.to_bits() as u64)] }
}

fn backtrack(inst: &Instance, pred: &[u16], nv: usize) -> Vec<(usize, i32)> {
    let h = &inst.h;
    let (mut v, mut t) = (h.target, h.t);
    let mut path = vec![(v, t)];
    loop {
        let bp = pred[t as usize * nv + v];
        if bp == NO_PRED {
            break;
        }
        let (q, k) = ((bp >> 8) as usize, (bp & 0xFF) as i32);
        v = inst.src[v * h.deg + q] as usize;
        t -= k;
        path.push((v, t));
    }
    path.reverse();
    path
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let mode = args.get(2).map(String::as_str).unwrap_or("dijkstra");
    if mode == "dp" {
        if let Some(n) = args.get(3) {
            rayon::ThreadPoolBuilder::new().num_threads(n.parse().unwrap()).build_global().unwrap();
        }
    }
    let inst = Instance::load(dir);
    let res = match mode {
        "dijkstra" if inst.h.lex != 0 => panic!("limits with a fallback (lex) are implemented in dp only"),
        "dijkstra" => dijkstra(&inst),
        "dp" if inst.h.lex != 0 => slab_dp_lex(&inst),
        "dp" => slab_dp(&inst),
        _ => panic!("unknown mode {mode}"),
    };
    let counters: Vec<String> = res.counters.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    let pv: Vec<String> = res.path.iter().map(|p| p.0.to_string()).collect();
    let pt: Vec<String> = res.path.iter().map(|p| p.1.to_string()).collect();
    println!(
        "{{\"mode\":\"{mode}\",\"threads\":{},\"cost\":{},\"cost_bits\":{},\"secs\":{},{},\"path_v\":[{}],\"path_t\":[{}]}}",
        rayon::current_num_threads(),
        res.cost,
        res.cost.to_bits(),
        res.secs,
        counters.join(","),
        pv.join(","),
        pt.join(",")
    );
}
