"""CuPy driver for the time-slab DAG relaxation (kernels.cu)."""
import math
import os
import time

import cupy as cp
import cupyx.scipy.ndimage
import numpy as np

from .voxel import footprint

HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = open(os.path.join(HERE, "kernels.cu")).read()
_MOD = {}
TCH = 64  # time indices per build_samples thread (kernels.cu)


def kernels(single=False, ring=True):
    """Compiled kernels; single: the variant specialised to one weather member (weight 1); ring=False:
    the variant for a full sample table (no wrap-around in the positions)."""
    key = (single, ring)
    if key not in _MOD:
        opts = ("--fmad=false", "-std=c++14", f"-DNMEM={int(single)}", f"-DRING={int(ring)}")
        m = cp.RawModule(code=_SRC, options=opts)
        _MOD[key] = tuple(m.get_function(n) for n in ("build_samples", "relax_slab", "fill_f32", "backtrack",
                                                      "node_excess", "voxel_reduce"))
    return _MOD[key]

_WS = {}


def _workspace(name, n, dtype):
    """Reusable device buffer of at least n elements. Per-solve sizes vary slightly from day to day;
    fresh allocations would pile up as cached blocks in CuPy's pool until GPU memory overflows (on
    WSL2 it then silently pages to host memory and kernels run ~10x slower)."""
    a = _WS.get(name)
    if a is None or a.size < n or a.dtype != dtype:
        _WS.pop(name, None)
        del a
        cp.get_default_memory_pool().free_all_blocks()
        _WS[name] = a = cp.empty(int(n * 1.1) + 1024, dtype)
    return a[:n]


def release_workspace():
    """Free the solver's cached device buffers (they are kept between solves)."""
    _WS.clear()
    cp.get_default_memory_pool().free_all_blocks()


PARAMS_DT = np.dtype([("V", "<i4"), ("DEG", "<i4"), ("T", "<i4"), ("R", "<i4"),
                      ("nlat", "<i4"), ("nlon", "<i4"), ("nframes", "<i4"), ("M", "<i4"),
                      ("nlat_w", "<i4"), ("nlon_w", "<i4"), ("wscale", "<f4"),
                      ("dt_h", "<f4"), ("wps", "<i4"), ("pen_kw", "<f4"), ("tws_max", "<f4"), ("hs_max", "<f4"),
                      ("p_max", "<f4"), ("hard", "<i4"), ("cmax", "<i4"), ("substep", "<i4"), ("fine_h", "<f4"),
                      ("lex", "<i4"), ("eps", "<f4"),
                      ("vox", "<i4"), ("vdtb", "<f4"), ("vnb", "<i4"), ("vni", "<i4"), ("vnj", "<i4"),
                      ("vi0", "<i4"), ("vj0", "<i4"), ("vr", "<i4"), ("spow", "<i4"),
                      ("NT", "<i8")], align=True)


def kernel_params(g, weather, wps, M, nframes, nlat, nlon, nlat_w, nlon_w, R):
    """The Params struct of kernels.cu for graph g (also written to exported instances)."""
    cfg = g.cfg
    p = np.zeros((), PARAMS_DT)
    p["V"], p["DEG"], p["T"], p["R"] = g.V, g.DEG, g.T2, R  # solved up to the last arrival slot
    p["nlat"], p["nlon"], p["nframes"], p["M"] = nlat, nlon, nframes, M
    p["nlat_w"], p["nlon_w"], p["wscale"] = nlat_w, nlon_w, weather.wscale
    p["dt_h"], p["wps"] = cfg.dt_h, int(wps)
    hard = cfg.hard and not cfg.fallback
    p["pen_kw"] = 0.0 if cfg.hard else cfg.pen_kw
    p["tws_max"], p["hs_max"], p["p_max"] = cfg.tws_max, cfg.hs_max, cfg.p_max_kw
    p["hard"] = int(hard)
    p["cmax"] = int(math.floor(cfg.eps * M + 1e-9)) if hard else M
    p["substep"] = int(hard and M == 1)
    p["fine_h"] = cfg.fine_h
    p["lex"] = cfg.lex_mode
    p["eps"] = cfg.eps
    p["spow"] = int(cfg.share_power)
    if cfg.voxel:
        (vi0, vj0, vni, vnj), *_ = voxel_footprint(g, weather.wscale)
        p["vox"], p["vdtb"], p["vni"], p["vnj"] = 1, cfg.voxel_dt_h, vni, vnj
        p["vnb"] = int(math.ceil(g.T2 * cfg.dt_h / cfg.voxel_dt_h - 1e-9))
        p["vi0"], p["vj0"], p["vr"] = vi0, vj0, cfg.voxel
    return p


def voxel_footprint(g, wscale):
    """splatter.voxel.footprint of graph g for its Config.voxel, cached on the graph."""
    key = (g.cfg.voxel, wscale)
    if getattr(g, "_vox_key", None) != key:
        g._vox, g._vox_key = footprint(g, wscale, g.cfg.voxel), key
    return g._vox


class DeviceWeather:
    """A window of frames of all members resident on the GPU: wind [M, nf, nlat_w, nlon_w, 2] and waves
    [M, nf, nlat, nlon, 3] from a splatter.weather.Weather. A year of hourly 0.25 deg wind does not fit
    on the card, so `ensure` slides the window forward as departures advance; `base` is its first frame."""

    def __init__(self, weather, nframes=2000, chunk=250):
        self.weather = weather
        F = weather.wind.shape[1]
        self.nf = min(nframes, F)
        self.chunk = chunk
        self.M = weather.M
        self.wind = cp.empty((self.M, self.nf) + weather.wind.shape[2:], cp.float32)
        self.wave = cp.empty((self.M, self.nf) + weather.wave.shape[2:], cp.float32)
        self.base = None
        self._ex = {}

    def exceed_masks(self, tws_max, hs_max, ht, hw, ha):
        """Grid cells of member 0 where a limit is exceeded within +-ht frames and +-hw (wind grid) / +-ha
        (wave grid) cells, as uint8 [frames, lat, lon] (kernels.cu edge_within_limits). Cached per window
        and size."""
        key = (self.base, tws_max, hs_max, ht, hw, ha)
        if key not in self._ex:
            self._ex = {k: v for k, v in self._ex.items() if k[0] == self.base}
            m1d = cupyx.scipy.ndimage.maximum_filter1d
            wind, wave = self.wind[0], self.wave[0]
            # small relative margin: float32 interpolation may round a hair above the largest corner value
            ew = (wind[..., 0] ** 2 + wind[..., 1] ** 2 > (tws_max * (1 - 1e-5)) ** 2).astype(cp.uint8)
            ea = (wave[..., 0] > hs_max * (1 - 1e-5)).astype(cp.uint8)
            out = []
            for m, (hi, hj) in ((ew, hw), (ea, ha)):
                for ax, h in enumerate((ht, hi, hj)):
                    m = m1d(m, 2 * h + 1, axis=ax, mode="nearest")
                out.append(m)
            self._ex[key] = tuple(out)
            cp.get_default_memory_pool().free_all_blocks()
        return self._ex[key]

    def ensure(self, h0, nh):
        """Make the frames covering hours [h0, h0 + nh - 1] resident."""
        w = self.weather
        f0, f1 = w.frame_range(h0, h0 + nh - 1)
        assert f1 - f0 <= self.nf, "voyage needs more frames than the resident window holds"
        if self.base is None or f0 < self.base or f1 > self.base + self.nf:
            self.base = min(f0, w.wind.shape[1] - self.nf)
            # member by member and in chunks of frames: CuPy stages each copy in pinned host memory and
            # keeps it pooled, which for a whole 51-member cycle would hold ~3 GB of host RAM
            for m in range(self.M):
                for i in range(0, self.nf, self.chunk):
                    sl = slice(self.base + i, self.base + min(i + self.chunk, self.nf))
                    self.wind[m, i:i + self.chunk] = cp.asarray(np.ascontiguousarray(w.wind[m, sl]))
                    self.wave[m, i:i + self.chunk] = cp.asarray(np.ascontiguousarray(w.wave[m, sl]))
            cp.get_default_memory_pool().free_all_blocks()  # drop the staging chunks
            cp.get_default_pinned_memory_pool().free_all_blocks()


class GpuSolver:
    def __init__(self, g, weather: DeviceWeather, hour0, wps, weights=None, ring=None, block=128):
        """hour0: departure, in hours after the weather's t0. weights: [M] member weights of the cost
        (default uniform: expected energy); a zero-weight member still counts for hard limits. ring: keep
        only the sample-table span the current slab reads, rebuilt slab by slab (default: with more than
        one member), instead of the whole table."""
        self.g = g
        self.w = weather
        cfg = g.cfg
        M = weather.M
        nh = int(np.ceil(g.T2 * cfg.dt_h)) + 2
        weather.ensure(hour0, nh)
        hfa, hfr, hfs = weather.weather.hour_table(hour0, nh, weather.base)
        self.hfa, self.hfr, self.hfs = cp.asarray(hfa), cp.asarray(hfr), cp.asarray(hfs)
        M_, nf, nlat, nlon, _ = weather.wave.shape
        _, _, nlat_w, nlon_w, _ = weather.wind.shape
        flat = lambda a, dt: cp.asarray(np.ascontiguousarray(a.reshape(-1), dtype=dt))
        self.src = flat(g.src, np.int32)
        self.emid = flat(g.emid, np.int32)
        self.elen = flat(g.elen, np.float32)
        self.pfi, self.pfj, self.ptsc = (flat(a, np.float32) for a in (g.pfi, g.pfj, g.ptsc))
        self.NP = len(g.pfi)
        self.ehx, self.ehy = flat(g.ehx, np.float32), flat(g.ehy, np.float32)
        live = g.src >= 0
        self.kmin_all = int(g.kmin[live].min())
        self.kmax_all = int(g.kmax[live].max())
        self.kmin, self.kmax = flat(g.kmin, np.int16), flat(g.kmax, np.int16)
        self.wlo, self.whi = flat(g.wlo, np.int32), flat(g.whi, np.int32)
        # slab width: the shortest edge duration, edges out of the start excluded (they leave at slot 0, final
        # before the first slab), so a short first stretch (lattice.resume) does not narrow every slab
        rest = live & (g.src != g.start)
        self.S = int(g.kmin[rest].min()) if rest.any() else self.kmin_all
        self.R = self.kmax_all + self.S + 1
        # sample table layout: entries per point (whole window, or a ring over the span one slab reads)
        self.ring = (M > 1) if ring is None else bool(ring)
        win = np.maximum(g.phi.astype(np.int64) - g.plo + 1, 0)
        plen = win.copy()
        if self.ring:
            plen[:g.V] = np.minimum(win[:g.V], self.kmax_all + self.S)
            plen[g.V:] = np.minimum(win[g.V:], 2 * self.S + self.kmax_all)
        plen = np.maximum(plen, 1)
        poff = np.concatenate([[0], np.cumsum(plen)[:-1]])
        self.NT = int(plen.sum())
        self.plo, self.phi = flat(g.plo, np.int32), flat(g.phi, np.int32)
        self.poff, self.plen = flat(poff, np.int64), flat(plen, np.int32)
        self.max_win = int(win.max())
        if weights is None:
            weights = np.full(M, 1.0 / M)
        weights = np.asarray(weights, np.float32)
        assert weights.shape == (M,) and (weights >= 0).all() and weights.sum() > 0
        self.W = cp.asarray(weights)
        # members whose weather the relaxation reads: all with hard limits or a member share counted at the
        # sample points, else those with weight and member 0 (its limits; with the voxel bound and power
        # outside the share, the share of the weather limits is in the bound grid)
        if (cfg.hard and not cfg.fallback) or (cfg.lex_mode == 2 and (cfg.share_power or not cfg.voxel)):
            mlist = np.arange(M)
        else:
            mlist = np.union1d(np.flatnonzero(weights), [0] if cfg.lex_mode else [])
        self.mlist = cp.asarray(mlist.astype(np.int32))
        p = kernel_params(g, weather.weather, wps, M, nf, nlat, nlon, nlat_w, nlon_w, self.R)
        p["NT"] = self.NT
        self.params = p
        self.block = block
        single = M == 1 and float(weights[0]) == 1.0
        self._build, self._relax, self._fill, self._back, self._node_excess, self._voxel_reduce = kernels(single, self.ring)
        if p["substep"]:
            # half extent of the longest edge (grid index) and duration (frames), plus interpolation support
            lv = g.src >= 0
            u = np.where(lv, g.src, 0)
            vv = np.broadcast_to(np.arange(g.V)[:, None], g.src.shape)
            ri = float(np.abs(g.pfi[u] - g.pfi[vv])[lv].max()) / 2
            rj = float(np.abs(g.pfj[u] - g.pfj[vv])[lv].max()) / 2
            fmin = float(np.diff(weather.weather.frame_h).min())  # hours per frame, at the finest
            ht = int(np.ceil(self.kmax_all * cfg.dt_h / 2 / fmin)) + 2
            ws = weather.weather.wscale
            hw = (int(np.ceil(ws * ri)) + 2, int(np.ceil(ws * rj)) + 2)
            ha = (int(np.ceil(ri)) + 2, int(np.ceil(rj)) + 2)
            self.dwind, self.dwave = weather.exceed_masks(cfg.tws_max, cfg.hs_max, ht, hw, ha)
            # per sub-step: bilinear corners lie within 1 cell of the nearest cell, frames f and f + 1
            self.swind, self.swave = weather.exceed_masks(cfg.tws_max, cfg.hs_max, 1, (1, 1), (1, 1))
        else:
            self.dwind = self.dwave = self.swind = self.swave = cp.zeros(1, cp.uint8)
        self._voxel_setup(mlist)
        self.SA = _workspace("SA", 4 * M * self.NT, cp.float32).reshape(M * self.NT, 4)
        self.SB = _workspace("SB", 2 * M * self.NT, cp.float32).reshape(M * self.NT, 2)
        self.E = _workspace("E", self.R * g.V, cp.float32)
        self.EV = _workspace("EV", self.R * g.V if p["lex"] else 1, cp.float32)
        self.violation = None
        self.pred = _workspace("pred", (g.T2 + 1) * g.V, cp.uint16)

    def _voxel_setup(self, mlist):
        """Voxel bound (Config.voxel): edge footprints (cached on the graph) and the bound grid VG, member 0's
        excess (safety "control") or the count of members exceeding (safety "share")."""
        g, cfg, p = self.g, self.g.cfg, self.params
        if not cfg.voxel:
            self.eoff = cp.zeros(1, cp.int32); self.pcell = cp.zeros(1, cp.int32)
            self.ps0 = self.ps1 = self.VG = cp.zeros(1, cp.float32)
            return
        _, eoff, cell, s0, s1 = voxel_footprint(g, self.w.weather.wscale)
        nb, vni, vnj = int(p["vnb"]), int(p["vni"]), int(p["vnj"])
        self.eoff, self.pcell = cp.asarray(eoff), cp.asarray(cell)
        self.ps0, self.ps1 = cp.asarray(s0), cp.asarray(s1)
        n_nodes, n_vox = (nb + 1) * (vni + 1) * (vnj + 1), nb * vni * vnj
        NX = _workspace("NX", n_nodes, cp.float32)
        self.VG = _workspace("VG", n_vox, cp.float32)
        self.VG.fill(0)
        for m in ([0] if cfg.lex_mode == 1 else range(self.w.M)):
            self._node_excess(((n_nodes + 255) // 256,), (256,), (p, np.int32(m), self.hfa, self.hfr, self.hfs,
                                                                 self.w.wind, self.w.wave, NX))
            self._voxel_reduce(((n_vox + 255) // 256,), (256,), (p, np.int32(cfg.lex_mode == 2), NX, self.VG))

    def _build_range(self, p0, np_, tau_lo, tau_hi):
        """Tabulate points [p0, p0 + np_) at time indices [tau_lo, tau_hi] (clipped to their windows)."""
        nch = max(1, -(-min(tau_hi - tau_lo + 1, self.max_win) // TCH))
        n = self.mlist.size * np_ * nch
        self._build(((n + 127) // 128,), (128,),
                    (self.params, self.mlist, np.int32(self.mlist.size), np.int32(p0), np.int32(np_), np.int32(nch),
                     np.int32(tau_lo), np.int32(tau_hi),
                     self.pfi, self.pfj, self.ptsc, self.plo, self.phi, self.poff, self.plen,
                     self.hfa, self.hfr, self.hfs, self.w.wind, self.w.wave, self.SA, self.SB))

    def solve(self, curve=False):
        """Optimal cost [kWh] and path (nodes, slots) for arrival at the nominal slot g.T; cost is inf and
        the path empty if no feasible route exists (hard limits). With a fallback (Config.fallback), the
        energy of the least-violation route; its violation is then in self.violation. With curve=True, also returns the
        optimal cost of arriving at every slot T1..T2 (inf where infeasible), recorded as each time slab
        completes: the slab's values are final then, before the ring buffer overwrites them."""
        g = self.g
        n = self.E.size
        self._fill(((n + 255) // 256,), (256,), (self.E, np.uint64(n), np.float32(3.0e38)))
        self.E[g.start * self.R] = 0.0  # slot 0
        lex = bool(self.params["lex"])
        if lex:
            self._fill(((n + 255) // 256,), (256,), (self.EV, np.uint64(n), np.float32(3.0e38)))
            self.EV[g.start * self.R] = 0.0
        self.pred[: g.V] = 0xFFFF
        V, BIG = g.V, 1 << 30
        if self.ring:
            self._build_range(0, V, 0, 0)  # departure slot
            mid_hi = -BIG
        else:
            self._build_range(0, self.NP, -BIG, BIG)
        S = self.S
        args_tail = (self.src, self.emid, self.elen, self.ehx, self.ehy, self.kmin, self.kmax,
                     self.wlo, self.whi, self.plo, self.poff, self.plen, self.SA, self.SB, self.W, self.E, self.EV,
                     self.pred,
                     self.pfi, self.pfj, self.hfa, self.hfr, self.hfs, self.w.wind, self.w.wave,
                     self.dwind, self.dwave, self.swind, self.swave,
                     self.eoff, self.pcell, self.ps0, self.ps1, self.VG)
        nthreads = g.V * S
        grid = ((nthreads + self.block - 1) // self.block,)
        arr = cp.full(g.T2 + 1, np.inf, cp.float32)
        arrv = cp.full(g.T2 + 1, np.inf, cp.float32)
        for t0 in range(1, g.T2 + 1, S):
            if self.ring:  # the time indices this slab adds: end nodes t, midpoints ts + t
                t1 = min(t0 + S - 1, g.T2)
                self._build_range(0, V, t0, t1)
                lo = max(mid_hi + 1, 2 * t0 - self.kmax_all)
                mid_hi = 2 * t1 - self.kmin_all
                self._build_range(V, self.NP - V, lo, mid_hi)
            self._relax(grid, (self.block,), (self.params, np.int32(t0), np.int32(S)) + args_tail)
            if t0 + S > g.T1:  # slab holds arrival slots: keep the target's final values
                ts = np.arange(max(t0, g.T1), min(t0 + S - 1, g.T2) + 1)
                arr[ts] = self.E[g.target * self.R + ts % self.R]
                if lex:
                    arrv[ts] = self.EV[g.target * self.R + ts % self.R]
        arr = arr.get()
        arr[arr >= 3.0e38] = np.inf
        if lex:  # violation [relative excess x h, or member share x h] of the optimum arriving at each slot
            arrv = arrv.get()
            arrv[arrv >= 3.0e38] = np.inf
            self.violation = float(arrv[g.T])
            self.violation_curve = arrv[g.T1:g.T2 + 1]
        cost, pv, pt = (float(arr[g.T]),) + self.path_at(g.T)
        return (cost, pv, pt, arr[g.T1:g.T2 + 1]) if curve else (cost, pv, pt)

    def path_at(self, t_arr):
        """Optimal path arriving at slot t_arr (after solve): node and slot arrays, empty if infeasible."""
        g = self.g
        path_v = cp.empty(g.Ns + 2, cp.int32)
        path_t = cp.empty(g.Ns + 2, cp.int32)
        nout = cp.zeros(1, cp.int32)
        self._back((1,), (1,), (self.params, np.int32(g.target), np.int32(t_arr), self.src, self.pred, path_v,
                               path_t, nout, np.int32(g.Ns + 2)))
        k = int(nout[0])
        pv, pt = path_v[:k].get()[::-1], path_t[:k].get()[::-1]
        if k == 0 or pv[0] != g.start or pt[0] != 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return pv, pt

    def timed_solve(self):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        res = self.solve()
        cp.cuda.Device().synchronize()
        return res, time.perf_counter() - t
