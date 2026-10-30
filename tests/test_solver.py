"""Exactness and determinism of the GPU solver.

The CPU baselines (baseline/, Rust: Dijkstra and the slab DP) mirror the GPU cost function operation by
operation, so on the same instance all three must return the same optimum to the bit and the same path.
"""
import copy
import os
import subprocess

import numpy as np
import pytest

from conftest import DEP, ROOT, SMALL
from splatter import DeviceWeather, GpuSolver, build_graph, prepare, resume, route_config
from splatter.evaluate import evaluate_track

_DW = {}


def device(weather):
    """One resident weather window per weather object (they are large)."""
    if id(weather) not in _DW:
        _DW.clear()
        _DW[id(weather)] = DeviceWeather(weather, nframes=600)
    return _DW[id(weather)]


def graph(weather, hour0, route="atl", **kw):
    cfg = route_config(route, **SMALL, **kw)
    return prepare(route, cfg, weather, hour0)[0]


def gpu(g, weather, hour0, wps, **kw):
    cost, pv, pt = GpuSolver(g, device(weather), hour0, wps, **kw).solve()
    return np.float32(cost), pv.tolist(), pt.tolist()


def bits(x):
    return int(np.float32(x).view(np.uint32))


def assert_same_as_cpu(rust_baseline, g, weather, hour0, wps, weights=None, rings=(False, True)):
    ref = None
    for ring in rings:
        c, pv, pt = gpu(g, weather, hour0, wps, weights=weights, ring=ring)
        if ref is None:
            ref = (c, pv, pt)
        assert (bits(c), pv, pt) == (bits(ref[0]), ref[1], ref[2]), f"ring={ring} differs"
    assert len(ref[1]) > 0, "no feasible route; the case does not exercise the solver"
    for mode in (("dp", "4"), ("dijkstra",)):
        r = rust_baseline(g, weather, hour0, wps, mode, weights)
        assert r["cost_bits"] == bits(ref[0]), f"{mode[0]}: {r['cost']} vs GPU {ref[0]}"
        assert (r["path_v"], r["path_t"]) == (ref[1], ref[2]), f"{mode[0]}: different path"
    return ref


ERA5_CASES = {
    "soft": dict(),
    "hard": dict(hard=True),
    "hard, binding limits": dict(hard=True, tws_max=18.0, hs_max=6.5),
    "soft, power ceiling": dict(p_max_kw=1100.0),
    "hard, power ceiling": dict(hard=True, p_max_kw=2000.0),
}


@pytest.mark.parametrize("case", ERA5_CASES)
@pytest.mark.parametrize("wps", [1, 0])
def test_era5_matches_cpu(era5, rust_baseline, case, wps):
    h0 = era5.hour_index(DEP)
    assert_same_as_cpu(rust_baseline, graph(era5, h0, **ERA5_CASES[case]), era5, h0, wps)


ENS_CASES = {
    "expected cost, soft": (dict(), None),
    "expected cost, soft, power ceiling": (dict(p_max_kw=1100.0), None),
    "control member, chance constraint": (dict(hard=True, eps=0.25, tws_max=18.0, hs_max=6.5), [1, 0, 0, 0]),
    "weighted, chance constraint, power ceiling": (dict(hard=True, eps=0.25, p_max_kw=2000.0), [0.4, 0.3, 0.2, 0.1]),
}


@pytest.mark.parametrize("case", ENS_CASES)
@pytest.mark.parametrize("wps", [1, 0])
def test_ensemble_matches_cpu(synthetic_ensemble, rust_baseline, case, wps):
    kw, weights = ENS_CASES[case]
    w = None if weights is None else np.array(weights, np.float32)
    assert_same_as_cpu(rust_baseline, graph(synthetic_ensemble, 0, **kw), synthetic_ensemble, 0, wps, w)


def test_deterministic(era5, synthetic_ensemble):
    h0 = era5.hour_index(DEP)
    for weather, hour0 in ((era5, h0), (synthetic_ensemble, 0)):
        g = graph(weather, hour0, hard=True)
        s = GpuSolver(g, device(weather), hour0, 1)
        runs = [s.solve() for _ in range(3)]
        for c, pv, pt in runs[1:]:
            assert bits(c) == bits(runs[0][0]) and np.array_equal(pv, runs[0][1]) and np.array_equal(pt, runs[0][2])


def _members(ens, idx):
    e = copy.copy(ens)
    e.wind, e.wave = ens.wind[idx], ens.wave[idx]
    return e


def test_member_weights(synthetic_ensemble):
    """Weight on member 0 alone gives that member's single-member optimum exactly; identical members
    under uniform weights give it up to rounding."""
    one = _members(synthetic_ensemble, [0])
    triple = _members(synthetic_ensemble, [0, 0, 0])
    g = graph(synthetic_ensemble, 0)
    c1, pv1, pt1 = gpu(g, one, 0, 1)
    c, pv, pt = gpu(g, synthetic_ensemble, 0, 1, weights=np.array([1, 0, 0, 0], np.float32))
    assert (bits(c), pv, pt) == (bits(c1), pv1, pt1)
    c3, pv3, pt3 = gpu(g, triple, 0, 1)
    assert (pv3, pt3) == (pv1, pt1) and abs(c3 / c1 - 1) < 1e-5


def test_chance_constraint_monotone(synthetic_ensemble):
    """Relaxing eps never raises the optimum; eps = 1 (every member may violate) is the unconstrained
    problem without penalty."""
    costs = []
    for eps in (0.0, 0.25, 0.5, 1.0):
        g = graph(synthetic_ensemble, 0, hard=True, eps=eps, tws_max=18.0, hs_max=6.5)
        costs.append(gpu(g, synthetic_ensemble, 0, 1)[0])
    assert all(a >= b for a, b in zip(costs, costs[1:])) and costs[0] > costs[-1], costs
    free = gpu(graph(synthetic_ensemble, 0, pen_kw=0.0, tws_max=18.0, hs_max=6.5), synthetic_ensemble, 0, 1)[0]
    assert bits(costs[-1]) == bits(free)


def test_curve_at_nominal_slot(era5):
    h0 = era5.hour_index(DEP)
    cfg = route_config("atl", **SMALL)
    g0 = prepare("atl", cfg, era5, h0)[0]
    gc = prepare("atl", cfg, era5, h0, arrive=(g0.T - 8, g0.T + 8))[0]
    c, pv, pt, curve = GpuSolver(gc, device(era5), h0, 1).solve(curve=True)
    assert bits(curve[8]) == bits(c) == bits(gpu(g0, era5, h0, 1)[0])
    assert np.isfinite(curve).all()


def test_hard_limits_hold_in_evaluation(era5):
    """With hard limits the route keeps them at every sub-step of the independent evaluator."""
    h0 = era5.hour_index(DEP)
    g = graph(era5, h0, hard=True)
    _, pv, pt = gpu(g, era5, h0, 1)
    r = evaluate_track(era5, h0, g.lat[pv], g.lon[pv], np.array(pt) * g.cfg.dt_h, 1)
    assert r["violation_h"] == 0 and r["max_wind_mps"] <= 20.0 and r["max_hs_m"] <= 7.0


def test_cost_matches_evaluator(era5):
    """On the production lattice, the solver's three-point edge cost is within 1% of the evaluator's 0.1 h
    integration of the same route."""
    h0 = era5.hour_index(DEP)
    g = prepare("atl", route_config("atl", hard=True), era5, h0)[0]
    for wps in (1, 0):
        c, pv, pt = gpu(g, era5, h0, wps)
        r = evaluate_track(era5, h0, g.lat[pv], g.lon[pv], np.array(pt) * g.cfg.dt_h, wps)
        assert abs(float(c) / 1000 / r["energy_mwh"] - 1) < 0.01


def test_rust_model_tests():
    """The Rust cost function agrees with the official SWOPP3 model (baseline/src/cost.rs tests)."""
    subprocess.run(["cargo", "test", "--release", "-q"], cwd=os.path.join(ROOT, "baseline"), check=True,
                   capture_output=True)


def gpu_fallback(g, weather, hour0, wps, **kw):
    s = GpuSolver(g, device(weather), hour0, wps, **kw)
    cost, pv, pt = s.solve()
    return np.float32(cost), np.float32(s.violation), pv.tolist(), pt.tolist()


FALLBACK_CASES = {  # (weather, config, weights); ERA5 has one member, the ensemble four
    "control, limits kept": ("era5", dict(safety="control"), None),
    "control, binding limits, power ceiling": ("era5", dict(safety="control", tws_max=18.0, hs_max=6.5,
                                                            p_max_kw=2000.0), None),
    "control, no route keeps the limits": ("era5", dict(safety="control", tws_max=12.0, hs_max=3.0), None),
    "mean energy, control safety, no route keeps the limits": ("ens", dict(safety="control", tws_max=15.0, hs_max=5.0), None),
    "share, eps 0.25": ("ens", dict(eps=0.25, tws_max=18.0, hs_max=6.5), [1, 0, 0, 0]),
    "share, no route keeps it, power ceiling": ("ens", dict(eps=0.0, tws_max=12.0, hs_max=3.0,
                                                            p_max_kw=1100.0), None),
    "control, voxel bound": ("era5", dict(safety="control", tws_max=18.0, hs_max=6.5, voxel=2), None),
    "control, voxel bound, no route keeps the limits": ("era5", dict(safety="control", tws_max=12.0, hs_max=3.0,
                                                                     voxel=1, voxel_dt_h=1.0), None),
    "share, eps 0.25, voxel bound": ("ens", dict(eps=0.25, tws_max=18.0, hs_max=6.5, voxel=2), [1, 0, 0, 0]),
    "share, voxel bound, no route keeps it": ("ens", dict(eps=0.0, tws_max=12.0, hs_max=3.0, voxel=2,
                                                          voxel_dt_h=0.25), None),
    "share, voxel bound, power ceiling on member 0": ("ens", dict(eps=0.25, tws_max=18.0, hs_max=6.5, voxel=2,
                                                                  p_max_kw=2000.0), [1, 0, 0, 0]),
    "share, voxel bound, no route keeps member 0's power ceiling": ("ens", dict(eps=0.25, tws_max=18.0, hs_max=6.5,
                                                                                voxel=2, p_max_kw=1300.0), None),
    "share, power in the share, no route keeps it": ("ens", dict(eps=0.25, tws_max=18.0, hs_max=6.5, voxel=2,
                                                                 p_max_kw=1300.0, share_power=True), None),
}


@pytest.mark.parametrize("case", FALLBACK_CASES)
def test_fallback_matches_cpu(era5, synthetic_ensemble, rust_baseline, case):
    """Limits with a fallback (lexicographic violation, energy): GPU (both table layouts) and the CPU slab
    DP agree on energy, violation and path to the bit."""
    name, kw, weights = FALLBACK_CASES[case]
    weather, h0 = (era5, era5.hour_index(DEP)) if name == "era5" else (synthetic_ensemble, 0)
    w = None if weights is None else np.array(weights, np.float32)
    g = graph(weather, h0, hard=True, fallback=True, **kw)
    ref = None
    for ring in (False, True):
        c, v, pv, pt = gpu_fallback(g, weather, h0, 1, weights=w, ring=ring)
        ref = ref or (c, v, pv, pt)
        assert (bits(c), bits(v), pv, pt) == (bits(ref[0]), bits(ref[1]), ref[2], ref[3]), f"ring={ring}"
    assert len(ref[2]) > 0 and np.isfinite(ref[0])
    r = rust_baseline(g, weather, h0, 1, ("dp", "4"), w)
    assert r["cost_bits"] == bits(ref[0]) and r["violation_bits"] == bits(ref[1]), (r["cost"], ref)
    assert (r["path_v"], r["path_t"]) == (ref[2], ref[3])
    assert (ref[1] > 0) == ("no route" in case), ref[1]


def track_excess(weather, h0, g, pv, pt, step_h=0.01):
    """Largest relative excess max(TWS / tws_max, Hs / hs_max) - 1 of member 0 along a path, sailed as the
    voxel bound assumes (positions linear in grid index between nodes, constant speed per edge), every step_h
    hours; float64, interpolated as the solvers do (bilinear in space, linear in time between frames)."""
    cfg, ws = g.cfg, weather.wscale
    f0, f1 = weather.frame_range(h0, h0 + pt[-1] * cfg.dt_h)  # only the frames the voyage needs
    U, V = (np.asarray(weather.wind[0][f0:f1, ..., c], np.float64) for c in (0, 1))
    H = np.asarray(weather.wave[0][f0:f1, ..., 0], np.float64)
    fh = weather.frame_h[f0:f1]
    worst = -np.inf
    for n in range(len(pv) - 1):
        u, v, t0, t1 = pv[n], pv[n + 1], pt[n] * cfg.dt_h, pt[n + 1] * cfg.dt_h
        f = np.linspace(0.0, 1.0, max(2, int(np.ceil((t1 - t0) / step_h)) + 1))
        fi = g.pfi[u] + f * (np.float64(g.pfi[v]) - g.pfi[u])
        fj = g.pfj[u] + f * (np.float64(g.pfj[v]) - g.pfj[u])
        hrs = h0 + t0 + f * (t1 - t0)
        k = np.clip(np.searchsorted(fh, hrs, side="right") - 1, 0, len(fh) - 2)
        at = (hrs - fh[k]) / (fh[k + 1] - fh[k])

        def lin(X, gi, gj):
            i0, j0 = np.floor(gi).astype(int), np.floor(gj).astype(int)
            a, b = gi - i0, gj - j0
            out = 0.0
            for dt, wt in ((0, 1 - at), (1, at)):
                out = out + wt * ((1 - a) * (1 - b) * X[k + dt, i0, j0] + (1 - a) * b * X[k + dt, i0, j0 + 1]
                                  + a * (1 - b) * X[k + dt, i0 + 1, j0] + a * b * X[k + dt, i0 + 1, j0 + 1])
            return out
        tws = np.hypot(lin(U, ws * fi, ws * fj), lin(V, ws * fi, ws * fj))
        worst = max(worst, float(np.max(np.maximum(tws / cfg.tws_max, lin(H, fi, fj) / cfg.hs_max) - 1)))
    return worst


@pytest.mark.parametrize("name", ["era5", "ens"])
def test_voxel_route_keeps_limits_along_track(era5, synthetic_ensemble, name):
    """With the voxel bound, a route planned within the limits keeps them all along its track (0.01 h
    sampling), where the sample-point check lets the same case through between its samples."""
    weather, h0 = (era5, era5.hour_index(DEP)) if name == "era5" else (synthetic_ensemble, 0)
    kw = dict(safety="control", tws_max=18.0, hs_max=6.5)
    out = {}
    for vox in (0, 2):
        g = graph(weather, h0, hard=True, fallback=True, voxel=vox, **kw)
        c, v, pv, pt = gpu_fallback(g, weather, h0, 1)
        out[vox] = (v, track_excess(weather, h0, g, pv, pt))
    assert out[2][0] == 0 and out[2][1] <= 1e-5, out
    assert out[0][0] == 0 and out[0][1] > 0, out  # the case exercises a gap between samples


def test_fallback_is_hard_optimum_when_feasible(synthetic_ensemble):
    """With a route that keeps the chance constraint, the fallback returns the hard-limit optimum exactly;
    without one, hard limits give no route and the fallback the least violation, which falls as eps grows."""
    kw = dict(tws_max=18.0, hs_max=6.5)
    w = np.array([1, 0, 0, 0], np.float32)
    hard = gpu(graph(synthetic_ensemble, 0, hard=True, eps=0.25, **kw), synthetic_ensemble, 0, 1, weights=w)
    c, v, pv, pt = gpu_fallback(graph(synthetic_ensemble, 0, hard=True, fallback=True, eps=0.25, **kw),
                                synthetic_ensemble, 0, 1, weights=w)
    assert v == 0 and (bits(c), pv, pt) == (bits(hard[0]), hard[1], hard[2])
    tight = dict(tws_max=12.0, hs_max=3.0)
    assert not np.isfinite(gpu(graph(synthetic_ensemble, 0, hard=True, eps=0.0, **tight), synthetic_ensemble, 0, 1)[0])
    viols = [gpu_fallback(graph(synthetic_ensemble, 0, hard=True, fallback=True, eps=e, **tight),
                          synthetic_ensemble, 0, 1)[1] for e in (0.0, 0.25, 0.5, 0.75)]
    assert all(a >= b for a, b in zip(viols, viols[1:])) and viols[0] > viols[-1] and viols[0] > 0, viols


RESUME_CASES = {  # (weather, config, weights): the two fallback modes
    "control, voxel bound": ("era5", dict(safety="control", tws_max=18.0, hs_max=6.5, voxel=2), None),
    "share, eps 0.25, voxel bound": ("ens", dict(eps=0.25, tws_max=18.0, hs_max=6.5, voxel=2), None),
}


@pytest.mark.parametrize("case", RESUME_CASES)
def test_resume_is_the_tail(era5, synthetic_ensemble, rust_baseline, case):
    """Re-planning on the same lattice (resume): from a node of an optimal route, with the same weather and
    arrival, the optimum is that route's tail (Bellman). From a point on one of its edges the ship sails on to
    the edge's end, and GPU (both table layouts) and CPU agree on that graph to the bit, also when that stretch
    is shorter than the slab width."""
    name, kw, weights = RESUME_CASES[case]
    weather, h0 = (era5, era5.hour_index(DEP)) if name == "era5" else (synthetic_ensemble, 0)
    cfg = route_config("atl", **SMALL, hard=True, fallback=True, **kw)
    base = build_graph("atl", cfg, weather)
    g = prepare("atl", cfg, weather, h0, resume(base, cfg, weather, base.T * cfg.dt_h, base.start))[0]
    c, v, pv, pt = gpu_fallback(g, weather, h0, 1, weights=weights)
    assert v == 0 and len(pv) > 4
    whole = [n for n in range(2, len(pv) - 1) if (pt[n] * cfg.dt_h) % 1 == 0 and (pt[n - 1] * cfg.dt_h) % 1 == 0]
    assert whole, pt
    n = whole[len(whole) // 2]
    for at in ("node", "edge", "edge end"):
        k = n if at == "node" else n - 1
        h1 = h0 + int(pt[k] * cfg.dt_h)
        hours = (g.T - pt[k]) * cfg.dt_h
        if at == "node":
            gr = resume(base, cfg, weather, hours, pv[n])
        else:
            u, w = pv[n - 1], pv[n]
            f = 0.4 if at == "edge" else 0.98  # near the end: a stretch shorter than the slab width
            pos = ((1 - f) * g.lat[u] + f * g.lat[w], (1 - f) * g.lon[u] + f * g.lon[w])
            gr = resume(base, cfg, weather, hours, w, u, pos)
        gr = prepare("atl", cfg, weather, h1, gr)[0]
        c1, v1, pv1, pt1 = gpu_fallback(gr, weather, h1, 1, weights=weights)
        if at == "node":
            assert v1 == 0 and (pv1, pt1) == (pv[n:], [t - pt[n] for t in pt[n:]]) and c1 < c
        else:
            assert pv1[:2] == [pv[n - 1], pv[n]] and np.isclose([gr.lat[pv1[0]], gr.lon[pv1[0]]], pos).all()
            if at == "edge end":  # the case exercises a first stretch shorter than the slab width
                assert gr.kmin[pv1[1]][list(gr.src[pv1[1]]).index(pv1[0])] < GpuSolver(gr, device(weather), h1, 1).S
            for ring in (False, True):
                assert gpu_fallback(gr, weather, h1, 1, weights=weights, ring=ring) == (c1, v1, pv1, pt1), ring
            r = rust_baseline(gr, weather, h1, 1, ("dp", "4"), weights)
            assert (r["cost_bits"], r["violation_bits"]) == (bits(c1), bits(v1))
            assert (r["path_v"], r["path_t"]) == (pv1, pt1)
