"""Energy against arrival time: one solve per departure gives the optimum for every arrival slot in a
window around the nominal passage time (GpuSolver.solve(curve=True)).

    python3 tools/arrival_curves.py [--days N] [--window-h 48]

Writes out/arrival/curves_<route>_wps<w>.npy ([departures, slots] MWh, solver objective), the matching
re-evaluated energies at a few arrival offsets, timing, and a check that the curve equals separate
fixed-arrival solves bit for bit (out/arrival/summary.json).
"""
import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from splatter.evaluate import evaluate_track  # noqa: E402
from splatter.weather import Era5Region  # noqa: E402
from splatter.gpu_solver import DeviceWeather, GpuSolver  # noqa: E402
from splatter.lattice import ROUTES, build_graph, prepare, route_config  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out/arrival")
EVAL_OFFSETS_H = (-24, -12, 0, 12, 24)   # arrival offsets re-evaluated with evaluate.py
CHECK_DAYS = (14, 105, 196, 288)         # departures used for the separate-solve check
CHECK_OFFSETS_H = (-48, -20.25, 0, 7.5, 48)


def with_T(g0, T):
    """The static graph with another nominal arrival slot."""
    g = copy.copy(g0)
    g.T = T
    return g


def main(days, window_h):
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for route in ("atl", "pac"):
        cfg = route_config(route)
        _, _, T_h, region = ROUTES[route]
        grid = Era5Region(region)
        dw = DeviceWeather(grid)
        g0 = build_graph(route, cfg, grid)
        w = int(round(window_h / cfg.dt_h))
        T1, T2 = g0.T - w, g0.T + w
        offs = (np.arange(T1, T2 + 1) - g0.T) * cfg.dt_h
        for wps in (1, 0):
            curves = np.full((len(days), T2 - T1 + 1), np.nan, np.float32)
            evals, t_curve, t_single, checks = [], [], [], []
            for i, day in enumerate(days):
                dep = datetime(2024, 1, 1, 12) + timedelta(days=day)
                h0 = grid.hour_index(dep.strftime("%Y-%m-%dT%H:%M"))
                g, _ = prepare(route, cfg, grid, h0, g0, arrive=(T1, T2))
                s = GpuSolver(g, dw, h0, wps)
                if i == 0:
                    s.solve(curve=True)  # warm-up
                t = time.perf_counter()
                cost, pv, pt, arr = s.solve(curve=True)
                t_curve.append(time.perf_counter() - t)
                curves[i] = arr / 1000
                ev = {}
                for oh in EVAL_OFFSETS_H:
                    ta = g0.T + int(round(oh / cfg.dt_h))
                    qv, qt = s.path_at(ta)
                    if len(qv):
                        ev[oh] = evaluate_track(grid, h0, g.lat[qv], g.lon[qv], qt * cfg.dt_h, wps)
                evals.append({str(k): dict(energy_mwh=v["energy_mwh"], violation_h=v["violation_h"])
                              for k, v in ev.items()})
                # nominal arrival alone, for the time comparison
                gs, _ = prepare(route, cfg, grid, h0, g0)
                t_single.append(GpuSolver(gs, dw, h0, wps).timed_solve()[1])
                if day in CHECK_DAYS:
                    for oh in CHECK_OFFSETS_H:
                        ta = g0.T + int(round(oh / cfg.dt_h))
                        gc, _ = prepare(route, cfg, grid, h0, with_T(g0, ta))
                        c2, pv2, pt2 = GpuSolver(gc, dw, h0, wps).solve()
                        qv, qt = s.path_at(ta)
                        checks.append(dict(day=day, offset_h=oh, curve=float(arr[ta - T1]), separate=c2,
                                           bit_identical=bool(np.float32(arr[ta - T1]) == np.float32(c2)),
                                           same_path=bool(np.array_equal(qv, pv2) and np.array_equal(qt, pt2))))
                print(f"[{route} wps{wps}] {dep:%Y-%m-%d} curve {t_curve[-1]:.3f}s single {t_single[-1]:.3f}s "
                      f"E(T0) {curves[i][w]:.1f} E(T0-24h) {curves[i][w - 96]:.1f} E(T0+24h) {curves[i][w + 96]:.1f}",
                      flush=True)
            np.save(f"{OUT}/curves_{route}_wps{wps}.npy", curves)
            summary[f"{route}_wps{wps}"] = dict(
                days=list(days), offsets_h=offs.tolist(), evals=evals, curve_s=t_curve, single_s=t_single,
                checks=checks, all_bit_identical=all(c["bit_identical"] for c in checks),
                all_same_path=all(c["same_path"] for c in checks))
            json.dump(summary, open(f"{OUT}/summary.json", "w"))
        del dw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=366)
    ap.add_argument("--window-h", type=float, default=48.0)
    a = ap.parse_args()
    main(range(a.days), a.window_h)
