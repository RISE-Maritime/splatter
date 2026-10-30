"""Run the 8 benchmark cases for all 366 departures of 2024.

Optimised cases (*_opt_*) use the GPU time-slab DAG solver; great-circle cases (*_gc_*) sail the great circle
at constant speed. Every reported KPI comes from the independent fine-step re-evaluation (evaluate.py).
Per case: out/benchmark/<case>.csv (one row per departure) and tracks/<case>/<YYYYMMDD>.csv.

--hard makes the limits hard constraints; a departure with no route that keeps them is re-solved with the
soft penalty (recorded as a fallback). Outputs go to out/benchmark_hard instead of out/benchmark.
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from splatter.evaluate import evaluate_track, great_circle_track  # noqa: E402
from splatter.weather import Era5Region  # noqa: E402
from splatter.gpu_solver import DeviceWeather, GpuSolver  # noqa: E402
from splatter.lattice import ROUTES, build_graph, prepare, route_config  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
CASES = {  # case -> (route, optimised, wps)
    "atl_opt_sails": ("atl", True, 1), "atl_opt_nosails": ("atl", True, 0),
    "atl_gc_sails": ("atl", False, 1), "atl_gc_nosails": ("atl", False, 0),
    "pac_opt_sails": ("pac", True, 1), "pac_opt_nosails": ("pac", True, 0),
    "pac_gc_sails": ("pac", False, 1), "pac_gc_nosails": ("pac", False, 0),
}
FMT = "%Y-%m-%d %H:%M:%S"


def write_track(path, dep, lat, lon, hours):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "lat_deg", "lon_deg"])
        for la, lo, h in zip(lat, lon, hours):
            lo = (lo + 180.0) % 360.0 - 180.0
            w.writerow([(dep + timedelta(hours=float(h))).strftime(FMT), f"{la:.5f}", f"{lo:.5f}"])


def run_route(route, days, out, hard=False):
    cfg = route_config(route, hard=hard)
    A, B, T_h, region = ROUTES[route]
    grid = Era5Region(region)
    t = time.perf_counter()
    dw = DeviceWeather(grid)
    dw.ensure(grid.hour_index("2024-01-01T12:00"), dw.nf)
    print(f"[{route}] weather window on GPU: wind {dw.wind.shape}, waves {dw.wave.shape} "
          f"in {time.perf_counter() - t:.1f}s", flush=True)
    g0 = build_graph(route, cfg, grid)
    cases = [c for c, v in CASES.items() if v[0] == route]
    rows = {c: [] for c in cases}
    timing = []
    for c in cases:
        os.makedirs(f"{out}/tracks/{c}", exist_ok=True)
    gc_lat, gc_lon, gc_h = great_circle_track(A, B, T_h)
    for day in days:
        dep = datetime(2024, 1, 1, 12) + timedelta(days=day)
        h0 = grid.hour_index(dep.strftime("%Y-%m-%dT%H:%M"))
        tp = time.perf_counter()
        g, _ = prepare(route, cfg, grid, h0, g0)
        t_prep = time.perf_counter() - tp
        g_soft = None
        for c in cases:
            _, optimised, wps = CASES[c]
            if optimised:
                (cost, pv, pt), t_gpu = GpuSolver(g, dw, h0, wps).timed_solve()
                fallback = not np.isfinite(cost)
                if fallback:  # no route keeps the limits: disregard them (soft penalty)
                    if g_soft is None:
                        g_soft, _ = prepare(route, route_config(route), grid, h0, g0)
                    (cost, pv, pt), t2 = GpuSolver(g_soft, dw, h0, wps).timed_solve()
                    t_gpu += t2
                lat, lon, hrs = g.lat[pv], g.lon[pv], pt * cfg.dt_h
                timing.append(dict(case=c, day=day, gpu_s=t_gpu, prep_s=t_prep, solver_mwh=cost / 1000,
                                   fallback=fallback))
            else:
                lat, lon, hrs = gc_lat, gc_lon, gc_h
            r = evaluate_track(grid, h0, lat, lon, hrs, wps)
            fn = f"tracks/{c}/{dep:%Y%m%d}.csv"
            write_track(f"{out}/{fn}", dep, lat, lon, hrs)
            rows[c].append(dict(departure_time_utc=dep.strftime(FMT),
                                arrival_time_utc=(dep + timedelta(hours=T_h)).strftime(FMT),
                                energy_mwh=round(r["energy_mwh"], 4), max_wind_mps=round(r["max_wind_mps"], 3),
                                max_hs_m=round(r["max_hs_m"], 3),
                                sailed_distance_nm=round(float(r["sailed_distance_nm"]), 2), track_file=fn,
                                _violation_h=round(r["violation_h"], 2),
                                _fallback=bool(optimised and timing[-1]["fallback"])))
        last = timing[-1]
        print(f"[{route}] {dep:%Y-%m-%d} prep {t_prep:.2f}s gpu {last['gpu_s']:.3f}s "
              + " ".join(f"{c}={rows[c][-1]['energy_mwh']:.1f}" for c in cases), flush=True)
    for c in cases:
        with open(f"{out}/{c}.csv", "w", newline="") as f:
            keys = [k for k in rows[c][0] if not k.startswith("_")]
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows[c])
        json.dump([r["_violation_h"] for r in rows[c]], open(f"{out}/violations_{c}.json", "w"))
        json.dump([r["_fallback"] for r in rows[c]], open(f"{out}/fallback_{c}.json", "w"))
    json.dump(timing, open(f"{out}/timing_{route}.json", "w"), indent=0)
    del dw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="atl,pac")
    ap.add_argument("--days", type=int, default=366)
    ap.add_argument("--hard", action="store_true", help="hard limits, soft fallback")
    a = ap.parse_args()
    out = f"{ROOT}/benchmark_hard" if a.hard else f"{ROOT}/benchmark"
    os.makedirs(out, exist_ok=True)
    for r in a.routes.split(","):
        run_route(r, range(a.days), out, a.hard)
