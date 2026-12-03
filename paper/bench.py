"""Speed and exactness, tools/bench.py of v0.1.0 with the paper's settings: 12 instances (Atlantic 4 departures,
Pacific 2, with and without sails) per limit mode. GPU median of 5 after a warm-up, against the Rust baseline on the
identical instance: Dijkstra (soft limits only; v0.1.0 has no fallback in Dijkstra) and the slab DP on 16 threads,
and on 1 thread for the first departure with sails.

    python paper/bench.py soft|voxel [routes] [--defer-dp1]   # -> out/paper_runs/bench_<mode>[_<routes>].json
With --defer-dp1 the 1-thread run is skipped and its instance kept, to run the baseline alone afterwards (the
Pacific voxel instance did not fit in host memory next to the Python process).
"""
import json
import os
import shutil
import statistics
import subprocess
import sys

import numpy as np

import common

mode = sys.argv[1]
routes = sys.argv[2].split(",") if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else ["atl", "pac"]
defer = "--defer-dp1" in sys.argv
route_config = common.use(mode)
from splatter.export import export_instance  # noqa: E402
from splatter.gpu_solver import DeviceWeather, GpuSolver  # noqa: E402
from splatter.lattice import ROUTES, prepare  # noqa: E402
from splatter.weather import Era5Region  # noqa: E402

BIN = f"{common.V010}/baseline/target/release/baseline"
INST = f"{common.OUT}/instances"
PLAN = {"atl": ["2024-01-15", "2024-04-15", "2024-07-15", "2024-10-15"], "pac": ["2024-01-15", "2024-07-15"]}


def run_cpu(path, *m):
    return json.loads(subprocess.run([BIN, path, *m], capture_output=True, text=True, check=True).stdout)


res, out = [], f"{common.OUT}/bench_{mode}{'' if len(routes) == 2 else '_' + '_'.join(routes)}.json"
for route in routes:
    dates = PLAN[route]
    grid = Era5Region(ROUTES[route][3])
    dw = DeviceWeather(grid)
    cfg = route_config(route)
    for di, date in enumerate(dates):
        for wps in (1, 0):
            h0 = grid.hour_index(date + "T12:00")
            g, _ = prepare(route, cfg, grid, h0)
            win = np.clip(g.whi - g.wlo + 1, 0, None)
            live = g.src >= 0
            n_edge_k = int((((g.kmax.astype(np.int64) - g.kmin + 1) * live).sum(1) * win).sum())
            s = GpuSolver(g, dw, h0, wps)
            s.solve()
            runs = [s.timed_solve() for _ in range(5)]
            (cost, pv, pt), _ = runs[0]
            rec = dict(route=route, date=date, wps=wps, mode=mode, V=g.V, DEG=g.DEG, T=g.T, states=int(win.sum()),
                       time_expanded_edges=n_edge_k, gpu_s=statistics.median(r[1] for r in runs),
                       gpu_s_all=[r[1] for r in runs], violation=s.violation,
                       gpu_deterministic=all(r[0][0] == cost and np.array_equal(r[0][1], pv)
                                             and np.array_equal(r[0][2], pt) for r in runs),
                       gpu_cost=float(cost), gpu_cost_bits=int(np.float32(cost).view(np.uint32)))
            path = f"{INST}/{route}_{date}_wps{wps}_{mode}"
            export_instance(path, g, grid, h0, wps)
            modes = ([("dijkstra",)] if mode == "soft" else []) + [("dp", "16")] + \
                ([("dp", "1")] if di == 0 and wps == 1 and not defer else [])
            for m in modes:
                r = run_cpu(path, *m)
                k = "_".join(m)
                rec[f"{k}_s"] = r["secs"]
                rec[f"{k}_bit_identical"] = r["cost_bits"] == rec["gpu_cost_bits"]
                rec[f"{k}_same_path"] = r["path_v"] == pv.tolist() and r["path_t"] == pt.tolist()
                rec[f"{k}_counters"] = {k2: v for k2, v in r.items()
                                        if k2 not in ("path_v", "path_t", "mode", "cost", "cost_bits", "secs")}
            if not (defer and di == 0 and wps == 1):
                shutil.rmtree(path)
            res.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if not k.endswith("counters")}), flush=True)
            json.dump(res, open(out, "w"), indent=1)
    del dw
