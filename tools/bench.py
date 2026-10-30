"""Benchmark: GPU time-slab DAG solver vs CPU Dijkstra (and CPU slab-DP) on identical instances.

For each instance the optimum must agree bit-for-bit between all solvers."""
import json
import os
import statistics
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from splatter.export import export_instance  # noqa: E402
from splatter.weather import Era5Region  # noqa: E402
from splatter.gpu_solver import DeviceWeather, GpuSolver  # noqa: E402
from splatter.lattice import ROUTES, prepare, route_config  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = f"{ROOT}/baseline/target/release/baseline"
INST = f"{ROOT}/out/instances"
PLAN = {
    "atl": ["2024-01-15", "2024-04-15", "2024-07-15", "2024-10-15"],
    "pac": ["2024-01-15", "2024-07-15"],
}


def run_cpu(path, *mode):
    out = subprocess.run([BIN, path, *mode], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main():
    results = []
    out_file = f"{ROOT}/out/bench.json"
    for route, dates in PLAN.items():
        A, B, T_h, region = ROUTES[route]
        grid = Era5Region(region)
        dw = DeviceWeather(grid)
        # hard limits (with the sub-step check) on the first departure, with sails
        runs_plan = [(di, date, wps, False) for di, date in enumerate(dates) for wps in (1, 0)]
        runs_plan.insert(1, (0, dates[0], 1, True))
        for di, date, wps, hard in runs_plan:
            cfg = route_config(route, hard=hard)
            h0 = grid.hour_index(date + "T12:00")
            g, _ = prepare(route, cfg, grid, h0)
            win = np.clip(g.whi - g.wlo + 1, 0, None)
            live = g.src >= 0
            n_edge_k = int((((g.kmax.astype(np.int64) - g.kmin + 1) * live).sum(1) * win).sum())
            s = GpuSolver(g, dw, h0, wps)
            s.solve()  # warm-up (JIT + caches)
            runs = [s.timed_solve() for _ in range(5)]
            (cost, pv, pt), _ = runs[0]
            deterministic = all(r[0][0] == cost and np.array_equal(r[0][1], pv) and np.array_equal(r[0][2], pt)
                                for r in runs)
            gpu_s = statistics.median(r[1] for r in runs)
            path = f"{INST}/{route}_{date}_wps{wps}{'_hard' if hard else ''}"
            export_instance(path, g, grid, h0, wps)
            rec = dict(route=route, date=date, wps=wps, hard=hard, V=g.V, DEG=g.DEG, T=g.T, states=int(win.sum()),
                       time_expanded_edges=n_edge_k, gpu_s=gpu_s, gpu_deterministic=deterministic,
                       gpu_cost=cost, gpu_cost_bits=int(np.float32(cost).view(np.uint32)))
            modes = [("dijkstra",), ("dp", "16")] + ([("dp", "1")] if di == 0 and wps == 1 and not hard else [])
            for mode in modes:
                r = run_cpu(path, *mode)
                key = "_".join(mode)
                rec[f"{key}_s"] = r["secs"]
                rec[f"{key}_bit_identical"] = r["cost_bits"] == rec["gpu_cost_bits"]
                rec[f"{key}_same_path"] = r["path_v"] == pv.tolist() and r["path_t"] == pt.tolist()
                rec[f"{key}_counters"] = {k: v for k, v in r.items()
                                          if k not in ("path_v", "path_t", "mode", "cost", "cost_bits", "secs")}
            rec["speedup_vs_dijkstra"] = rec["dijkstra_s"] / gpu_s
            rec["speedup_vs_dp16"] = rec["dp_16_s"] / gpu_s
            results.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if not k.endswith("counters")}), flush=True)
            json.dump(results, open(out_file, "w"), indent=1)
            for f in os.listdir(path):  # instances are large; keep only the header
                if f.endswith(".bin"):
                    os.remove(os.path.join(path, f))
        del dw


if __name__ == "__main__":
    sys.exit(main())
