"""How solve time grows with the problem size, on one Atlantic departure (2024-01-15, sails, soft limits):
one lattice dimension varied at a time. GPU against the Rust Dijkstra and 16-thread slab-DP on the
identical instance, with the bit-identity check of bench.py.

    python3 tools/scaling.py      # -> out/scaling.json
"""
import json
import os
import shutil
import statistics
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from splatter.export import export_instance  # noqa: E402
from splatter.weather import Era5Region  # noqa: E402
from splatter.gpu_solver import DeviceWeather, GpuSolver  # noqa: E402
from splatter.lattice import prepare, route_config  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = f"{ROOT}/baseline/target/release/baseline"
INST = f"{ROOT}/out/instances/scaling"
DATE = "2024-01-15"
# (series, label, Config overrides); the base lattice appears once per series
SERIES = [
    ("time slot", "30 min", dict(dt_h=0.5)),
    ("time slot", "15 min", dict()),
    ("time slot", "10 min", dict(dt_h=1 / 6)),
    ("time slot", "7.5 min", dict(dt_h=0.125)),
    ("corridor width", "±300 nm", dict(width_nm=300.0)),
    ("corridor width", "±600 nm", dict()),
    ("corridor width", "±900 nm", dict(width_nm=900.0)),
    ("stage spacing", "60 nm", dict(ds_nm=60.0, D=8)),
    ("stage spacing", "30 nm", dict()),
    ("stage spacing", "15 nm", dict(ds_nm=15.0, D=2)),
    ("lateral moves", "D=1", dict(D=1)),
    ("lateral moves", "D=2", dict(D=2)),
    ("lateral moves", "D=4", dict()),
    ("lateral moves", "D=6", dict(D=6)),
    ("lateral moves", "D=8", dict(D=8)),
]


def run_cpu(path, *mode):
    return json.loads(subprocess.run([BIN, path, *mode], capture_output=True, text=True, check=True).stdout)


def main():
    grid = Era5Region("atl")
    dw = DeviceWeather(grid)
    h0 = grid.hour_index(DATE + "T12:00")
    out, cache = [], {}
    for series, label, kw in SERIES:
        key = tuple(sorted(kw.items()))
        if key in cache:  # base lattice: measured once, listed in every series
            out.append(dict(cache[key], series=series, label=label))
            continue
        cfg = route_config("atl", **kw)
        g, _ = prepare("atl", cfg, grid, h0)
        win = np.clip(g.whi - g.wlo + 1, 0, None)
        live = g.src >= 0
        n_edge_k = int((((g.kmax.astype(np.int64) - g.kmin + 1) * live).sum(1) * win).sum())
        s = GpuSolver(g, dw, h0, 1)
        s.solve()
        runs = [s.timed_solve() for _ in range(5)]
        cost = runs[0][0][0]
        bits = int(np.float32(cost).view(np.uint32))
        rec = dict(series=series, label=label, cfg=kw, V=g.V, DEG=g.DEG, T=g.T, states=int(win.sum()),
                   live_edges=int(live.sum()), time_expanded_edges=n_edge_k, sample_entries=int(g.nsamples),
                   gpu_s=statistics.median(r[1] for r in runs), gpu_cost=cost,
                   gpu_deterministic=all(r[0][0] == cost for r in runs))
        path = f"{INST}/{len(cache)}"
        export_instance(path, g, grid, h0, 1)
        for mode in (("dp", "16"), ("dijkstra",)):
            r = run_cpu(path, *mode)
            k = "_".join(mode)
            rec[f"{k}_s"] = r["secs"]
            rec[f"{k}_bit_identical"] = r["cost_bits"] == bits
            rec[f"{k}_edge_evals"] = r.get("edge_evals")
        shutil.rmtree(path)
        cache[key] = rec
        out.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(out, open(f"{ROOT}/out/scaling.json", "w"), indent=1)
    json.dump(out, open(f"{ROOT}/out/scaling.json", "w"), indent=1)


if __name__ == "__main__":
    main()
