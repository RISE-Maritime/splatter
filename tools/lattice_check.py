"""Is the lattice optimum a good route? Re-evaluated energy (evaluate.py) of the optimum on finer lattices,
against the base lattice and the great circle, on 12 departures (the 15th of each month of 2024).

    python3 tools/lattice_check.py      # -> out/lattice_check.json

The Pacific "all halved" lattice needs ~19 GB and pages to host memory on the 12 GB card, so the
Pacific runs only refine the time slot (docs/resolution_and_ensembles.md).
"""
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cupy as cp  # noqa: E402
from splatter.evaluate import evaluate_track, great_circle_track  # noqa: E402
from splatter.weather import Era5Region  # noqa: E402
from splatter.gpu_solver import DeviceWeather, GpuSolver  # noqa: E402
from splatter.lattice import ROUTES, build_graph, prepare, route_config  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out/lattice_check.json")
DATES = [datetime(2024, m, 15, 12) for m in range(1, 13)]
VARIANTS = {
    "atl": [("base", {}), ("7.5 min slots", dict(dt_h=0.125)), ("5 nm lanes", dict(dy_nm=5.0, D=8)),
            ("15 nm stages, 5 nm lanes", dict(ds_nm=15.0, dy_nm=5.0)),
            ("all halved", dict(ds_nm=15.0, dy_nm=5.0, dt_h=0.125)), ("±900 nm corridor", dict(width_nm=900.0)),
            ("±900 nm, all halved", dict(width_nm=900.0, ds_nm=15.0, dy_nm=5.0, dt_h=0.125))],
    "pac": [("base", {}), ("7.5 min slots", dict(dt_h=0.125))],
}


def main():
    res = []
    for route, variants in VARIANTS.items():
        A, B, T_h, region = ROUTES[route]
        grid = Era5Region(region)
        dw = DeviceWeather(grid)
        gc = great_circle_track(A, B, T_h)
        for name, kw in variants:
            cfg = route_config(route, **kw)
            g0 = build_graph(route, cfg, grid)
            for dep in DATES:
                h0 = grid.hour_index(dep.strftime("%Y-%m-%dT%H:%M"))
                g, _ = prepare(route, cfg, grid, h0, g0)
                for wps in (1, 0):
                    (cost, pv, pt), ts = GpuSolver(g, dw, h0, wps).timed_solve()
                    r = evaluate_track(grid, h0, g.lat[pv], g.lon[pv], pt * cfg.dt_h, wps)
                    rg = evaluate_track(grid, h0, *gc, wps)
                    res.append(dict(route=route, variant=name, cfg=kw, date=f"{dep:%Y-%m-%d}", wps=wps, V=g.V,
                                    T=g.T, gpu_s=ts, solver_mwh=cost / 1000, eval_mwh=r["energy_mwh"],
                                    violation_h=r["violation_h"], gc_mwh=rg["energy_mwh"],
                                    gc_violation_h=rg["violation_h"]))
                    print(json.dumps(res[-1]), flush=True)
            del g0, g
            cp.get_default_memory_pool().free_all_blocks()
            json.dump(res, open(OUT, "w"), indent=0)
        del dw
    json.dump(res, open(OUT, "w"), indent=0)


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"done in {time.time() - t:.0f} s")
