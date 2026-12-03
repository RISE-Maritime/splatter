"""Sizes of the four lattices of the preprint (Table 1) and a check that the kernel's block size does not change
the result. Needs the GPU for the check.

    python paper/sizes.py    # -> out/paper_runs/lattice_sizes.json
"""
import json

import numpy as np

import common

rc = common.use("soft")
from bench import ROUTES, DeviceWeather, Era5Region, GpuSolver, prepare  # noqa: E402  (v0.1.0 tools)

FINE = {"atl": dict(dy_nm=5.0, D=8), "pac": dict(dy_nm=5.0, D=8)}  # year.py: --lattice lanes (atl), fine (pac)
BLOCKS = (128, 32, 64, 256, 512)
DATE = "2024-01-15"
out = dict(date=DATE, lattices=[])
for route in ("atl", "pac"):
    grid = Era5Region(ROUTES[route][3])
    h0 = grid.hour_index(DATE + "T12:00")
    for name, kw in (("base", {}), ("fine", FINE[route])):
        cfg = rc(route, **kw)
        g, _ = prepare(route, cfg, grid, h0)
        win = np.clip(g.whi - g.wlo + 1, 0, None)
        live = g.src >= 0
        arcs = int((((g.kmax.astype(np.int64) - g.kmin + 1) * live).sum(1) * win).sum())
        rec = dict(route=route, lattice=name, ds_nm=cfg.ds_nm, dy_nm=cfg.dy_nm, D=cfg.D, dt_h=cfg.dt_h,
                   width_nm=cfg.width_nm, nodes=int(g.V), edges=int(live.sum()), slots=int(g.T),
                   states=int(win.sum()), arcs=arcs, kmin=int(g.kmin[live].min()), kmax=int(g.kmax[live].max()))
        print(rec, flush=True)
        out["lattices"].append(rec)
        if (route, name) == ("atl", "base"):  # same cost bits and route for every block size
            dw = DeviceWeather(grid)
            res = [GpuSolver(g, dw, h0, 1, block=b).solve()[:3] for b in BLOCKS]
            same = all(r[0] == res[0][0] and np.array_equal(r[1], res[0][1]) and np.array_equal(r[2], res[0][2])
                       for r in res)
            out["block_sizes"] = dict(blocks=BLOCKS, identical=bool(same),
                                      cost_bits=int(np.float32(res[0][0]).view(np.uint32)))
            print(out["block_sizes"], flush=True)
            del dw
json.dump(out, open(f"{common.OUT}/lattice_sizes.json", "w"), indent=1)
