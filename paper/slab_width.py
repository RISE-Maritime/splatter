"""Solve time against the slab width: the slab solver with its width forced below kappa (down to one launch per
slot), on the benchmark instances of 15 January with sails, sampled limits. A narrower slab is equally exact, so
the cost bits must not change. The width is set on the solver object after construction (v0.1.0 unchanged); its
ring buffer and sample table stay sized for the full width.

    python paper/slab_width.py    # -> out/paper_runs/slab_width.json   (GPU)
"""
import json
import statistics as st

import numpy as np

import common

rc = common.use("soft")
from bench import ROUTES, DeviceWeather, Era5Region, GpuSolver, prepare  # noqa: E402  (v0.1.0 tools)

DATE, REPS = "2024-01-15", 5
out = []
for route in ("atl", "pac"):
    grid = Era5Region(ROUTES[route][3])
    h0 = grid.hour_index(DATE + "T12:00")
    g, _ = prepare(route, rc(route), grid, h0)
    dw = DeviceWeather(grid)
    s = GpuSolver(g, dw, h0, 1)
    kappa, bits = s.S, None
    for width in [w for w in (kappa, 4, 2, 1) if w <= kappa]:
        s.S = width
        s.solve()  # warm-up
        runs = [s.timed_solve() for _ in range(REPS)]
        (cost, pv, pt), _ = runs[0]
        c = np.float32(cost).tobytes().hex()
        if bits is None:
            bits, path = c, (np.array(pv), np.array(pt))
        out.append(dict(route=route, width=width, launches=int(np.ceil(g.T / width)), gpu_s=st.median(r[1] for r in runs),
                        gpu_s_all=[r[1] for r in runs], cost_bits=c, same_bits=c == bits,
                        same_route=bool(np.array_equal(pv, path[0]) and np.array_equal(pt, path[1]))))
        print(out[-1], flush=True)
    del s, dw
json.dump(out, open(f"{common.OUT}/slab_width.json", "w"), indent=1)
