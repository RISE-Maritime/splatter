"""SWOPP3 cases, all 366 departures of 2024 (tools/run_benchmark.py of v0.1.0) with the paper's settings.

    python paper/year.py soft|voxel [--routes atl,pac] [--days 366] [--lattice fine|lanes]
        # -> out/paper_runs/year_<mode>[_<lattice>]/
--lattice fine: the finest lattice of the lattice check that fits the 12 GB card on each route (FINE below).
Also records, per optimised solve, the solver's violation of the returned route (voxel mode; 0 = within limits).
"""
import argparse
import json

import common

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=list(common.MODES))
ap.add_argument("--routes", default="atl,pac")
ap.add_argument("--days", type=int, default=366)
ap.add_argument("--lattice", choices=["base", "fine", "lanes"], default="base")
a = ap.parse_args()
rc = common.use(a.mode)
import run_benchmark as rb  # noqa: E402

# Atlantic: all halved, ±600 nm (the wider corridor changed little in the lattice check). Pacific: all halved does
# not fit in 12 GB; set to the finest refinement that does.
FINE = {"atl": dict(ds_nm=15.0, dy_nm=5.0, dt_h=0.125), "pac": dict(dy_nm=5.0, D=8)}
# lanes: 5 nm lanes with D = 8 on both routes (twice the courses per edge at the same lateral reach).
LANES = dict(dy_nm=5.0, D=8)
LATTICE = {r: {"base": {}, "fine": FINE[r], "lanes": LANES}[a.lattice] for r in ("atl", "pac")}
rb.route_config = lambda route, **kw: rc(route, **{**LATTICE[route], **kw})
viol = []


class Solver(rb.GpuSolver):
    def timed_solve(self):
        r = super().timed_solve()
        viol.append(self.violation)
        return r


rb.GpuSolver = Solver
out = f"{common.OUT}/year_{a.mode}" + ("" if a.lattice == "base" else f"_{a.lattice}")
import os  # noqa: E402
os.makedirs(out, exist_ok=True)
for route in a.routes.split(","):
    viol.clear()
    rb.run_route(route, range(a.days), out)
    json.dump(viol, open(f"{out}/solver_violation_{route}.json", "w"))
