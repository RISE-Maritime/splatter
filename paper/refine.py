"""Continuous refinement (tools/refine/newton.py) of the lattice optimum with limits along the track, started from the base
and from the fine lattice on the same departures: the appendix's check of the lattice error.

A refined route is accepted if the paper's evaluator (0.1 h steps) finds no time over the limits, it does not touch
the land raster of the runs or the Natural Earth polygons, and its evaluated energy is below the lattice route's;
otherwise the lattice route is kept. Waypoint times are rounded to whole seconds before scoring.

    XLA_PYTHON_CLIENT_PREALLOCATE=false python paper/refine.py mid|year [route [sails|nosails]]
    # -> out/paper_runs/refine_<mid|year>/<base|fine>_<case>.json   (JAX and shapely; resumes a stopped run)
"""
import csv
import json
import os
import sys
import time

import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../tools/refine"))
import common  # noqa: E402
import newton as nt  # noqa: E402
from land_audit import densify, land  # noqa: E402
from shapely.geometry import LineString  # noqa: E402
from splatter.evaluate import evaluate_track  # noqa: E402
from splatter.weather import Era5Region  # noqa: E402
from test_newton import lattice_track  # noqa: E402
import test_newton  # noqa: E402

START = {"base": "year_voxel", "fine": "year_voxel_lanes"}
MID = [f"2024{m:02d}15" for m in range(1, 13)]
L, ITERS = 300, int(os.environ.get("REFINE_ITERS", 40))  # trial steps per barrier level
TAG = "" if ITERS == 40 else f"_it{ITERS}"  # convergence checks write to refine_<days>_it<ITERS>/


def raster_hit(mask, lat, lon, step_nm=0.5):
    for a, b, c, d in zip(lat[:-1], lon[:-1], lat[1:], lon[1:]):
        n = max(2, int(np.hypot(c - a, (d - b) * np.cos(np.radians(a))) * 60 / step_nm) + 1)
        f = np.linspace(0, 1, n)
        if mask(a + f * (c - a), b + f * (d - b)).any():
            return True
    return False


def run(days, route, sails):
    case, wps = f"{route}_opt_{sails}", sails == "sails"
    g, mask, ne = Era5Region(route), common.natural_earth(route), land(route)
    out = f"{common.OUT}/refine_{days}{TAG}"
    os.makedirs(out, exist_ok=True)
    for start, src in START.items():
        test_newton.TRACKS = f"{common.OUT}/{src}/tracks"
        lattice = {r["departure_time_utc"][:10].replace("-", ""): float(r["energy_mwh"])
                   for r in csv.DictReader(open(f"{common.OUT}/{src}/{case}.csv"))}
        path = f"{out}/{start}_{case}.json"
        rows = json.load(open(path)) if os.path.exists(path) else []
        done = {r["date"] for r in rows}
        for day in [d for d in (MID if days == "mid" else sorted(lattice)) if d not in done]:
            h, lat, lon = lattice_track(day, case)
            f0 = g.hour_index(f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00")
            F = nt.Fields(g, f0, h[-1], mask)
            base, z0, geo = nt.setup(h, lat, np.mod(lon, 360.0), L)
            parts, objs, _, frozen = nt.make_solver(F, base, z0, wps=wps)
            t0 = time.time()
            try:
                stages = nt.refine(parts, objs, z0, frozen, iters=ITERS)
            except AssertionError:                     # lattice route not strictly inside the barrier's margins
                stages = []
            secs = time.time() - t0

            def score(z):
                la, lo, t = nt.positions(z, geo)
                lo, t = (lo + 180) % 360 - 180, np.round(np.asarray(t) * 3600) / 3600
                e = evaluate_track(g, f0, la, lo, t, int(wps))
                dla, dlo = densify(la, lo)
                hit = raster_hit(mask, la, np.mod(lo, 360.0)) or \
                    LineString(np.c_[np.mod(dlo, 360.0) if route == "pac" else dlo, dla]).intersects(ne)
                return dict(mwh=e["energy_mwh"], over_h=e["violation_h"], land=bool(hit),
                            over_h_fine=evaluate_track(g, f0, la, lo, t, int(wps), step_h=0.01)["violation_h"],
                            max_tws=e["max_wind_mps"], max_hs=e["max_hs_m"], lat=la.tolist(), lon=lo.tolist(), hours=t.tolist())

            cand = [score(z) for z, _ in stages]
            ok = [s for s in cand if s["over_h"] == 0 and not s["land"] and s["mwh"] < lattice[day]]
            best = min(ok, key=lambda s: s["mwh"]) if ok else None
            rows.append(dict(date=day, lattice=lattice[day], refined=best["mwh"] if best else lattice[day], kept_lattice=best is None,
                             feasible_start=bool(stages), secs=secs, best=best,
                             stages=[{k: s[k] for k in ("mwh", "over_h", "land")} for s in cand]))
            r = rows[-1]
            print(start, case, day, f"lattice {r['lattice']:.2f} refined {r['refined']:.2f} ({100 * (r['refined'] / r['lattice'] - 1):+.2f}%) "
                  f"{secs:.1f}s" + ("" if best else " KEPT LATTICE"), flush=True)
            json.dump(rows, open(path, "w"))


if __name__ == "__main__":
    a = sys.argv[1:]
    for route in ([a[1]] if len(a) > 1 else ["atl", "pac"]):
        for sails in ([a[2]] if len(a) > 2 else ["nosails", "sails"]):
            run(a[0], route, sails)
