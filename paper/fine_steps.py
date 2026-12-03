"""The 2928 lattice routes with limits along the track (base and fine lattice), sailed by the evaluator at 0.01 h
steps in place of 0.1 h: departures over a limit and the largest wind speed and wave height met.

    python paper/fine_steps.py    # -> out/paper_runs/lattice_fine_steps.json
"""
import csv, json, sys
from datetime import datetime
import numpy as np
from splatter.evaluate import evaluate_track
from splatter.weather import Era5Region
import paths
R = paths.OUT
out = {}
for route in ("atl", "pac"):
    g = Era5Region(route)
    for run in ("year_voxel", "year_voxel_lanes"):
        for w in ("nosails", "sails"):
            c = f"{route}_opt_{w}"; n = 0; mx = 0.0; mt = 0.0; mh = 0.0
            for r in csv.DictReader(open(f"{R}/{run}/{c}.csv")):
                rows = list(csv.DictReader(open(f"{R}/{run}/{r['track_file']}")))
                t0 = datetime.fromisoformat(rows[0]["time_utc"])
                h = np.array([(datetime.fromisoformat(q["time_utc"]) - t0).total_seconds() / 3600 for q in rows])
                la = np.array([float(q["lat_deg"]) for q in rows]); lo = np.array([float(q["lon_deg"]) for q in rows])
                f0 = g.hour_index(t0.strftime("%Y-%m-%dT%H:%M"))
                e = evaluate_track(g, f0, la, lo, h, int(w == "sails"), step_h=0.01)
                n += e["violation_h"] > 0; mx = max(mx, e["violation_h"]); mt = max(mt, e["max_wind_mps"]); mh = max(mh, e["max_hs_m"])
            out[f"{run}/{c}"] = dict(over=int(n), max_over_h=mx, max_tws=mt, max_hs=mh)
            print(run, c, out[f"{run}/{c}"], flush=True)
json.dump(out, open(f"{R}/lattice_fine_steps.json", "w"), indent=1)
