"""Route of the one-thread slab solver on the Pacific benchmark solve with limits along the track (15 January 2024,
sails), which was run standalone and stored as node indices and slots, against the GPU route of the year run for
the same departure (same cost bits). Node positions agree to the rounding of the track file, times exactly.

    SPLATTER_DATA=... python paper/dp1_route.py    # CPU only; prints the largest differences
"""
import csv
import json
from datetime import datetime

import numpy as np

import common

rc = common.use("voxel")
from bench import Era5Region, prepare  # noqa: E402  (v0.1.0 tools)

grid = Era5Region("pac")
cfg = rc("pac")
g, _ = prepare("pac", cfg, grid, grid.hour_index("2024-01-15T12:00"))
d = json.load(open(f"{common.OUT}/bench_voxel_pac_dp1.json"))
pv, pt = np.array(d["path_v"]), np.array(d["path_t"])
rows = list(csv.DictReader(open(f"{common.OUT}/year_voxel/tracks/pac_opt_sails/20240115.csv")))
t0 = datetime.fromisoformat(rows[0]["time_utc"])
lat, lon = np.array([float(r["lat_deg"]) for r in rows]), np.array([float(r["lon_deg"]) for r in rows])
hours = np.array([(datetime.fromisoformat(r["time_utc"]) - t0).total_seconds() / 3600 for r in rows])
assert len(pv) == len(rows)
dlat = np.abs(np.asarray(g.lat)[pv] - lat).max()
dlon = np.abs((np.asarray(g.lon)[pv] - lon + 180) % 360 - 180).max()
dt = np.abs(pt * cfg.dt_h - hours).max()
print(f"{len(pv)} nodes: largest difference {dlat:.1e} deg lat, {dlon:.1e} deg lon, {dt} h")
assert dlat < 1e-5 and dlon < 1e-5 and dt == 0
