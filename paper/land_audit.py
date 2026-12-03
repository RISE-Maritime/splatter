"""Land audit of the year runs' tracks against the Natural Earth 1:10m polygons (land and minor islands). The solver's
mask is a 1 arc-minute raster of the same polygons (ne_mask.py); this is the exact test. Each leg between track points is densified along the great circle every 0.5 nm and the
polyline is tested for intersection with the land polygons; a crossing is reported with its distance from the
nearer port (nm, approximate), since the ports themselves lie on or next to the coastline.

    python paper/land_audit.py    # -> out/paper_runs/land_audit.json   (needs shapely; CPU only)
"""
import csv
import glob
import json
import os

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, box, shape

import paths

NE, FILES, OUT = paths.NE, paths.NE_FILES, paths.OUT
STEP_NM = 0.5
BBOX = {"atl": (-80.0, 25.0, 5.0, 65.0), "pac": (120.0, 20.0, 260.0, 65.0)}  # pac in 0..360 longitude


def land(route):
    feats = [f for name in FILES for f in json.load(open(f"{NE}/{name}"))["features"]]
    geom = shapely.union_all([shape(f["geometry"]) for f in feats])
    x0, y0, x1, y1 = BBOX[route]
    parts = [geom.intersection(box(x0, y0, min(x1, 180.0), y1))]
    if x1 > 180.0:  # the part east of the antimeridian, shifted to 180..260
        parts.append(translate(geom.intersection(box(-180.0, y0, x1 - 360.0, y1)), xoff=360.0))
    g = shapely.union_all(parts)
    shapely.prepare(g)
    return g


def densify(lat, lon):
    """Great-circle points every STEP_NM between consecutive track points (unit sphere)."""
    la, lo = np.radians(lat), np.radians(lon)
    p = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    out = []
    for a, b in zip(p[:-1], p[1:]):
        om = np.arccos(np.clip(a @ b, -1, 1))
        n = max(1, int(np.ceil(np.degrees(om) * 60 / STEP_NM)))
        f = np.linspace(0, 1, n, endpoint=False)[:, None]
        q = a * np.sin((1 - f) * om) / np.sin(om) + b * np.sin(f * om) / np.sin(om) if om > 0 else a[None]
        out.append(q)
    out.append(p[-1:])
    q = np.concatenate(out)
    return np.degrees(np.arcsin(np.clip(q[:, 2], -1, 1))), np.degrees(np.arctan2(q[:, 1], q[:, 0]))


def main():
    res = {}
    for route in ("atl", "pac"):
        g = land(route)
        for mode in ("soft", "voxel", "voxel_lanes"):
            for case in ("opt_nosails", "opt_sails"):
                hits, n = [], 0
                for f in sorted(glob.glob(f"{OUT}/year_{mode}/tracks/{route}_{case}/*.csv")):
                    rows = list(csv.DictReader(open(f)))
                    lat, lon = densify(np.array([float(r["lat_deg"]) for r in rows]),
                                       np.array([float(r["lon_deg"]) for r in rows]))
                    if route == "pac":
                        lon = np.mod(lon, 360.0)
                    inner = LineString(np.c_[lon, lat])
                    n += 1
                    if inner.intersects(g):  # where: distance of the land crossing from either port [deg]
                        x = inner.intersection(g)
                        ends = [shapely.Point(lon[0], lat[0]), shapely.Point(lon[-1], lat[-1])]
                        hits.append((os.path.basename(f), round(min(x.distance(e) for e in ends) * 60, 1)))
                key = f"{mode}_{route}_{case}"
                res[key] = dict(tracks=n, on_land=len(hits), files=hits)
                print(key, {k: v for k, v in res[key].items() if k != "files"}, flush=True)
    json.dump(res, open(f"{OUT}/land_audit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
