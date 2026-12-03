"""Land raster from the Natural Earth 1:10m polygons (land and minor islands) for the paper's runs, on the grid of
the ETOPO1 raster of each route region (1 arc-minute). A cell is land if its centre lies in a polygon or a polygon
boundary passes through it, so every polygon is covered by land cells; the solver widens the raster by one cell
(splatter.land.GridMask, dilate=1), as it does for ETOPO1.

    python paper/ne_mask.py    # -> data/natural_earth/{atl,pac}_land.npy, .json   (needs shapely; CPU only)
"""
import json
import os

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import box, shape

import paths

DATA, NE, FILES = paths.DATA, paths.NE, paths.NE_FILES


def polygons(lon0, lat0, lon1, lat1):
    """The polygons inside the box, with longitudes continued past 180 deg E when the box crosses it."""
    geom = shapely.union_all([shape(f["geometry"]) for name in FILES for f in json.load(open(f"{NE}/{name}"))["features"]])
    parts = [geom.intersection(box(lon0, lat0, min(lon1, 180.0), lat1))]
    if lon1 > 180.0:
        parts.append(translate(geom.intersection(box(-180.0, lat0, lon1 - 360.0, lat1)), xoff=360.0))
    return shapely.union_all(parts)


def raster(region):
    meta = json.load(open(f"{DATA}/etopo/{region}_alt.json"))
    lat0, lon0, res, (nlat, nlon) = meta["lat0"], meta["lon0"], meta["res"], meta["shape"]
    lat, lon = lat0 + res * np.arange(nlat), lon0 + res * np.arange(nlon)
    g = polygons(lon[0] - res, lat[0] - res, lon[-1] + res, lat[-1] + res)
    shapely.prepare(g)
    land = np.zeros((nlat, nlon), bool)
    for i in range(nlat):  # cell centres inside a polygon
        land[i] = shapely.contains_xy(g, lon, np.full(nlon, lat[i]))
    xy = shapely.get_coordinates(shapely.segmentize(g.boundary, res / 4))  # cells a boundary passes through
    i, j = np.rint((xy[:, 1] - lat0) / res).astype(int), np.rint((xy[:, 0] - lon0) / res).astype(int)
    ok = (i >= 0) & (i < nlat) & (j >= 0) & (j < nlon)
    land[i[ok], j[ok]] = True
    return land, dict(lat0=lat0, lon0=lon0, res=res, shape=[nlat, nlon],
                      source="Natural Earth 1:10m land and minor islands; cell is land if touched by a polygon")


if __name__ == "__main__":
    os.makedirs(f"{DATA}/natural_earth", exist_ok=True)
    for region in ("atl", "pac"):
        land, meta = raster(region)
        np.save(f"{DATA}/natural_earth/{region}_land.npy", land)
        json.dump(meta, open(f"{DATA}/natural_earth/{region}_land.json", "w"))
        alt = np.load(f"{DATA}/etopo/{region}_alt.npy")
        print(region, land.shape, f"land cells {land.mean():.3%} (ETOPO1 altitude > 0: {(alt > 0).mean():.3%}); "
              f"Natural Earth only {(land & ~(alt > 0)).sum()}, ETOPO1 only {((alt > 0) & ~land).sum()}", flush=True)
