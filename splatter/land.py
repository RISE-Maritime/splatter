"""Static exclusion masks (land, shallow water, operating bands) for the lattice.

A mask is any callable mask(lat, lon) -> bool array, True where a ship may not be. The lattice
checks nodes and points every Config.mask_step_nm along each edge against it (lattice.land_mask).
"""
import json

import numpy as np
from scipy.ndimage import maximum_filter

from .weather import DATA


class GridMask:
    """A boolean raster on a regular lat/lon grid, looked up at the nearest cell. With dilate=1 a
    point is blocked if its cell or any of the 8 neighbours is, so an edge checked at spacing below
    one cell width cannot clip a blocked cell between checks. Points outside the raster are blocked
    (outside="block"), free ("free") or take the nearest edge cell ("clip")."""

    def __init__(self, blocked, lat0, lon0, res, dilate=1, outside="block"):
        b = np.asarray(blocked, bool)
        if dilate:
            b = maximum_filter(b, size=2 * dilate + 1, mode="nearest")
        self.b, self.lat0, self.lon0, self.res, self.outside = b, float(lat0), float(lon0), float(res), outside

    def __call__(self, lat, lon):
        lon = np.mod(lon - self.lon0, 360.0) + self.lon0
        i = np.rint((lat - self.lat0) / self.res).astype(np.int64)
        j = np.rint((lon - self.lon0) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.b.shape[0]) & (j >= 0) & (j < self.b.shape[1])
        out = self.b[np.clip(i, 0, self.b.shape[0] - 1), np.clip(j, 0, self.b.shape[1] - 1)]
        if self.outside == "clip":
            return out
        return np.where(ok, out, self.outside == "block")


def etopo(region, min_depth_m=0.0, data=DATA):
    """ETOPO1 (1 arc-minute) land, or water shallower than min_depth_m, for a route region
    (data/etopo, tools/fetch_etopo.py), dilated by one cell."""
    meta = json.load(open(f"{data}/etopo/{region}_alt.json"))
    alt = np.load(f"{data}/etopo/{region}_alt.npy")
    return GridMask(alt > -min_depth_m, meta["lat0"], meta["lon0"], meta["res"], dilate=1, outside="clip")
