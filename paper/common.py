"""Settings of the preprint's runs, applied to the unmodified splatter v0.1.0 tools.

The v0.1.0 tools build every lattice through splatter.lattice.route_config. use(mode) wraps it so that every
lattice gets the paper's speed range, and in mode "voxel" the hard limits along the track with the
minimum-violation fallback; a tool's own overrides (time slot, lane spacing, ...) still apply. Every lattice
also gets the Natural Earth land mask in place of the default ETOPO1 mask.
"""
import json
import os
import sys

import numpy as np

import splatter.lattice as lattice

import paths

V010 = paths.ROOT  # the solver is unchanged since v0.1.0
OUT = paths.OUT
SPEED = dict(vmin_kn=2.0, vmax_kn=16.0)
MODES = {
    "soft": {},
    # TWS and Hs along each edge's track on the wind grid refined twice (0.125 deg) in 0.5 h bins; the violation of
    # one weather member is its relative excess (safety="control"); SWOPP3 has no power ceiling
    "voxel": dict(hard=True, fallback=True, safety="control", voxel=2, voxel_dt_h=0.5),
}
_route_config = lattice.route_config
DATA = paths.DATA


def natural_earth(region, min_depth_m=0.0):
    """The land mask of the paper's runs: Natural Earth 1:10m land and minor islands on a 1 arc-minute raster
    (ne_mask.py), widened by one cell. Replaces splatter.lattice's default ETOPO1 mask."""
    from splatter.land import GridMask
    meta = json.load(open(f"{DATA}/natural_earth/{region}_land.json"))
    land = np.load(f"{DATA}/natural_earth/{region}_land.npy")
    return GridMask(land, meta["lat0"], meta["lon0"], meta["res"], dilate=1, outside="clip")


def use(mode):
    """Patch route_config for `mode` and put the v0.1.0 tools on the path; returns the wrapper."""
    def route_config(route, **kw):
        return _route_config(route, **{**SPEED, **kw, **MODES[mode]})
    lattice.route_config = route_config
    lattice.etopo = natural_earth
    sys.path.insert(0, os.path.join(V010, "tools"))
    os.makedirs(OUT, exist_ok=True)
    return route_config
