"""Independent re-evaluation of a route with the official SWOPP3 model (float64 reference
implementation) at fine time resolution — used for all reported KPIs. Hourly single-member weather
(ERA5, splatter.weather.Era5Region)."""
import os
import sys

import numpy as np

_PM = os.environ.get("SWOPP3_MODEL", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "third_party/swopp3-performance-model/differentiable"))
sys.path.insert(0, _PM)
from performance_model import predict_power_batch  # noqa: E402

from .lattice import NM, WGS84  # noqa: E402


def sample_weather(grid, frame0, hours, lat, lon):
    """Trilinear interpolation of [u10, v10, swh, cos mwd, sin mwd] at (hours after frame0, lat, lon):
    wind on its grid (wscale x finer), waves on theirs."""
    assert grid.M == 1 and np.all(np.diff(grid.frame_h) == 1), "hourly single-member weather only"
    fi, fj = grid.frac_index(lat, lon)
    fi = np.clip(fi, 0, grid.nlat - 1.0001)
    fj = np.clip(fj, 0, grid.nlon - 1.0001)
    wind = _trilinear(grid.wind[0], frame0, hours, grid.wscale * fi, grid.wscale * fj)
    wave = _trilinear(grid.wave[0], frame0, hours, fi, fj)
    return np.concatenate([wind, wave], axis=1)


def _trilinear(arr, frame0, fh, fi, fj):
    """Gathers only the 8 corners per sample from the memory-mapped array."""
    h0 = np.floor(fh).astype(int)
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    ai, aj, at = (fi - i0)[:, None], (fj - j0)[:, None], (fh - h0)[:, None]
    hh = frame0 + h0
    out = 0
    for dh, wt in ((0, 1 - at), (1, at)):
        for di, wi in ((0, 1 - ai), (1, ai)):
            for dj, wj in ((0, 1 - aj), (1, aj)):
                out = out + wt * wi * wj * np.asarray(arr[hh + dh, i0 + di, j0 + dj], dtype=np.float64)
    return out


def evaluate_track(grid, frame0, wp_lat, wp_lon, wp_hours, wps, step_h=0.1):
    """Waypoints with times (hours after departure); constant speed along the WGS84 geodesic between
    waypoints (length, positions and local heading from Karney's algorithm)."""
    wp_lat, wp_lon = np.asarray(wp_lat, dtype=np.float64), np.asarray(wp_lon, dtype=np.float64)
    wp_hours = np.asarray(wp_hours, dtype=np.float64)
    az, _, seg_m = WGS84.inv(wp_lon[:-1], wp_lat[:-1], wp_lon[1:], wp_lat[1:])
    seg_dt = np.diff(wp_hours)
    n = np.maximum(1, np.ceil(seg_dt / step_h - 1e-9).astype(int))
    seg = np.repeat(np.arange(len(seg_m)), n)
    f = (np.arange(len(seg)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[seg]
    lon, lat, baz = WGS84.fwd(wp_lon[seg], wp_lat[seg], az[seg], f * seg_m[seg])
    hdg = baz + 180.0
    hours = wp_hours[seg] + f * seg_dt[seg]
    w = sample_weather(grid, frame0, hours, lat, lon)
    u, v, hs = w[:, 0], w[:, 1], w[:, 2]
    mwd = np.degrees(np.arctan2(w[:, 4], w[:, 3]))
    tws = np.hypot(u, v)
    wind_from = np.degrees(np.arctan2(-u, -v))
    twa = wind_from - hdg
    mwa = mwd - hdg
    vs = seg_m / (seg_dt * 3600.0)
    pw = predict_power_batch(tws, twa, hs, mwa, vs[seg], wps=bool(wps))
    dt = seg_dt[seg] / n[seg]
    return dict(energy_mwh=float(np.sum(pw * dt)) / 1000.0, max_wind_mps=float(tws.max()), max_hs_m=float(hs.max()),
                sailed_distance_nm=float(seg_m.sum() / NM), violation_h=float(np.sum(((tws > 20.0) | (hs > 7.0)) * dt)))


def great_circle_track(A, B, T_h, n=200):
    """The WGS84 geodesic A->B at constant speed: n + 1 equally spaced points."""
    mid = WGS84.npts(A[1], A[0], B[1], B[0], n - 1)
    lat = np.array([A[0]] + [p[1] for p in mid] + [B[0]])
    lon = np.array([A[1]] + [p[0] for p in mid] + [B[1]])
    return lat, lon, np.arange(n + 1) / n * T_h
