"""Gridded wind and waves for the solvers, with an optional ensemble (member) axis.

Every source exposes the same layout: wind [M, F, nlat_w, nlon_w, 2] (u10, v10) and waves
[M, F, nlat, nlon, 3] (Hs, cos mwd, sin mwd) on regular lat/lon grids that share their origin, the
wind grid `wscale` times finer than the wave grid (wind index = wscale * wave index). Frames sit at
`frame_h` hours after `t0`; the spacing may vary (ENS: 3-hourly to 144 h, then 6-hourly), but every
frame time must be a whole hour. Between frames, values are linear in time.

Positions are expressed as fractional wave-grid indices (frac_index), which is what the lattice
stores per sample point.
"""
import json
import os

import numpy as np

DATA = os.environ.get("SPLATTER_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))


class Weather:
    """Base class; subclasses set the attributes below."""
    lat0: float          # wave grid origin [deg]
    lon0: float
    res: float           # wave grid spacing [deg]
    nlat: int
    nlon: int
    wscale: int          # wind grid is res / wscale; same origin
    t0: np.datetime64    # time of frame_h = 0
    frame_h: np.ndarray  # [F] hours after t0, whole hours, increasing
    wind: object         # [M, F, nlat_w, nlon_w, 2] array-like (memory-mapped is fine)
    wave: object         # [M, F, nlat, nlon, 3]

    @property
    def M(self):
        return self.wind.shape[0]

    def frac_index(self, lat, lon):
        lon = np.mod(lon - self.lon0, 360.0) + self.lon0
        return (lat - self.lat0) / self.res, (lon - self.lon0) / self.res

    def inside(self, fi, fj):
        return (fi >= 0) & (fi <= self.nlat - 1.001) & (fj >= 0) & (fj <= self.nlon - 1.001)

    def hour_index(self, t):
        """Whole hours from t0 to time t (ISO string or datetime64)."""
        return int((np.datetime64(t) - self.t0) / np.timedelta64(1, "h"))

    def blocked_cells(self, h0, h1):
        """Wave-grid cells [nlat, nlon] to avoid during hours [h0, h1) after t0 (sea ice), or None."""
        return None

    def frame_range(self, h0, h1):
        """Frames [f0, f1) whose span covers hours [h0, h1] (linear interpolation needs both ends)."""
        f0 = int(np.searchsorted(self.frame_h, h0, side="right")) - 1
        f1 = int(np.searchsorted(self.frame_h, h1, side="left")) + 1
        if f0 < 0 or f1 > len(self.frame_h):
            raise ValueError(f"hours [{h0}, {h1}] are outside the weather record "
                             f"[{self.frame_h[0]}, {self.frame_h[-1]}]")
        return f0, f1

    def hour_table(self, h0, nh, base):
        """Per whole hour h0 + i (i < nh): frame index (relative to the resident window starting at frame
        `base`) of the frame at or before it, the fraction of the frame interval already elapsed at that
        hour, and the fraction elapsed per hour. A time h0 + i + r (0 <= r < 1) then sits at fraction
        frac[i] + step[i] r past frame fa[i]; for hourly frames this is (i, 0, 1), so the solvers
        compute exactly what a plain floor would."""
        hours = h0 + np.arange(nh, dtype=np.float64)
        f = np.searchsorted(self.frame_h, hours, side="right") - 1
        f = np.minimum(f, len(self.frame_h) - 2)
        span = self.frame_h[f + 1] - self.frame_h[f]
        fa = (f - base).astype(np.int32)
        frac = ((hours - self.frame_h[f]) / span).astype(np.float32)
        step = (1.0 / span).astype(np.float32)
        return fa, frac, step


class Era5Region(Weather):
    """ERA5 for one route region from tools/prep_weather.py output ($SPLATTER_DATA/<region>_*.npy): hourly
    frames, wind on 0.25 deg, waves on 0.5 deg, one member."""

    def __init__(self, region, data=DATA):
        meta = json.load(open(f"{data}/{region}_meta.json"))
        self.region = region
        self.lats = np.array(meta["lats"])
        self.lons = np.array(meta["lons"])
        self.lat0, self.lon0 = float(self.lats[0]), float(self.lons[0])
        self.nlat, self.nlon = len(self.lats), len(self.lons)
        self.res = 0.5
        self.wscale = 2
        self.t0 = np.datetime64(meta["t0"][:19])
        wind = np.load(f"{data}/{region}_wind.npy", mmap_mode="r")  # [H, 2nlat-1, 2nlon-1, 2]
        wave = np.load(f"{data}/{region}_wave.npy", mmap_mode="r")  # [H, nlat, nlon, 3]
        assert wind.shape[1:3] == (2 * self.nlat - 1, 2 * self.nlon - 1)
        self.wind, self.wave = wind[None], wave[None]
        self.frame_h = np.arange(wind.shape[0], dtype=np.float64)
        self.mask = np.load(f"{data}/{region}_mask.npy", mmap_mode="r")  # [H, nlat, nlon] wave-data gaps
        self._ever_sea = None

    @property
    def ever_sea(self):
        """Wave cells with data at some hour of the record. A gap in such a cell is sea ice; cells that
        never have data are (coarse 0.5 deg) land, which the land mask resolves instead."""
        if self._ever_sea is None:
            self._ever_sea = ~np.asarray(self.mask).all(axis=0)
        return self._ever_sea

    def blocked_cells(self, h0, h1):
        return np.asarray(self.mask[h0:h1]).any(axis=0) & self.ever_sea


class Ensemble(Weather):
    """An ensemble forecast (or any member-stacked fields) on one regular grid shared by wind and
    waves: u10, v10, swh, mwd [M, F, nlat, nlon] with mwd in degrees (direction waves come from),
    frames at `steps` hours after `t0`. Wave cells that are 0.0 at every step of every member are land
    in the source and are filled from the nearest water cell, so an interpolation stencil touching the
    coast does not read a flat calm."""

    def __init__(self, lat, lon, steps, u10, v10, swh, mwd, t0):
        """u10, v10, swh, mwd: arrays, or callables returning them (loaded one at a time and released,
        so the peak memory is the result plus one field)."""
        lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
        assert np.allclose(np.diff(lat), lat[1] - lat[0]) and np.allclose(np.diff(lon), lon[1] - lon[0])
        assert np.isclose(lat[1] - lat[0], lon[1] - lon[0]) and lat[1] > lat[0]
        self.lat0, self.lon0, self.res = float(lat[0]), float(lon[0]), float(lat[1] - lat[0])
        self.nlat, self.nlon = len(lat), len(lon)
        self.wscale = 1
        self.t0 = np.datetime64(t0)
        self.frame_h = np.asarray(steps, np.float64)
        assert np.all(self.frame_h == np.round(self.frame_h)) and np.all(np.diff(self.frame_h) > 0)
        get = lambda a: np.asarray(a() if callable(a) else a, np.float32)  # noqa: E731
        a = get(swh)
        M, F = a.shape[:2]
        land = (a == 0.0).all(axis=(0, 1))
        fill = None
        if land.any():
            from scipy.ndimage import distance_transform_edt
            _, (yi, xi) = distance_transform_edt(land, return_indices=True)
            fill = (yi[land], xi[land])
        self.wind = np.empty((M, F, self.nlat, self.nlon, 2), np.float32)
        self.wave = np.empty((M, F, self.nlat, self.nlon, 3), np.float32)
        for m in range(M):
            x = a[m].copy()
            if fill is not None:
                x[..., land] = x[..., fill[0], fill[1]]
            self.wave[m, ..., 0] = x
        del a
        a = get(mwd)
        for m in range(M):
            x = a[m].copy()
            if fill is not None:
                x[..., land] = x[..., fill[0], fill[1]]
            r = np.radians(x)
            self.wave[m, ..., 1] = np.cos(r, dtype=np.float32)
            self.wave[m, ..., 2] = np.sin(r, dtype=np.float32)
        del a
        for c, f in enumerate((u10, v10)):
            a = get(f)
            self.wind[..., c] = a
            del a
        if not (np.isfinite(self.wind).all() and np.isfinite(self.wave).all()):
            raise ValueError("non-finite weather values")

    @classmethod
    def from_npz(cls, path, t0, members=None):
        """A cycle file with lat, lon, steps and u10, v10, swh, mwd [member, step, lat, lon]."""
        z = np.load(path)
        sel = (lambda a: a) if members is None else (lambda a: a[list(members)])
        field = lambda k: lambda: sel(z[k])  # noqa: E731  (decompressed when the constructor asks)
        return cls(z["lat"], z["lon"], z["steps"], field("u10"), field("v10"), field("swh"), field("mwd"), t0)
