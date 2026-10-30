"""Crop ERA5 (CDS) wind + waves to route regions, each at its native hourly resolution.

Output per region (float32, latitude ascending, same south-west origin):
  data/<region>_wind.npy  (H, 2*nlat-1, 2*nlon-1, 2)  0.25 deg: [u10, v10]
  data/<region>_wave.npy  (H, nlat, nlon, 3)           0.5 deg: [swh, cos(mwd), sin(mwd)]
  (mwd = direction waves come FROM, deg true)
Every 0.5 deg wave point is also a 0.25 deg wind point, so wind index = 2 * wave index.
Land/ice cells (swh NaN) are filled with the nearest sea value; mask in data/<region>_mask.npy
(uint8, 1 = no wave data, i.e. land or sea ice), on the wave grid.

    python tools/prep_weather.py --cds DIR [--out DIR] [--workers N] [region ...]
    python tools/prep_weather.py --cds DIR --region NAME LAT0 LAT1 LON0 LON1 FIRST LAST   # any other box

--cds is the archive of monthly CDS files, <cds>/10m_wind/CDS_10m_wind_<year>_<month>.nc and
<cds>/waves/CDS_waves_<year>_<month>.nc (default $SPLATTER_CDS). --out defaults to $SPLATTER_DATA, else data/
beside this checkout (where `Era5Region` reads). --region adds a box (lon in [0, 360]) over the months FIRST to
LAST (YYYY-MM), all hours of them. --workers months are cropped at once (default 3, a few GB each).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import netCDF4 as nc
import numpy as np
from scipy import ndimage

CDS = os.environ.get("SPLATTER_CDS")
OUT = os.environ.get("SPLATTER_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
REGIONS = {
    # lat0, lat1, lon0, lon1 (lon in [0, 360], lon1 may equal 360)
    "atl": (25.0, 65.0, 275.0, 360.0),
    "pac": (15.0, 65.0, 125.0, 250.0),
}
# first and last month per region, and the hours kept (None: all) (the benchmark: 2024 departures)
PERIODS = {"atl": ((2024, 1), (2025, 1), 396 * 24), "pac": ((2024, 1), (2025, 1), 396 * 24)}  # to 2025-01-30 23Z


def months(region):
    (y, m), last, _ = PERIODS[region]
    out = []
    while (y, m) <= last:
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def t0(region):
    y, m = PERIODS[region][0]
    return datetime(y, m, 1, tzinfo=timezone.utc)


def n_hours(region):
    if PERIODS[region][2]:
        return PERIODS[region][2]
    y, m = months(region)[-1]
    end = datetime(y + 1, 1, 1, tzinfo=timezone.utc) if m == 12 else datetime(y, m + 1, 1, tzinfo=timezone.utc)
    return int((end - t0(region)).total_seconds() // 3600)


def grid(region, res=0.5):
    lat0, lat1, lon0, lon1 = REGIONS[region]
    lats = np.arange(lat0, lat1 + 1e-9, res)
    lons = np.arange(lon0, lon1 + 1e-9, res)
    return lats, lons


def read_crop(var, lat0, lat1, lon0, lon1, res):
    """Read var[:, lat1..lat0 (desc), lon0..lon1] at native resolution `res`, return ascending lat."""
    i0, i1 = int(round((90 - lat1) / res)), int(round((90 - lat0) / res))
    j0, j1 = int(round(lon0 / res)), int(round(lon1 / res))
    nlon = int(round(360 / res))
    if j1 >= nlon:  # wrap at 360 -> 0
        a = var[:, i0:i1 + 1, j0:nlon]
        b = var[:, i0:i1 + 1, 0:j1 - nlon + 1]
        x = np.ma.concatenate([a, b], axis=2)
    else:
        x = var[:, i0:i1 + 1, j0:j1 + 1]
    x = np.ma.filled(x.astype(np.float32), np.nan)
    return x[:, ::-1, :]


def month_file(cds, kind, y, m):
    return f"{cds}/{kind}/CDS_{kind}_{y}_{m}.nc"


def work(args):
    region, y, m, out_dir, cds, box, period = args
    REGIONS[region], PERIODS[region] = box, period
    lat0, lat1, lon0, lon1 = REGIONS[region]
    lats, lons = grid(region)
    wind = np.load(f"{out_dir}/{region}_wind.npy", mmap_mode="r+")
    wave = np.load(f"{out_dir}/{region}_wave.npy", mmap_mode="r+")
    mk = np.load(f"{out_dir}/{region}_mask.npy", mmap_mode="r+")

    dw = nc.Dataset(month_file(cds, "10m_wind", y, m))
    dv = nc.Dataset(month_file(cds, "waves", y, m))
    tw = dw.variables["valid_time"][:].astype(np.int64)
    tv = dv.variables["valid_time"][:].astype(np.int64)
    assert np.array_equal(tw, tv)
    h0 = int((tw[0] - int(t0(region).timestamp())) // 3600)
    assert np.all(np.diff(tw) == 3600)
    n = len(tw)
    NH = n_hours(region)
    if h0 >= NH:
        return region, y, m, 0
    n = min(n, NH - h0)

    u = read_crop(dw.variables["u10"], lat0, lat1, lon0, lon1, 0.25)[:n]
    v = read_crop(dw.variables["v10"], lat0, lat1, lon0, lon1, 0.25)[:n]
    hs = read_crop(dv.variables["swh"], lat0, lat1, lon0, lon1, 0.5)[:n]
    md = read_crop(dv.variables["mwd"], lat0, lat1, lon0, lon1, 0.5)[:n]
    assert u.shape[1:] == (2 * len(lats) - 1, 2 * len(lons) - 1), u.shape
    assert hs.shape[1:] == (len(lats), len(lons)), hs.shape
    assert not np.isnan(u).any() and not np.isnan(v).any()

    out = np.empty((n, len(lats), len(lons), 3), np.float32)
    mask = np.isnan(hs)
    for k in range(n):
        if mask[k].any():
            idx = ndimage.distance_transform_edt(mask[k], return_distances=False, return_indices=True)
            hs[k] = hs[k][idx[0], idx[1]]
            md[k] = md[k][idx[0], idx[1]]
    r = np.radians(md)
    out[..., 0], out[..., 1], out[..., 2] = hs, np.cos(r), np.sin(r)
    assert not np.isnan(out).any()
    wave[h0:h0 + n] = out
    wind[h0:h0 + n] = np.stack([u, v], axis=-1)
    mk[h0:h0 + n] = mask.astype(np.uint8)
    wind.flush(); wave.flush(); mk.flush()
    return region, y, m, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("regions", nargs="*", help=f"default: all of {list(REGIONS)}")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--cds", default=CDS, required=CDS is None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--region", nargs=7, metavar=("NAME", "LAT0", "LAT1", "LON0", "LON1", "FIRST", "LAST"))
    a = ap.parse_args()
    regions, out_dir = a.regions or list(REGIONS), a.out
    if a.region:
        name, *box, first, last = a.region
        REGIONS[name] = tuple(map(float, box))
        PERIODS[name] = (tuple(map(int, first.split("-"))), tuple(map(int, last.split("-"))), None)
        regions = a.regions + [name]
    assert set(regions) <= set(REGIONS), regions
    os.makedirs(out_dir, exist_ok=True)
    for r in regions:
        NH = n_hours(r)
        lats, lons = grid(r)
        wlats, wlons = grid(r, 0.25)
        np.lib.format.open_memmap(f"{out_dir}/{r}_wind.npy", "w+", np.float32, (NH, len(wlats), len(wlons), 2))
        np.lib.format.open_memmap(f"{out_dir}/{r}_wave.npy", "w+", np.float32, (NH, len(lats), len(lons), 3))
        np.lib.format.open_memmap(f"{out_dir}/{r}_mask.npy", "w+", np.uint8, (NH, len(lats), len(lons)))
        json.dump({"lats": lats.tolist(), "lons": lons.tolist(), "wind_lats": wlats.tolist(),
                   "wind_lons": wlons.tolist(), "t0": t0(r).isoformat(), "dt_h": 1.0,
                   "wind_fields": ["u10", "v10"], "wave_fields": ["swh", "cos_mwd", "sin_mwd"]},
                  open(f"{out_dir}/{r}_meta.json", "w"))
    jobs = [(r, y, m, out_dir, a.cds, REGIONS[r], PERIODS[r]) for r in regions for (y, m) in months(r)]
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(work, jobs):
            print(*res, flush=True)


if __name__ == "__main__":
    main()
