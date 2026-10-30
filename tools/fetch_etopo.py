"""Download the ETOPO1 (1 arc-minute) topography for the two weather regions from NOAA ERDDAP and cache it
as data/etopo/<region>_alt.npy (int16 metres, rows = latitude ascending) + <region>_alt.json.

    python3 tools/fetch_etopo.py      # into $SPLATTER_DATA/etopo, else data/etopo beside this checkout
"""
import json
import os
import subprocess
import tempfile

import netCDF4
import numpy as np

OUT = os.path.join(os.environ.get("SPLATTER_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")),
                   "etopo")
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
REGIONS = {  # region: (dataset, lat range, lon range) covering data/<region>_meta.json
    "atl": ("etopo180", (25, 65), (-85, 0)),
    "pac": ("etopo360", (15, 65), (125, 250)),
}

os.makedirs(OUT, exist_ok=True)
for region, (ds, (la0, la1), (lo0, lo1)) in REGIONS.items():
    with tempfile.TemporaryDirectory() as tmp:
        nc = os.path.join(tmp, "t.nc")
        url = f"{ERDDAP}/{ds}.nc?altitude%5B({la0}):1:({la1})%5D%5B({lo0}):1:({lo1})%5D"
        subprocess.run(["curl", "-sf", "-m", "900", "-o", nc, url], check=True)
        d = netCDF4.Dataset(nc)
        lat, lon = np.asarray(d["latitude"][:]), np.asarray(d["longitude"][:])
        np.save(f"{OUT}/{region}_alt.npy", np.asarray(d["altitude"][:]).astype(np.int16))
        json.dump(dict(lat0=float(lat[0]), lon0=float(lon[0]), res=1 / 60, shape=[len(lat), len(lon)],
                       source=f"NOAA ETOPO1 Ice Surface, ERDDAP {ds}, 1 arc-minute"),
                  open(f"{OUT}/{region}_alt.json", "w"))
        print(region, len(lat), len(lon))
