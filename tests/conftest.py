"""Shared fixtures. The tests need a CUDA GPU (CuPy), the prepared ERA5 Atlantic data ($SPLATTER_DATA, else
data/; see README) and a Rust toolchain for the CPU baselines; tests whose inputs are missing are skipped."""
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "baseline/target/release/baseline")
DEP = "2024-02-10T12:00"
# a coarse lattice keeps the CPU baselines (and an ensemble's sample table) small
SMALL = dict(ds_nm=60.0, dy_nm=20.0, width_nm=300.0)


def _have_gpu():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


if not _have_gpu():
    pytest.skip("no CUDA GPU", allow_module_level=True)


@pytest.fixture(scope="session")
def era5():
    from splatter import Era5Region
    from splatter.weather import DATA
    if not os.path.exists(os.path.join(DATA, "atl_meta.json")):
        pytest.skip("prepared ERA5 data missing (tools/prep_weather.py)")
    return Era5Region("atl")


@pytest.fixture(scope="session")
def synthetic_ensemble(era5):
    """A 4-member ensemble built from ERA5 so the test needs no forecast archive: member m is the
    reanalysis 12 m hours later, on one 0.5 deg grid for wind and waves (wscale 1), with frames every
    3 h for the first 144 h and every 6 h after, like ECMWF ENS."""
    from splatter import Ensemble
    h0 = era5.hour_index(DEP)
    steps = np.array(list(range(0, 145, 3)) + list(range(150, 403, 6)), np.float64)
    n = int(steps[-1]) + 12 * 3 + 1
    wind = np.asarray(era5.wind[0][h0:h0 + n, ::2, ::2])  # 0.25 -> 0.5 deg, same origin
    wave = np.asarray(era5.wave[0][h0:h0 + n])
    idx = lambda m: (12 * m + steps).astype(int)  # noqa: E731
    u = np.stack([wind[idx(m), ..., 0] for m in range(4)])
    v = np.stack([wind[idx(m), ..., 1] for m in range(4)])
    hs = np.stack([wave[idx(m), ..., 0] for m in range(4)])
    mwd = np.degrees(np.arctan2(np.stack([wave[idx(m), ..., 2] for m in range(4)]),
                                np.stack([wave[idx(m), ..., 1] for m in range(4)])))
    hs = np.nan_to_num(hs)  # land cells: filled from the nearest water cell by Ensemble
    return Ensemble(era5.lats, era5.lons, steps, u, v, hs, np.nan_to_num(mwd), t0=np.datetime64(DEP))


@pytest.fixture(scope="session")
def rust_baseline():
    if shutil.which("cargo") is None:
        pytest.skip("no Rust toolchain")
    subprocess.run(["cargo", "build", "--release", "-q"], cwd=os.path.join(ROOT, "baseline"), check=True)

    def run(g, weather, hour0, wps, mode, weights=None):
        from splatter.export import export_instance
        with tempfile.TemporaryDirectory() as d:
            export_instance(d, g, weather, hour0, wps, weights)
            out = subprocess.run([BIN, d, *mode], capture_output=True, text=True, check=True).stdout
        return json.loads(out)
    return run
