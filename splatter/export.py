"""Write a routing instance as raw little-endian binaries + header.json for the Rust baselines."""
import json
import os

import numpy as np

from .gpu_solver import kernel_params, voxel_footprint


def export_instance(path, g, weather, hour0, wps, weights=None):
    """g: prepared graph; weather: splatter.weather.Weather; hour0: departure in hours after weather.t0.
    The header carries the kernel parameters (gpu_solver.kernel_params) the GPU solver would use."""
    os.makedirs(path, exist_ok=True)
    cfg = g.cfg
    M = weather.M
    nh = int(np.ceil(g.T2 * cfg.dt_h)) + 2
    f0, f1 = weather.frame_range(hour0, hour0 + nh - 1)
    wind = np.ascontiguousarray(weather.wind[:, f0:f1], dtype=np.float32)
    wave = np.ascontiguousarray(weather.wave[:, f0:f1], dtype=np.float32)
    hfa, hfr, hfs = weather.hour_table(hour0, nh, f0)
    if weights is None:
        weights = np.full(M, 1.0 / M)
    arrays = {
        "src": (g.src, np.int32), "elen": (g.elen, np.float32), "emid": (g.emid, np.int32),
        "pfi": (g.pfi, np.float32), "pfj": (g.pfj, np.float32), "ptsc": (g.ptsc, np.float32),
        "plo": (g.plo, np.int32), "phi": (g.phi, np.int32), "poff": (g.poff, np.int64), "ehx": (g.ehx, np.float32), "ehy": (g.ehy, np.float32),
        "kmin": (g.kmin, np.int16), "kmax": (g.kmax, np.int16), "wlo": (g.wlo, np.int32),
        "whi": (g.whi, np.int32), "wind": (wind, np.float32), "wave": (wave, np.float32),
        "hfa": (hfa, np.int32), "hfr": (hfr, np.float32), "hfs": (hfs, np.float32),
        "weights": (weights, np.float32),
    }
    if cfg.voxel:
        _, eoff, cell, s0, s1 = voxel_footprint(g, weather.wscale)
        arrays.update(eoff=(eoff, np.int32), pcell=(cell, np.int32), ps0=(s0, np.float32), ps1=(s1, np.float32))
    for name, (a, dt) in arrays.items():
        np.ascontiguousarray(a, dtype=dt).tofile(os.path.join(path, name + ".bin"))
    p = kernel_params(g, weather, wps, M, f1 - f0, wave.shape[2], wave.shape[3], wind.shape[2], wind.shape[3], 0)
    hdr = {k: p[k].item() for k in p.dtype.names if k not in ("R", "NT")}
    hdr["p_max"] = min(hdr["p_max"], float(np.finfo(np.float32).max))  # JSON has no inf; same comparisons
    hdr.update(T=int(g.T), start=int(g.start), target=int(g.target), nsamples=int(g.nsamples))
    json.dump(hdr, open(os.path.join(path, "header.json"), "w"), indent=1)
    return hdr
