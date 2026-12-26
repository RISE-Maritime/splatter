"""Reconstruct the planning samples of each nominal route from the full annual runs and ERA5."""
import csv
from pathlib import Path

import numpy as np

import common
from splatter.lattice import build_graph
from splatter.weather import Era5Region


def interpolate(data, t, i, j):
    """Match the spatial and temporal operation order of kernels.cu for hourly fields."""
    h, a, b = [v.astype(np.int32) for v in (t, i, j)]
    assert all(
        lo.min() >= 0 and lo.max() + 1 < size for lo, size in zip((h, a, b), data.shape)
    )
    dt, di, dj = [
        (v - lo.astype(np.float32))[:, None] for v, lo in ((t, h), (i, a), (j, b))
    ]

    def at(hour):
        u = data[hour, a, b] * (1 - dj) + data[hour, a, b + 1] * dj
        v = data[hour, a + 1, b] * (1 - dj) + data[hour, a + 1, b + 1] * dj
        return u * (1 - di) + v * di

    left = at(h)
    return left + (at(h + 1) - left) * dt


def check(route, cfg):
    grid = Era5Region(route)
    g = build_graph(route, cfg, grid)
    nodes = np.arange(g.V).reshape(g.Ns + 1, -1)
    tracks = Path(common.OUT) / "year_soft/tracks"
    stats = []
    for case in ("sails", "nosails"):
        files = sorted((tracks / f"{route}_opt_{case}").glob("*.csv"))
        assert len(files) == 366
        for day, path in enumerate(files):
            rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=str)
            times = rows[:, 0].astype("datetime64[s]")
            assert times[0] == np.datetime64("2024-01-01T12") + np.timedelta64(day, "D")
            hours = ((times - grid.t0) / np.timedelta64(1, "h")).astype(np.float32)
            lat, lon = rows[:, 1:].astype(float).T
            hits = (abs(g.lat[nodes] - lat[:, None]) < 1e-5) & (
                abs((g.lon[nodes] - lon[:, None] + 180) % 360 - 180) < 1e-5
            )
            assert np.all(hits.sum(1) == 1)
            v = nodes[hits]
            q = np.diff(v) - nodes.shape[1] + cfg.D
            assert np.all(abs(q - cfg.D) <= cfg.D) and np.array_equal(
                g.src[v[1:], q], v[:-1]
            )
            mid = g.emid[v[1:], q]
            pts = np.r_[v, mid]
            t = np.r_[hours, (hours[1:] + hours[:-1]) / 2]
            i, j = g.pfi[pts], g.pfj[pts]
            u, w = interpolate(grid.wind[0], t, i * grid.wscale, j * grid.wscale).T
            hs = interpolate(grid.wave[0], t, i, j)[:, 0]
            sq = u * u + w * w
            assert np.isfinite(sq + hs).all()
            stats.append(
                (
                    len(t),
                    (sq > cfg.tws_max**2).sum(),
                    (hs > cfg.hs_max).sum(),
                    sq.max(),
                    hs.max(),
                )
            )
    x = np.array(stats)
    print(
        route,
        len(x),
        "routes, samples, wind hits, wave hits",
        x[:, :3].sum(0),
        "max wind squared, Hs",
        x[:, 3:].max(0),
    )
    with (Path(common.OUT) / f"samples_{route}.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["case", "day", "samples", "wind_hits", "wave_hits", "max_wind_squared", "max_hs_m"])
        for i, row in enumerate(x):
            case = "sails" if i < 366 else "nosails"
            writer.writerow([f"{route}_opt_{case}", i % 366, *map(int, row[:3]), *row[3:]])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    config = common.use("soft")
    for route in ("atl", "pac"):
        check(route, config(route))
