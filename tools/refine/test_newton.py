"""Checks of tools/refine/newton.py, in increasing complexity:
- the banded-Cholesky Newton step equals the dense solve of (H + lam I) p = -g;
- the autodiff gradient matches finite differences on real ERA5 weather;
- in uniform weather (no sails) a bent, unevenly timed route converges to the geodesic at constant speed;
- on a lattice route the leg model agrees with splatter.evaluate.

The two checks on ERA5 need the prepared Pacific data ($SPLATTER_DATA, else data/) and lattice routes written by
tools/run_benchmark.py (out/benchmark/tracks, or $REFINE_TRACKS); they are skipped when either is missing.

    python -m pytest -q tools/refine        # needs JAX
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newton as nt  # noqa: E402

A, B, T = (30.0, 150.0), (35.0, 170.0), 150.0
TRACKS = os.environ.get("REFINE_TRACKS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/benchmark/tracks"))


def need_inputs(*days, case="pac_opt_sails"):
    from splatter.weather import DATA
    if not os.path.exists(os.path.join(DATA, "pac_meta.json")) or not all(os.path.exists(f"{TRACKS}/{case}/{d}.csv") for d in days):
        pytest.skip("lattice routes or prepared ERA5 data missing")


def lattice_track(day, case="pac_opt_sails"):
    """A lattice optimum (default Pacific with sails): hours after departure, lat, lon."""
    import csv
    from datetime import datetime
    rows = list(csv.DictReader(open(f"{TRACKS}/{case}/{day}.csv")))
    t0 = datetime.fromisoformat(rows[0]["time_utc"])
    return (np.array([(datetime.fromisoformat(r["time_utc"]) - t0).total_seconds() / 3600 for r in rows]),
            np.array([float(r["lat_deg"]) for r in rows]), np.array([float(r["lon_deg"]) for r in rows]))


def uniform_grid(tws=1e-3, hs=0.0):
    nlat, nlon, F = 61, 81, 200                        # 0.5 deg, 20-50 N, 140-180 E
    wind = np.zeros((1, F, 2 * nlat - 1, 2 * nlon - 1, 2), np.float32)
    wind[..., 1] = tws
    wave = np.zeros((1, F, nlat, nlon, 3), np.float32)
    wave[..., 0], wave[..., 1] = hs, 1.0
    return SimpleNamespace(wind=wind, wave=wave, lat0=20.0, lon0=140.0, res=0.5, wscale=2, nlat=nlat, nlon=nlon)


def bent_route(n=60):
    s = np.linspace(0, 1, n)
    lat = A[0] + (B[0] - A[0]) * s + 1.5 * np.sin(np.pi * s)
    lon = A[1] + (B[1] - A[1]) * s
    h = T * (s + 0.15 * np.sin(2 * np.pi * s) / (2 * np.pi) * 2)
    return h, lat, lon


def toy(L=40):
    F = nt.Fields(uniform_grid(), 0, T)
    base, z0, geo = nt.setup(*bent_route(), L)
    parts, objs, legs, _ = nt.make_solver(F, base, z0, wps=False)
    return parts, objs, legs, jnp.asarray(z0), geo


def test_banded_step_equals_dense_solve():
    parts, objs, _, z, _ = toy()
    mu, lam = 0.1, 0.5
    p_band, pred = nt.newton_step(*parts(z, mu)[:3], lam)
    n = z.shape[0] - 2

    def f(x):
        return jnp.sum(objs(z.at[1:-1].set(x.reshape(n, 2)), mu))
    x = z[1:-1].ravel()
    g, H = jax.grad(f)(x), jax.hessian(f)(x)
    p = np.linalg.solve(np.asarray(H) + lam * np.eye(2 * n), -np.asarray(g))
    np.testing.assert_allclose(p_band.ravel(), p, rtol=1e-8, atol=1e-10)
    assert float(pred) == pytest.approx(float(-(g @ p + 0.5 * p @ H @ p)), rel=1e-8)


def test_gradient_matches_finite_differences_on_era5():
    from splatter.weather import Era5Region
    need_inputs("20240715")
    g = Era5Region("pac")
    h, lat, lon = lattice_track("20240715")
    F = nt.Fields(g, g.hour_index("2024-07-15T12:00"), h[-1])
    base, z0, _ = nt.setup(h, lat, np.mod(lon, 360.0), 100)
    _, objs, _, _ = nt.make_solver(F, base, z0)

    def total(z, mu):
        return jnp.sum(objs(z, mu))
    z = jnp.asarray(z0)
    rng = np.random.default_rng(0)
    d = jnp.zeros_like(z).at[1:-1].set(rng.normal(size=(z.shape[0] - 2, 2)) * [0.01, 0.01])
    gz = jax.grad(total)(z, 1e-3)
    eps = 1e-4                                         # within one interpolation cell for all samples (most)
    fd = (float(total(z + eps * d, 1e-3)) - float(total(z - eps * d, 1e-3))) / (2 * eps)
    assert float(jnp.sum(gz * d)) == pytest.approx(fd, rel=1e-3)


def test_uniform_weather_gives_constant_speed_geodesic():
    from splatter.lattice import WGS84
    parts, objs, legs, z0, geo = toy()
    out = nt.refine(parts, objs, z0, iters=60)
    z = jnp.asarray(out[-1][0])
    lat, lon, t = nt.positions(z, geo)
    _, _, dist = WGS84.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    v = dist / np.diff(t) / nt.NM
    _, _, gc = WGS84.inv(A[1], A[0], B[1], B[0])
    assert np.ptp(v) < 1e-3 * v.mean()
    assert dist.sum() == pytest.approx(gc, rel=2e-5)
    from performance_model import predict_power      # near calm: power depends on speed only
    e_exact = predict_power(1e-3, 0.0, 0.0, 0.0, gc / (T * 3600)) * T
    assert float(jnp.sum(legs(z)[0])) == pytest.approx(e_exact, rel=1e-4)


def test_leg_model_agrees_with_evaluator():
    from splatter.evaluate import evaluate_track
    from splatter.weather import Era5Region
    need_inputs("20240115", "20240715")
    g = Era5Region("pac")
    for day in ("20240115", "20240715"):
        h, lat, lon = lattice_track(day)
        f0 = g.hour_index(f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00")
        F = nt.Fields(g, f0, h[-1])
        base, z0, geo = nt.setup(h, lat, np.mod(lon, 360.0), 300)
        _, _, legs, _ = nt.make_solver(F, base, z0)
        e, _ = legs(jnp.asarray(z0))
        la, lo, t = nt.positions(z0, geo)
        ev = evaluate_track(g, f0, la, (lo + 180) % 360 - 180, t, 1)
        assert float(jnp.sum(e)) / 1000 == pytest.approx(ev["energy_mwh"], rel=2e-3)


def test_land_distance_matches_the_mask_lookup():
    from splatter.land import GridMask
    b = np.zeros((20, 20), bool)
    b[10, 10] = True
    m = GridMask(b, 0.0, 0.0, 1.0, dilate=0)
    rng = np.random.default_rng(1)
    fi, fj = rng.uniform(7, 13, 2000), rng.uniform(7, 13, 2000)
    d = np.asarray(nt._land_distance(jnp.asarray(m.b), jnp.asarray(fi), jnp.asarray(fj)))
    np.testing.assert_array_equal(d < 1e-5, m(fi, fj))
    exact = np.hypot(np.maximum(np.abs(fi - 10) - 0.5, 0), np.maximum(np.abs(fj - 10) - 0.5, 0))
    np.testing.assert_allclose(d, np.minimum(exact, nt.LAND_CAP), atol=1e-5)
