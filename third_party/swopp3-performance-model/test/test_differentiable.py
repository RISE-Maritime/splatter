"""Validate the differentiable (NumPy/JAX) implementation against the compiled
model and golden values, and (if JAX is installed) check the JAX backend.

Run directly: ``python test/test_differentiable.py`` (no pytest required).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "differentiable"))
import performance_model as ref  # noqa: E402

# Golden values from the Rust source of truth (core/src/lib.rs tests).
GOLDEN = [
    # tws, twa, swh, mwa, v, wps, expected_kw
    (12.0, 60.0, 2.0, 45.0, 8.0, True, 2329.128_382_522_68),
    (10.0, 50.0, 2.0, 90.0, 5.144, True, 511.122_048_915_490_6),
    (12.0, 60.0, 2.0, 45.0, 8.0, False, 3292.232_247_208_213_7),
    (10.0, 50.0, 2.0, 90.0, 5.144, False, 858.622_917_938_654_4),
]


def test_scalar_golden():
    for tws, twa, swh, mwa, v, wps, exp in GOLDEN:
        got = ref.predict_power(tws, twa, swh, mwa, v, wps=wps)
        assert abs(got - exp) < 1e-6, (tws, twa, swh, mwa, v, wps, got, exp)
    print("scalar implementation vs golden: OK")


def test_batch_matches_scalar():
    rng = np.random.default_rng(7)
    n = 20_000
    a = [rng.uniform(0, 25, n), rng.uniform(0, 360, n), rng.uniform(0, 8, n),
         rng.uniform(0, 360, n), rng.uniform(0.5, 12, n)]
    for wps in (True, False):
        batch = ref.predict_power_batch(*a, wps=wps)
        scalar = np.array([ref.predict_power(a[0][i], a[1][i], a[2][i], a[3][i], a[4][i], wps=wps)
                           for i in range(1000)])
        assert np.max(np.abs(batch[:1000] - scalar)) < 1e-9
    print("numpy batch vs scalar: OK")


def test_vs_compiled():
    try:
        import swopp3_performance_model as comp
    except ImportError:
        print("compiled module not installed: SKIP compiled comparison")
        return
    rng = np.random.default_rng(11)
    n = 50_000
    tws, twa, swh, mwa, v = (rng.uniform(0, 25, n), rng.uniform(0, 360, n),
                             rng.uniform(0, 8, n), rng.uniform(0, 360, n),
                             rng.uniform(0.5, 12, n))
    for wps in (True, False):
        ref_v = ref.predict_power_batch(tws, twa, swh, mwa, v, wps=wps)
        comp_v = (comp.predict_with_wps_batch if wps else comp.predict_no_wps_batch)(
            tws, twa, swh, mwa, v)
        err = float(np.max(np.abs(ref_v - comp_v)))
        assert err < 1e-6, f"wps={wps} max err {err}"
    print("numpy implementation vs compiled Rust: OK (max err < 1e-6)")


def test_jax_backend():
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
    except ImportError:
        print("jax not installed: SKIP jax backend")
        return
    rng = np.random.default_rng(13)
    n = 5000
    arrs = [rng.uniform(0, 25, n), rng.uniform(0, 360, n), rng.uniform(0, 8, n),
            rng.uniform(0, 360, n), rng.uniform(0.5, 12, n)]
    for wps in (True, False):
        np_v = ref.predict_power_batch(*arrs, wps=wps)
        jx_v = np.asarray(ref.predict_power_batch(*[jnp.asarray(x) for x in arrs], wps=wps, xp=jnp))
        assert np.max(np.abs(np_v - jx_v)) < 1e-9, f"jax vs numpy wps={wps}"
    # Differentiability: gradient of power w.r.t. ship speed must be finite.
    power_fn = ref.make_power_fn(jnp)
    g = jax.grad(lambda v: power_fn(10.0, 50.0, 2.0, 45.0, v, True))(8.0)
    assert jnp.isfinite(g), g
    print(f"jax backend vs numpy: OK; dP/dv at v=8 = {float(g):.3f} kW/(m/s) (differentiable)")


if __name__ == "__main__":
    test_scalar_golden()
    test_batch_matches_scalar()
    test_vs_compiled()
    test_jax_backend()
    print("all differentiable-model checks passed")
