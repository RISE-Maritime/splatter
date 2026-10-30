#!/usr/bin/env python
"""Pure-Python, differentiable implementation of the SWOPP3 performance model.

An exact, dependency-light re-implementation of the model in
``core/src/lib.rs`` (the Rust source of truth). It exists for two reasons:

1. A readable, pure-Python implementation with no compiled dependency.
2. A **vectorized, differentiable** version that runs under both NumPy and
   `jax.numpy`, so the model can be embedded directly inside a JAX
   computation graph (e.g. the weather-routing optimizer
   `RISE-Maritime/timbers`, which expects a user-supplied
   ``power_fn(tws, twa_deg, swh, mwa_deg, v, wps) -> kW``).

The compiled Rust extension (`swopp3_performance_model`) remains the fast,
authoritative implementation for CPU/C consumers; this module is validated
against it (see ``test/test_differentiable.py``).

The vectorized, differentiable formulation follows the Python implementation
first developed by the authors of BERS (Precioso et al., arXiv:2605.31533) for
their weather-routing optimizer; the model itself is RISE's.

JAX note
--------
JAX defaults to float32. The model is defined in float64; enable 64-bit mode
before tracing to match the Rust output::

    import jax
    jax.config.update("jax_enable_x64", True)

Usage
-----
::

    import numpy as np
    from performance_model import predict_power, predict_power_batch

    predict_power(tws=10.0, twa=90.0, swh=2.0, mwa=45.0, v=8.0, wps=True)
    predict_power_batch(tws, twa, swh, mwa, v, wps=True)          # NumPy arrays

    # Differentiable JAX power_fn for timbers:
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    power_fn = make_power_fn(jnp)
"""

from __future__ import annotations

import math
import types

import numpy as np

__all__ = [
    "predict_power",
    "predict_power_no_wps",
    "predict_power_with_wps",
    "predict_power_batch",
    "make_power_fn",
]

# Folded model coefficients (fixed for the reference vessel), identical to
# core/src/lib.rs. Each rolls up the relevant physical quantities into a single
# multiplier for its contribution to total shaft power.
K_HULL = 4.134483888679617  # hull resistance: K_HULL * v^3
K_AERO = 0.153125  # aerodynamic drag
K_WAVE = 11.139517721321859  # added resistance in waves
WAVE_ANGLE_DECAY = 0.2893518518518519  # wave directional decay
K_SAIL = 0.85903125  # sail thrust
SAIL_ONSET_DEG = 10.0  # apparent-wind angle below which sails produce no thrust
SAIL_NONLINEARITY = 0.15  # sail polar nonlinearity

# Scalar backend: a namespace exposing the same call surface as numpy / jax.numpy
# so a single ``_predict`` implementation serves both scalars and arrays.
_SCALAR = types.SimpleNamespace(
    cos=math.cos,
    sin=math.sin,
    exp=math.exp,
    radians=math.radians,
    degrees=math.degrees,
    arctan2=math.atan2,
    abs=abs,
    maximum=max,
)


def _predict(xp, tws, twa_deg, swh, mwa_deg, v, wps: bool):
    twa = xp.radians(twa_deg)
    ux = tws * xp.cos(twa) + v
    uy = tws * xp.sin(twa)
    aws2 = ux * ux + uy * uy

    # Apparent-wind angle and mean wave angle, folded to [0, 180] degrees.
    awa = xp.abs(((xp.degrees(xp.arctan2(uy, ux)) + 180.0) % 360.0) - 180.0)
    mwa = xp.radians(xp.abs(((mwa_deg + 180.0) % 360.0) - 180.0))

    hull = K_HULL * v**3
    aero = K_AERO * aws2 * xp.cos(xp.radians(awa)) * v
    wave = K_WAVE * swh * swh * xp.exp(-WAVE_ANGLE_DECAY * mwa**3) * v**1.5

    total = hull + aero + wave

    if wps:
        s = xp.sin(xp.radians(awa - SAIL_ONSET_DEG))
        thrust = K_SAIL * aws2 * (s + SAIL_NONLINEARITY * s**3) * v
        total = total - xp.maximum(thrust, 0.0)

    return xp.maximum(total, 0.0)


# ---------------------------------------------------------------------------
# Scalar API (standard library only)
# ---------------------------------------------------------------------------
def predict_power_no_wps(tws, twa, swh, mwa, v) -> float:
    """Shaft power [kW] without wind propulsion (scalar)."""
    return _predict(_SCALAR, tws, twa, swh, mwa, v, wps=False)


def predict_power_with_wps(tws, twa, swh, mwa, v) -> float:
    """Shaft power [kW] with wind propulsion (scalar)."""
    return _predict(_SCALAR, tws, twa, swh, mwa, v, wps=True)


def predict_power(tws, twa, swh, mwa, v, *, wps: bool = False) -> float:
    """Shaft power [kW] — dispatches on ``wps`` (scalar)."""
    return _predict(_SCALAR, tws, twa, swh, mwa, v, wps=wps)


# ---------------------------------------------------------------------------
# Vectorized / differentiable API
# ---------------------------------------------------------------------------
def predict_power_batch(tws, twa_deg, swh, mwa_deg, v, *, wps: bool = False, xp=np):
    """Vectorized shaft power [kW].

    Pass ``xp=jax.numpy`` (with x64 enabled) for a differentiable,
    JIT/GPU-capable version; the default NumPy backend returns a plain array.
    Inputs are array-likes broadcastable against one another.
    """
    if xp is np:
        tws = np.asarray(tws, dtype=np.float64)
        twa_deg = np.asarray(twa_deg, dtype=np.float64)
        swh = np.asarray(swh, dtype=np.float64)
        mwa_deg = np.asarray(mwa_deg, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
    return _predict(xp, tws, twa_deg, swh, mwa_deg, v, wps=wps)


def make_power_fn(xp=np):
    """Return a ``power_fn(tws, twa_deg, swh, mwa_deg, v, wps) -> kW`` closure.

    Matches the signature expected by ``RISE-Maritime/timbers``. Use
    ``make_power_fn(jax.numpy)`` for the differentiable JAX version.
    """

    def power_fn(tws, twa_deg, swh, mwa_deg, v, wps=False):
        return _predict(xp, tws, twa_deg, swh, mwa_deg, v, wps=wps)

    return power_fn
