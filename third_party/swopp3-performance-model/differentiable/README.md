# Differentiable (NumPy / JAX) implementation

`performance_model.py` is an exact, dependency-light re-implementation of the
model in [`../core/src/lib.rs`](../core/src/lib.rs) (the Rust source of truth).

Use it when you need the model **as plain array math** rather than a compiled
extension — in particular, a **differentiable** version that runs under
`jax.numpy` and can be embedded inside a JAX computation graph.

It exposes scalar functions, a NumPy-vectorized `predict_power_batch`, and a
`make_power_fn(xp)` factory returning a `power_fn(tws, twa_deg, swh, mwa_deg, v,
wps)` closure — the signature expected by the
[`RISE-Maritime/timbers`](https://github.com/RISE-Maritime/timbers) weather
router.

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)   # the model is defined in float64
from performance_model import make_power_fn

power_fn = make_power_fn(jnp)               # differentiable, jittable, GPU-capable
```

For bulk CPU evaluation, prefer the compiled `swopp3_performance_model`
package (its `predict_*_batch` functions are ~2–3× faster than NumPy). This
implementation is validated against that compiled model to < 1e-6 kW in
[`../test/test_differentiable.py`](../test/test_differentiable.py).

> The compiled extension cannot be traced by JAX, so it is **not** suitable as a
> `power_fn` inside timbers' differentiable optimizer — that is exactly what
> this module is for.

## Credit

The vectorized, NumPy/JAX formulation here follows the differentiable Python
implementation first developed by the authors of **BERS** (Precioso et al.,
[arXiv:2605.31533](https://arxiv.org/abs/2605.31533)) for their weather-routing
optimizer. The performance model itself is RISE's; this module re-implements it
directly from the Rust source of truth.
