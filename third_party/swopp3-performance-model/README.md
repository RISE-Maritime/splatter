# SWOPP3 Performance Model

A small, physics-based model that predicts the **shaft power required by a
wind-assisted ship** for a given set of wind and wave conditions. It was
developed by [RISE Research Institutes of Sweden](https://www.ri.se/) as part
of the [Joint Industry Project on Weather Routing and Speed Optimization](https://www.ri.se/en/maritime/project/joint-industry-project-on-weather-routing-and-speed-optimization)
and is published here as an open, reproducible benchmark — a common power model to evaluate and compare weather-routing and
speed-optimization methods against — not as a substitute for vessel-specific
engineering analysis.

<p align="center">
  <img src="docs/power-polar.png" alt="Required shaft power vs. wind angle at two true-wind conditions, with and without wind propulsion" width="520">
</p>

## The reference vessel

The model represents a single-skeg, **88 m general cargo ship** designed by RISE. She is equipped with:

- **four 138 m² generic two-element wingsails** — the wind propulsion system,
- a **controllable-pitch propeller**, and
- a **hypothetical electric propulsion system**.

## How the model works

Total shaft power is the sum of four physical contributions — calm-water effective power, aerodynamic drag, added resistance in waves, and (optionally)
wingsail thrust — evaluated from the apparent wind and the ship speed. See
**[`docs/MODEL.md`](docs/MODEL.md)** for the full description.

The core is implemented in Rust and exposed through both a **C ABI** (shared
library + header) and **Python bindings**.

## Repository layout

| Path | Contents |
|------|----------|
| `core/` | Rust core library — the model and its physics |
| `ffi/`  | C ABI: `cdylib` + cbindgen-generated header (`swopp3_performance_model.h`) |
| `py/`   | Python bindings (PyO3 / maturin), scalar + vectorized |
| `differentiable/` | Pure-Python (NumPy / JAX) differentiable implementation |
| `test/` | C and Python smoke + differentiable-model tests |
| `plots.ipynb` | Notebook plotting power polars from the Python bindings |
| `docs/` | Model documentation ([`MODEL.md`](docs/MODEL.md)), the README figure, and its generator |

## Installation

Pre-built shared libraries and Python wheels are attached to each
[GitHub Release](../../releases) for Linux x64 and Windows x64
(Python 3.8–3.13). macOS and ARM are not pre-built — build from source (below).

**Python** — download the matching wheel from a release and:

```bash
pip install swopp3_performance_model-<version>-<tag>.whl
```

**C** — download the shared library (`libswopp3_performance_model.so` on Linux,
`swopp3_performance_model.dll` on Windows) and the header from a release, then
include the header and link (`-lswopp3_performance_model`) or load it at runtime.

**Rust** — depend on the `core` crate directly. Pin it to a release from git:

```toml
[dependencies]
swopp3_performance_model = { git = "https://github.com/RISE-Maritime/swopp3-performance-model", tag = "v1.1.0" }
```

(The crate is dependency-free and contains no `unsafe` code; it can also be
published to [crates.io](https://crates.io/) for `cargo add`.)

## Usage

All implementations expose the same two functions (plus `*_batch` variants):

- `predict_with_wps(...)` — includes wind propulsion (sail) thrust.
- `predict_no_wps(...)` — excludes sail thrust.

### Rust

```rust
use swopp3_performance_model::{predict_with_wps, predict_no_wps};

// tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms
let power_kw = predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0);
println!("Required shaft power (with WPS): {power_kw:.2} kW");

// Vectorized: predict_with_wps_batch / predict_no_wps_batch write into a
// caller-provided output slice (see the crate docs).
```

API documentation is available via `cargo doc --open`.

### Python

```python
from swopp3_performance_model import predict_with_wps, predict_no_wps

# tws_ms, twa_deg, swh_m, mwa_deg, ship_speed_ms
power_kw = predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0)
print(f"Required shaft power (with WPS): {power_kw:.2f} kW")
```

### C

```c
#include "swopp3_performance_model.h"

double power_kw = swopp3_performance_model_predict_with_wps(12.0, 60.0, 2.0, 45.0, 8.0);
printf("Required shaft power (with WPS): %.2f kW\n", power_kw);
```

### Vectorized (batch) API

Each function has a `*_batch` form that evaluates many conditions at once. In
Python it takes five equal-length 1-D NumPy arrays and returns one array
(GIL released during compute — roughly 2–3× faster than an equivalent NumPy
expression):

```python
import numpy as np
from swopp3_performance_model import predict_with_wps_batch

power_kw = predict_with_wps_batch(tws, twa, swh, mwa, v)   # all np.ndarray of shape (N,)
```

In C, the caller provides input and output buffers of length `n`:

```c
void swopp3_performance_model_predict_with_wps_batch(
    const double *tws_ms, const double *twa_deg, const double *swh_m,
    const double *mwa_deg, const double *ship_speed_ms, double *out, uintptr_t n);
```

### Differentiable / JAX implementation

For use inside a JAX computation graph (e.g. the
[`RISE-Maritime/timbers`](https://github.com/RISE-Maritime/timbers) weather
router, which expects a differentiable `power_fn`), a pure-Python implementation
is provided in [`differentiable/`](differentiable/). It runs under both NumPy and
`jax.numpy` and is validated against the compiled model. The compiled extension
is faster for CPU batches but cannot be traced by JAX.

### Arguments

| Name | Description |
|------|-------------|
| `tws_ms` | True wind speed [m/s] |
| `twa_deg` | True wind angle [deg, 0° = head wind] |
| `swh_m` | Significant wave height [m] |
| `mwa_deg` | Mean wave angle [deg, 0° = head seas] |
| `ship_speed_ms` | Ship speed through water [m/s] |

**Returns:** total shaft power requirement [kW]. `predict_with_wps` returns `0`
when the sails alone provide sufficient thrust.

### Consistency

The four interfaces — Rust core, C ABI, Python bindings, and the
[`differentiable/`](differentiable/) NumPy/JAX implementation — evaluate the
same model and are cross-checked against each other and against pinned golden
values (see `test/`).

## Building from source

Requires a [Rust toolchain](https://rustup.rs/). The C header is committed and
refreshed by [`cbindgen`](https://github.com/mozilla/cbindgen) when it is
installed (the build does not require it).

```bash
# Core library + tests
cargo test -p swopp3_performance_model

# C ABI shared library (+ header regeneration if cbindgen is installed)
cargo build -p swopp3_performance_model_ffi --release
```

For the Python bindings and the plotting notebook, install the development
dependencies (the included dev container does this automatically):

```bash
pip install -r requirements-dev.txt

# Build a Python wheel
cd py && maturin build --release
```

## Acknowledgements

Developed by RISE Research Institutes of Sweden within the
[Joint Industry Project on Weather Routing and Speed Optimization](https://www.ri.se/en/maritime/project/joint-industry-project-on-weather-routing-and-speed-optimization).

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE)
and [`NOTICE`](NOTICE). If you use this model in published work, please cite it;
see [`CITATION.cff`](CITATION.cff).
