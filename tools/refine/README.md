# Continuous refinement (experimental)

`newton.py` refines a fixed-arrival route by damped Newton steps with a logarithmic barrier on the wind and wave
limits, the speed bounds and the distance to land. The waypoints of the starting route move along fixed normals
and in time; the Hessian is block tridiagonal, so a step is one banded Cholesky solve. Derivatives come from JAX.

It is a diagnostic tool and not part of the `splatter` package. The route it returns is a local optimum without
a guarantee, and the package's exactness and bit-identity do not extend to it. The limits are kept at sample
points with a small margin, not bounded along the leg as in `splatter/voxel.py`.

Typical use, starting from a lattice optimum (hours after departure, latitude, longitude):

```python
import newton as nt
F = nt.Fields(grid, frame0, hours[-1], land_mask)           # Era5Region, first frame, voyage length, GridMask
base, z0, geo = nt.setup(hours, lat, lon % 360.0, 300)      # about 300 waypoints
parts, objs, legs, frozen = nt.make_solver(F, base, z0, wps=True)
stages = nt.refine(parts, objs, z0, frozen)                 # one route per barrier stage
lat, lon, hours = nt.positions(stages[-1][0], geo)
```

Score every stage route with `splatter.evaluate.evaluate_track` and keep the lattice route unless a stage route
is feasible and lower: the refinement works on its own leg model and its limits are sampled.

Requires JAX (`pip install "splatter-router[refine]"`). Checks: `python -m pytest -q tools/refine`.
