# SPLATTER

**S**lab-**P**ara**L**lel **A**rrival-**T**ime **T**rellis **E**xact **R**outing: exact, deterministic
fixed-arrival weather routing on the GPU.

Weather routing with a fixed arrival time chooses a ship's track and speed together to minimise propulsion energy
within limits on wind and waves. With arrival time in the state, the problem is a shortest-path problem on a
time-expanded graph. SPLATTER solves it exactly on one graphics card. On the benchmark instances,
the GPU and CPU reference solvers returned identical cost bits under the prescribed arithmetic.

The paper *SPLATTER: A fast, deterministic and exact algorithm for ship weather routing* describes
the method and its evaluation. Run `bash paper/reproduce.sh` to regenerate the tables, figures and
statistics from saved results on a CPU. See the [dependencies and instructions](paper/README.md).

## The idea

A state `(v, t)` is a lattice node `v` at time slot `t`, and an arc sails an edge `u → v` in `k` slots, which fixes
the speed. The cost of an arc is the shaft energy from a ship performance model over the weather it meets. Every
arc moves forward in time, so the graph is acyclic in time and the optimum follows from one sweep over the slots:

```
E[v, t] = min over in-edges (u → v) and slot counts k of  E[u, t − k] + cost(u → v, departing t − k, k)
```

Every arc takes at least `κ` slots. The states of `κ` consecutive slots, a time slab, therefore depend only on
earlier slots, and the solver evaluates a whole slab in one kernel launch, one thread per state.

* **Exact on the lattice.** The recursion returns the same optimum as Dijkstra's algorithm on the same graph. A
  candidate is skipped only when its source state alone already reaches the best value found (costs are
  non-negative), and each thread first tries the candidate that won at the same node one slab earlier.
* **Deterministic.** Each thread writes only its own state and examines its candidates in a fixed order with a
  strict `<`, so there are no atomics and no races.
* **The same bits on GPU and CPU.** The arc cost uses only correctly rounded operations (`+ − × ÷ √`, no `exp`
  or trigonometry; the wave directional factor is a fixed polynomial) and is compiled without fused multiply-add
  (`--fmad=false`). The Rust solvers in `baseline/` repeat it operation for operation.
* **Shared weather samples.** An arc's energy uses the power at its start node, its midpoint and its end node.
  These points are shared between edges, so a first kernel interpolates the weather once per sample point and
  time, and the relaxation reads that table.
* **Limits.** Wind and wave limits are either sampled at those points with a penalty, or bounded over every
  space-time cell (voxel) an arc crosses, with the route of least violation as a fallback when no route keeps
  them.
* **Every arrival time from one solve.** The sweep passes every arrival slot on its way to the last one, so the
  optimum for all arrival times in an interval comes from one solve.

## Results of the preprint

Two ocean passages (Santander to a point off New York in 354 h, Tokyo to Los Angeles in 583 h), a departure at
12:00 UTC on every day of 2024, a ship with and without wingsails (the
[SWOPP3 performance model](https://github.com/RISE-Maritime/swopp3-performance-model)), hourly ERA5 wind at 0.25°
and waves at 0.5°. Lattice of 30 nm stages, 10 nm lanes and 15 min slots (5 to 22 million states), speeds of 2 to
16 kn. One NVIDIA RTX A2000 (12 GB, 70 W) and one Intel Core i5-13400 (16 threads). The settings are those of
`paper/common.py`; the package's own defaults differ (4 to 13 kn, ETOPO1 land mask).

![solve time per voyage](docs/speed.png)

* **Bit identity.** On 24 benchmark solves the GPU and the CPU slab DP on 16 threads returned the same cost bits and
  the same route, as did the slab DP on one thread (four of the solves) and Dijkstra's algorithm (the 12 with
  sampled limits). The three solvers also agreed on the cost bits on 12 lattices of a scaling series, and the GPU
  returned the same cost and route for 32 to 512 threads per block.
* **Speed.** With sampled limits the median solve takes 0.26 s on the Atlantic and 1.00 s on the Pacific, and the
  1464 voyages of the year take 16 min. On the benchmark instances the CPU slab DP on 16 threads takes 19 to 21
  times as long, and Dijkstra's algorithm 245 to 539 times. With voxel limits the medians are 1.95 s and 6.00 s.
* **The slab.** One kernel launch per slot in place of one per slab takes 4.7 and 4.3 times as long.

  ![slab](docs/slab.png)

* **Scaling.** On 12 Atlantic lattices the solve time grows approximately linearly with the number of arcs, by
  about 0.083 s per 10⁹ arcs above an offset of 0.08 s.

  ![scaling](docs/scaling.png)

* **Voxel limits.** They removed all time over the limits on the 1464 voyages, checked by the evaluator at
  0.1 h and 0.01 h steps, at 0.06 to 2.1% more energy than sampled limits.
* **Lattice error.** Halving the lane spacing and doubling the lateral moves lowers the mean energy by 1 to 4%, and
  local continuous refinement (`tools/refine/`) lowers it by a further 0.7 to 6.2%. Refinement also changes
  how weather limits are checked, so this reduction cannot isolate the effect of lattice resolution.
* **Energy against arrival time.** The optimum for the 385 arrival slots within ±48 h costs 1.2 to 1.4 times one
  solve in the median.

  ![arrival curves](docs/arrival.png)

Reported energies are not the solver's. Every route is sailed again by an independent evaluator
(`splatter/evaluate.py`) that follows each leg's WGS84 geodesic at constant speed and uses the performance model as
published, in double precision, at steps of at most 0.1 h.

## Ensembles and limits

The weather may carry an ensemble axis (`splatter.weather.Ensemble`, e.g. the 51 ECMWF ENS members; frames may be
unevenly spaced). The arc cost is then the member-weighted sum of each member's cost, so these objectives are
solved exactly on the lattice:

* **expected energy** (uniform weights), the **control member's** energy (weight on member 0), or any mix;
* **soft limits**: a penalty per violated limit per member (wind speed, wave height and a shaft-power ceiling
  `Config.p_max_kw`), so the objective carries the expected penalty;
* **hard limits as a pointwise chance constraint** (`Config.hard`, `Config.eps`): at every sample point at most a
  fraction `eps` of the members may exceed a limit;
* **limits with a fallback** (`Config.fallback`, with `hard`): the state cost is the pair (violation, energy),
  ordered lexicographically, so the solve returns the least-energy route among those of least time-integrated
  violation. The violation is member 0's largest relative excess over the limits (`safety="control"`), or the
  share of members over a limit above `eps` (`safety="share"`);
* **voxel limits** (`Config.voxel`, with `fallback`): wind speed and wave height are bounded along each arc's track
  as sailed at constant speed, a straight segment in grid index and time. Inside a voxel (a weather-grid cell,
  refined `voxel` times, over a time bin of `voxel_dt_h`) the weather is trilinear, so the wave height and, by the
  triangle inequality, the wind speed anywhere in it are at most its largest corner value. A route of zero
  violation then keeps the limits at every point of its track. Members are folded into the bound, so the check
  costs the same for one member as for 51.

A joint chance constraint over the whole voyage, or a risk measure of the voyage energy, is not additive along the
route and is not solved exactly. With more than one member the sample table is kept as a ring over the slots one
slab reads (`GpuSolver(ring=True)`, the default for ensembles), so 51 members fit on a 12 GB card.

## Using the package

```python
from splatter import Era5Region, DeviceWeather, GpuSolver, prepare, route_config

w = Era5Region("atl")                          # data/atl_*.npy from tools/prep_weather.py
h0 = w.hour_index("2024-01-15T12:00")          # departure, hours after the weather's t0
g, _ = prepare("atl", route_config("atl", hard=True), w, h0)
cost_kwh, nodes, slots = GpuSolver(g, DeviceWeather(w), h0, wps=1).solve()
lat, lon, hours = g.lat[nodes], g.lon[nodes], slots * g.cfg.dt_h
```

Re-planning on the same lattice: `resume(base, cfg, w, hours, v)` from a node v of the graph `base` from
`build_graph`, or `resume(base, cfg, w, hours, v, u, (lat, lon))` from a position on the edge u -> v (the ship
sails on to v at a speed the solve chooses, then on along the lattice); pass the result to `prepare` as `g`.
Every route the earlier plan could still take stays available, and with unchanged weather and arrival the
re-plan from a node is the earlier optimum's tail.

Routes are a `ROUTES` name or `(A, B, hours[, region])`; land is any callable `mask(lat, lon) -> bool`
(`splatter.land.GridMask`; default the region's ETOPO1 mask). Ensembles: `Ensemble(lat, lon, steps, u10,
v10, swh, mwd, t0)` or `Ensemble.from_npz(...)`, and `GpuSolver(..., weights=...)`.

## Tests

`python3 -m pytest` (needs the GPU, `data/` and Rust; about 8 min). On a coarse Atlantic lattice it checks that the
GPU solver, the CPU slab DP and CPU Dijkstra return the same optimum to the bit and the same path, for soft and
hard limits, binding limits and a power ceiling, with and without sails, and for a 4-member ensemble with uneven
frame spacing (expected cost, control member, member weights, chance constraint). It also checks that the full
and ring sample tables agree, that repeated solves are identical, that the chance constraint relaxes monotonically
in `eps`, that hard-limit routes keep the limits in the independent evaluator, that a route planned with the voxel
bound keeps the limits along its whole track (0.01 h sampling) where the sample-point check does not, that a
re-plan from a node of an optimal route is that route's tail and one from a point on an edge agrees with the CPU
slab DP, and that on the production lattice the solver's cost is within 1% of the evaluator's.

The hosted CI (`.github/workflows/ci.yml`) has no GPU and no weather data. It runs the Rust test of the cost
function against the performance model crate, builds the reference solvers, and runs the checks of
`tools/refine` that need no data.

## Layout

| path | contents |
|---|---|
| `splatter/weather.py` | weather sources: `Era5Region` (prepared ERA5), `Ensemble` (member-stacked fields, e.g. ENS) |
| `splatter/land.py` | exclusion masks: `GridMask` (any raster), `etopo` (ETOPO1 land, optional depth limit) |
| `splatter/lattice.py` | route-aligned graph, land and sea-ice masking, time windows, `Config` |
| `splatter/kernels.cu` | CUDA kernels: weather sample table, voxel bound, time-slab relaxation, backtrack |
| `splatter/voxel.py` | edge footprints in the refined weather grid for the voxel bound (`Config.voxel`) |
| `splatter/gpu_solver.py` | CuPy driver; a window of weather frames stays resident on the GPU and slides forward with the departures |
| `splatter/evaluate.py` | independent fine-step evaluation with the published model |
| `splatter/export.py` | writes an instance for the Rust solvers |
| `baseline/` | Rust: Dijkstra and the CPU slab DP on exported instances (ensembles included); cost-function mirror and a test against the reference model |
| `tests/` | exactness and determinism tests (pytest) |
| `paper/` | the runs, tables and figures of the preprint |
| `tools/prep_weather.py` | crops ERA5 (monthly CDS files) to the route regions, or any box and period: wind at 0.25°, waves at 0.5°, hourly |
| `tools/fetch_etopo.py` | downloads ETOPO1 for both route regions from NOAA ERDDAP |
| `tools/fit_wave_factor.py` | fits the polynomial for the wave directional factor |
| `tools/run_benchmark.py` | both passages, all 366 departures, with and without sails, optimum and great circle |
| `tools/bench.py` | GPU against CPU solve times and the bit-identity checks |
| `tools/scaling.py` | solve time against lattice size, all three solvers |
| `tools/lattice_check.py` | the optimum on finer lattices, scored by the evaluator |
| `tools/arrival_curves.py`, `tools/arrival_stats.py` | energy against arrival time, one solve per departure |
| `tools/resolution_sweep.py`, `tools/table_build_time.py` | time and memory against resolution; time of the sample-table build |
| `tools/plots.py`, `tools/plot_results.py` | plots of the outputs of the tools above |
| `tools/refine/` | experimental: continuous refinement of a lattice route (banded Newton with a barrier, JAX); not part of the package, see its README |
| `third_party/swopp3-performance-model` | the vendored performance model (Apache-2.0) |

## Reproduce

```bash
pip install -e ".[gpu,test]" netCDF4          # netCDF4 is needed by tools/prep_weather.py only
python3 tools/prep_weather.py --cds DIR        # about 15 min, writes data/*.npy (about 16 GB); --out DIR, or set SPLATTER_DATA
python3 tools/fetch_etopo.py                   # ETOPO1 land mask, data/etopo/
(cd baseline && cargo build --release && cargo test --release)
python3 -m pytest                              # exactness tests (about 8 min)
```

See [the paper instructions](paper/README.md) for the full experiments.

## Citation

See `CITATION.cff`. The software is licensed under Apache-2.0 (`LICENSE`, `NOTICE`).
The [experimental results](paper/results/README.md) are licensed under [CC BY 4.0](paper/results/LICENSE).
