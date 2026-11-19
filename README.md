# SPLATTER

**S**lab-**P**ara**L**lel **A**rrival-**T**ime **T**rellis **E**xact **R**outing.

Deterministic, graph-based minimum-energy / fixed-ETA weather routing on the GPU, benchmarked on two ocean
crossings (Santander → New York, 354 h; Tokyo → Los Angeles, 583 h; departures daily at 12:00 UTC through
2024; with and without wingsails) using ERA5 wind + waves and the SWOPP3 performance model
(RISE-Maritime/swopp3-performance-model).

**Headline:** on the same time-expanded graph, the GPU solver returns the *bit-identical* optimum
of a CPU Dijkstra **240–580× faster** (one RTX A2000 vs one CPU core, medians: 26 s → 0.09 s Atlantic,
163 s → 0.33 s Pacific), and 16–32× faster than the same DAG algorithm on 16 CPU threads (26–32× with
soft limits).
The same solve also yields the optimum for every arrival time within ±48 h at 1.3–1.5× the cost.
Hard wind/wave limits are supported at ~2–3× the cost; the optimum stays bit-identical to the CPU.
A full year of the benchmark (2 routes × 366 departures × with/without sails = 1,464 optimal routes)
takes ~5 GPU-minutes instead of an estimated ~32 CPU-hours with Dijkstra. See [Results](#results).

## The idea

Minimum energy with a fixed passage time requires time as part of the state, so the search runs on a
**time-expanded graph**: state `(v, t)` means "at graph node `v` at time slot `t`" (dt = 15 min),
and an edge `(u→v, k)` means "sail edge u→v in `k` slots" (which fixes the speed `len / (k·dt)`).
The cost is the energy `P(weather, heading, speed) · k·dt` from the performance model, plus a
penalty for any time spent above the TWS 20 m/s / Hs 7 m limits (or, with hard limits, no such edge).

Dijkstra solves this with a priority queue: inherently sequential and memory-latency bound.
But **every edge moves forward in time**, so the time-expanded graph is a DAG whose topological
order is just time. Exact shortest paths therefore come from a synchronous sweep over time:

```
E[v, t] = min over in-edges (u→v) and durations k of  E[u, t−k] + cost(u→v, depart t−k, k)
```

And because every edge takes **at least `kmin` slots**, the `kmin` time layers `t0 … t0+kmin−1`
depend only on earlier layers. They are relaxed **in one kernel launch** ("time slab"), one GPU
thread per (node, slot): ~V·kmin ≈ 100k–280k threads per launch, ~140–240 launches per route.

Properties:

* **Exact**: same optimum as Dijkstra on the same graph (not a heuristic or approximation).
* **Deterministic**: pull-style relaxation (each thread owns its output state), fixed loop
  order, strict `<` tie-break: no atomics and no races. Repeated runs, block sizes and register
  limits all give bit-identical results.
* **Bit-identical to the CPU**: the cost function uses only IEEE-exact operations
  (`+ − × ÷ √` and one fixed polynomial for the wave directional factor; no trigonometry or `exp`;
  compiled with `--fmad=false`).
  The Rust baseline mirrors it op-for-op, so GPU, CPU-DP and CPU-Dijkstra optima match to the bit.
* **Generic graph**: the kernel consumes fixed-degree in-edge lists (CSR-like), so any spatial
  graph works. The route-aligned lattice below is just the instance used here.
* **Cheap per candidate**: an edge's cost integrates power over three weather samples, at its
  start node, its midpoint and its end node. These points are shared: every edge into a node shares
  the node, and all edge midpoints lie on a half-step lattice. So a short pre-pass
  (`build_samples`) interpolates the weather once per (sample point, time) actually needed, and the
  inner loop is just two table reads plus the heading/speed-dependent power. Threads are laid out
  so that neighbouring lanes take neighbouring time slots of the same node, which makes those
  reads contiguous.
* **Exact pruning**: a candidate is skipped when the cost of its source state already reaches the
  best total found so far (costs are ≥ 0). Each thread first evaluates the in-edge and duration
  that won for the same node one slab earlier, so the bound is tight from the start (this cuts the
  evaluated candidates by ~25%).

### Graph / discretisation

| item | value |
|---|---|
| lattice | stages every ~30 nm along the great circle × lateral offsets every 10 nm (±600 nm Atlantic, ±900 nm Pacific) |
| edges | stage s → s+1, lateral change ≤ 4 (≤ ~53° off the GC heading); edges crossing land or sea ice removed (below) |
| land | ETOPO1 1 arc-minute relief (NOAA, `tools/fetch_etopo.py`): a node or edge is blocked if any check point along it (every 0.5 nm on the great circle) lies in or next to a cell with altitude > 0 m. The one-cell margin makes the check conservative: no edge can clip a land cell between check points (to 75° N). No depth limit and no port exemption: the benchmark has no shallow-water rule, and all four endpoints are 8–99 nm offshore. Static, built once per route (2.5 s Atlantic, 4.9 s Pacific). |
| sea ice | an ERA5 wave-data gap at any hour of the voyage window, in a 0.5° cell that has wave data at some other hour |
| time slot | 0.25 h; speeds 4–13 kn → 10–50 slots per edge |
| sizes | Atlantic: 11.5k nodes, 75k edges, ~3.8 M reachable states, ≤ 0.9 G (state, edge, k) relaxations; Pacific: 28k nodes, 190k edges, ~16 M states, ≤ 3.7 G relaxations |
| weather in cost | power at start node, edge midpoint and end node (composite trapezoid rule, weights ¼ ½ ¼), each at its own time; weather bilinear in space, linear in time; hourly ERA5 at native resolution: 10 m wind on the 0.25° grid, waves (Hs, mean direction) on the 0.5° grid |
| time windows | each node's feasible slot range from earliest/latest arrival (kmin/kmax path sums), applied identically in all solvers |
| distances | edge length and heading from the WGS84 geodesic (Karney's algorithm, via `pyproj`), computed once on the CPU and passed to the solvers as data. Node positions are laid out with spherical n-vectors. |

Reported KPIs are **not** taken from the solver. Every route is re-evaluated independently with the
official float64 model (`differentiable/performance_model.py` from the performance-model repo) at 6-minute
steps with trilinear weather interpolation, sailing each leg along its WGS84 geodesic at constant
speed (`splatter/evaluate.py`). The solver's internal energy
of the chosen route is typically within ~0.05–0.5% of this independent evaluation. The exception is
Pacific with sails: the voyages need so little energy (often 30–60 MWh) that sail-thrust sampling
error matters, and the solver is ~1.6% optimistic on average, up to ~27% on single days.

Sampling choices were checked against this evaluator. A single sample per edge let the optimizer
exploit the coarse sampling, and it was up to 9% optimistic. Simpson weights (1/6, 2/3, 1/6) put most
of the weight on the midpoint and behaved similarly. The trapezoid weights used here match the
accuracy of the earlier scheme (three points at 1/6, 1/2, 5/6 of each edge, which cannot be shared
between edges). The routes they choose use 0.3% (Atlantic) and 0.7% (Pacific) more energy with sails,
and the same energy without sails. They also spend more time above the wind/wave limits, because
short exceedances between the fixed sample points are missed more often. Mean hours over the
limits rose from 0.48–0.57 h to 0.89–0.97 h per Pacific voyage, and from 0.10–0.12 h to 0.15–0.19 h
per Atlantic voyage. In exchange the solve is ~3–4× faster.

## Results

### Speed and exactness (`out/bench.json`, `tools/bench.py`)

![timing](docs/timing.png)

| route | departure | WPS | limits | GPU [s] | Dijkstra 1 core [s] | CPU slab-DP 16 thr [s] | speedup vs Dijkstra | vs 16-thr DP | optimum bit-identical |
|---|---|---|---|---|---|---|---|---|---|
| atl | 2024-01-15 | yes | soft | 0.106 | 30 | 2.8 | 283× | 26× | ✓ |
| atl | 2024-01-15 | yes | hard | 0.370 | 88 | 5.7 | 238× | 15× | ✓ |
| atl | 2024-01-15 | no | soft | 0.104 | 36 | 2.8 | 349× | 27× | ✓ |
| atl | 2024-04-15 | yes | soft | 0.081 | 22 | 2.1 | 276× | 26× | ✓ |
| atl | 2024-04-15 | no | soft | 0.083 | 25 | 2.2 | 301× | 27× | ✓ |
| atl | 2024-07-15 | yes | soft | 0.093 | 27 | 2.5 | 290× | 27× | ✓ |
| atl | 2024-07-15 | no | soft | 0.089 | 29 | 2.5 | 319× | 28× | ✓ |
| atl | 2024-10-15 | yes | soft | 0.095 | 26 | 2.6 | 273× | 27× | ✓ |
| atl | 2024-10-15 | no | soft | 0.093 | 26 | 2.5 | 279× | 27× | ✓ |
| pac | 2024-01-15 | yes | soft | 0.348 | 132 | 9.2 | 381× | 26× | ✓ |
| pac | 2024-01-15 | yes | hard | 0.980 | 371 | 20.1 | 379× | 20× | ✓ |
| pac | 2024-01-15 | no | soft | 0.349 | 202 | 9.8 | 579× | 28× | ✓ |
| pac | 2024-07-15 | yes | soft | 0.297 | 149 | 9.6 | 503× | 32× | ✓ |
| pac | 2024-07-15 | no | soft | 0.313 | 176 | 10.1 | 562× | 32× | ✓ |

"Bit-identical" means the same float32 cost bits and the same path from GPU, Dijkstra and the 16-thread DP.

* Hardware: NVIDIA RTX A2000 12 GB (a 70 W card) vs 16 logical CPU cores (WSL2). GPU time is the
  full solve: initialisation, all slab launches, backtracking, and copying back the path.
* Every GPU solve was repeated 5× with identical cost and path. Results are also unchanged under
  different block sizes, register limits, and the position and size of the GPU weather window.
* This run is of the packaged solver (2026-10-25), whose kernel also handles ensembles: every optimum is
  bit-identical to the earlier run (`out/bench_router_prepackage.json`), and GPU times are within ~2%.
* Single-threaded slab-DP is faster than Dijkstra (18 s vs 30 s Atlantic, 60 s vs 132 s Pacific).
  The DAG sweep evaluates more candidates than Dijkstra, but it needs no heap and its seeded
  pruning skips many of them. The GPU speedup comes from the DAG reformulation exposing ~10⁵
  independent relaxations per launch.
* All solvers share the weather sample table and the cost formula, so the CPU baselines got the
  same per-candidate savings as the GPU (Dijkstra ~1.6×, 16-thread DP ~3× faster than with the
  earlier per-edge sampling). The table build is included in every solver's time.
* History on this hardware: per-edge sampling with 0.5° wind took 0.25 s / 1.0 s (Atlantic / Pacific)
  on the GPU. Moving to 0.25° wind made that 0.30 s / 1.33 s. Shared sample points plus a
  table, coalesced thread layout, seeded pruning and the polynomial wave factor bring it to
  0.09 s / 0.33 s.
* Caveats: the Dijkstra baseline is plain (binary heap, lazy deletion, the same time-window
  pruning as the GPU, stopping at the target). An A* heuristic does not help much here, because
  with sails the power can drop to 0, so no strong admissible lower bound on energy is available.
* Hard limits (`cfg.hard`) cost 2–3× in solve time (benchmark year: 0.21 vs 0.09 s Atlantic, 0.74 vs 0.34 s
  Pacific): a candidate that would become a state's new best is also checked against the limits at the evaluator's 6-minute sub-steps (below). The CPU solvers run the same
  check and stay bit-identical.

### Scaling (`out/scaling.json`, `tools/scaling.py`)

![scaling](docs/scaling.png)

Atlantic, 2024-01-15, with sails, soft limits; one lattice dimension varied at a time from the base lattice
(15 min, ±600 nm, 30 nm stages, D = 4). Stage spacings of 60 / 15 nm use D = 8 / 2 so the heading range stays the same.

| series | value | time-expanded edges [10⁹] | GPU [s] | 16-thr DP [s] | Dijkstra [s] | vs Dijkstra | vs DP16 | optimum [MWh] |
|---|---|---|---|---|---|---|---|---|
| time slot | 30 min | 0.21 | 0.050 | 0.97 | 6.3 | 125× | 19× | 189.4 |
| | 15 min (base) | 0.84 | 0.104 | 2.65 | 28.1 | 269× | 25× | 188.4 |
| | 10 min | 2.03 | 0.209 | 5.77 | 76.1 | 364× | 28× | 183.5 |
| | 7.5 min | 3.54 | 0.322 | 9.57 | 146.5 | 455× | 30× | 184.4 |
| corridor | ±300 nm | 0.49 | 0.069 | 1.62 | 12.0 | 175× | 23× | 208.0 |
| | ±900 nm | 1.05 | 0.130 | 3.32 | 40.4 | 311× | 26× | 188.4 |
| stage spacing | 60 nm (D = 8) | 1.63 | 0.168 | 4.26 | 39.3 | 234× | 25× | 187.6 |
| | 15 nm (D = 2) | 0.46 | 0.086 | 2.36 | 21.5 | 251× | 28× | 199.9 |
| lateral moves | D = 1 | 0.11 | 0.030 | 0.75 | 3.2 | 107× | 25× | 255.6 |
| | D = 2 | 0.32 | 0.058 | 1.44 | 11.7 | 201× | 25× | 217.0 |
| | D = 6 | 1.52 | 0.165 | 4.01 | 46.0 | 278× | 24× | 186.1 |
| | D = 8 | 2.41 | 0.233 | 5.49 | 64.3 | 276× | 24× | 186.0 |

* All 15 instances are bit-identical across the three solvers.
* GPU time grows sub-linearly with problem size: the smallest lattices do not fill the card, and fixed costs
  (table build, launches) dominate. The DP16 ratio stays at 19–30× throughout; the Dijkstra ratio grows with
  size because Dijkstra's heap work grows faster than the DAG sweep's.
* The optimum is not monotone in the time slot (10 min is cheaper than 7.5 min): the lattices are not nested,
  since the speeds an edge can take (30 nm / k slots) differ between them. Solver-internal energies; see the
  lattice check below for evaluated ones.

### Benchmark cases, all 366 departures of 2024 (`out/benchmark/`)

![energy](docs/energy_2024.png)

Soft limits (`out/benchmark/`):

| case | mean energy [MWh] | median | mean sailed [nm] | voyages with wind > 20 m/s | voyages with Hs > 7 m | mean hours over limits |
|---|---|---|---|---|---|---|
| atl_opt_sails | 134.7 | 125.9 | 3100 | 5% | 7% | 0.16 |
| atl_opt_nosails | 204.1 | 192.1 | 3047 | 6% | 5% | 0.17 |
| atl_gc_sails | 254.7 | 206.1 | 2833 | 15% | 19% | 3.56 |
| atl_gc_nosails | 311.6 | 250.3 | 2833 | 15% | 19% | 3.56 |
| pac_opt_sails | 59.6 | 57.4 | 4943 | 33% | 30% | 0.87 |
| pac_opt_nosails | 195.3 | 191.9 | 4777 | 24% | 33% | 1.03 |
| pac_gc_sails | 159.2 | 139.9 | 4663 | 29% | 36% | 9.59 |
| pac_gc_nosails | 253.3 | 223.0 | 4663 | 29% | 36% | 9.59 |

Hard limits with a soft fallback (`python3 tools/run_benchmark.py --hard` → `out/benchmark_hard/`):

| case | mean energy [MWh] | vs soft | voyages over a limit | max hours over | fallbacks to soft | GPU mean / p95 [s] |
|---|---|---|---|---|---|---|
| atl_opt_sails | 134.8 | +0.1 | 0 | 0 | 0 | 0.21 / 0.38 |
| atl_opt_nosails | 204.1 | +0.0 | 2 | 0.1 | 0 | (both Atlantic cases) |
| pac_opt_sails | 60.0 | +0.4 | 3 | 0.1 | 0 | 0.74 / 1.31 |
| pac_opt_nosails | 195.6 | +0.3 | 7 | 0.2 | 0 | (both Pacific cases) |

(Soft limits: 0.086 / 0.100 s Atlantic, 0.342 / 0.376 s Pacific.)

Each case gives `<case>.csv`, one row per departure, and one track file per departure in `tracks/<case>/`.
Distances are WGS84 geodesics: the great circles are 2833 / 4663 nm. The optimised route is never worse than
the great circle, except on 8 pac_opt_nosails days. On 7 of them the great circle spends 35–80 h above the limits, and the
optimiser pays 1–18% more energy to stay (almost) within them. On the eighth, both are within the limits and the
lattice route costs <0.5% more than the exact great circle (lattice discretisation).

Notes and limitations:
* **Limits.** TWS < 20 m/s and Hs < 7 m, kept where possible. Two modes:
  * soft (default): a 5×10⁴ kW-equivalent penalty at each of the 3 weather samples of an edge. Short exceedances
    remain where they are unavoidable or fall between samples.
  * hard (`--hard`): limits are checked at the 3 samples and at the evaluator's 0.1 h sub-steps along each edge.
    If no route keeps them, the departure is re-solved with soft limits. That never happened
    in 2024. The check runs only for a candidate that would become the new best, which keeps it exact. Dilated
    exceedance masks skip it where no grid value nearby exceeds a limit; that is exact too, because the
    interpolated value cannot exceed the largest surrounding grid value.
  * The few remaining 0.1–0.2 h are knife-edge cases. The solver follows the index-linear path and the evaluator
    the geodesic, up to ~0.1 nm apart. On the Pacific example, Hs is 6.9996 m on one and 7.0003 m on the other.
* **Land.** ETOPO1 replaced the earlier mask from gaps in the 0.5° ERA5 wave field. That mask was too coarse near
  coasts: 303 of 366 atl_opt_sails and 111–125 Pacific optimised tracks of the earlier run touched land (for example, cutting
  the Asturian coast and Newfoundland). Correcting this costs ~4 MWh per Atlantic voyage (+2.2–3.1%) and
  ~0.5 MWh per Pacific voyage. With the new mask, no 2024 track touches land when checked every 0.25 nm.
  The benchmark has no traffic-separation or shallow-water rules.
* The performance model as published has no engine power cap; speed is bounded to 4–13 kn.
* The voyage must arrive exactly at the target time (354 h / 583 h), resolved to 15-minute slots.

### Is the lattice optimum a good route? (`tools/lattice_check.py`)

"Exact" holds on the lattice. Re-solving on finer lattices shows how much the discretisation costs. The
checks use the 15th of each month of 2024 (12 departures, 12:00 UTC), soft limits, and every route is scored by
`splatter/evaluate.py`.

Mean evaluated energy [MWh], Atlantic:

| route | with sails | no sails | GPU or wall time per solve |
|---|---|---|---|
| great circle, constant speed | 268.9 | 328.4 | |
| lattice, base (30 nm stages, 10 nm lanes, 15 min, ±600 nm) | 148.8 | 218.6 | 0.09 s |
| 7.5 min slots | 148.3 | 218.1 | 0.28 s |
| 5 nm lanes (D = 8) | 146.7 | 216.1 | 0.28 s |
| 15 nm stages, 5 nm lanes | 147.5 | 217.9 | 0.25 s |
| all halved | 146.6 | 217.3 | 0.62 s |
| ±900 nm corridor | 148.8 | 218.1 | 0.12 s |
| ±900 nm, all halved | 146.6 | 216.8 | 0.86 s |

Pacific (time slot only; finer lateral lattices do not fit the 12 GB card): base 61.1 / 199.4, 7.5 min slots
59.7 / 199.3 MWh.

* Refining the lattice changes the evaluated optimum by ≤ 1.5%: −2.2 MWh with sails and −1.3 to −1.8 MWh
  without, Atlantic, all spacings halved. Most of that comes from the 5 nm lanes. The base lattice is
  within 1.5% of its own refinement.

### Energy against arrival time (`tools/arrival_curves.py`, `out/arrival/`)

![arrival curves](docs/arrival_curves.png)

The forward DP already holds the optimum for every arrival slot at the target. Recording it per slab gives the
whole curve E*(T) for T in [T₀ − 48 h, T₀ + 48 h] (385 arrival slots) from one solve. The time windows are
widened to cover the range.

| case | E(T₀) mean [MWh] | +24 h | −24 h | slope at T₀, median (p10, p90) [MWh/h] | curve solve [s] | one fixed-T solve [s] |
|---|---|---|---|---|---|---|
| Atlantic, sails | 134.0 | −19.9 | +24.1 | −0.80 (−1.53, −0.46) | 0.136 | 0.088 |
| Atlantic, no sails | 203.9 | −19.5 | +23.7 | −0.79 (−1.37, −0.48) | 0.136 | 0.089 |
| Pacific, sails | 59.1 | −12.2 | +14.8 | −0.49 (−1.07, −0.13) | 0.447 | 0.338 |
| Pacific, no sails | 195.2 | −15.0 | +16.8 | −0.64 (−0.84, −0.50) | 0.457 | 0.345 |

* All 366 departures of 2024. Each curve costs 1.3–1.5× one fixed-arrival solve.
* On 20 (day, arrival) pairs per case, the curve value is bit-identical to a separate fixed-arrival solve with
  the same window, path included. The paths at −24/−12/0/+12/+24 h are re-evaluated: the +24 h change agrees
  with the solver's to 0.1 MWh.
* The curves are close to linear and nearly always decreasing over ±48 h. A later arrival somewhere in the
  window costs >0.5 MWh more than an earlier one on 4–5% of Atlantic and 0% of Pacific departures. The best
  arrival within ±24 h is not the latest on ≤ 2% of departures.
* Arriving a day later saves 10–15% of the voyage energy on the Atlantic and 8–21% on the Pacific. The
  value of an hour varies by a factor of 1.7 (Pacific, no sails) to 8 (Pacific, sails) between the 10th and
  90th percentile of departures. That spread is what an ETA negotiation would need per departure.

## Ensembles and limits

The weather may carry an ensemble axis (`splatter.weather.Ensemble`, e.g. the 51 ECMWF ENS members;
frames may be unevenly spaced: ENS is 3-hourly to 144 h and 6-hourly after). The edge cost is then the
member-weighted sum of each member's cost, so these objectives are solved exactly on the lattice:

* **expected energy** (uniform weights), the **control member's** energy (weight on member 0), or any mix;
* **soft limits**: a penalty per violated limit per member (TWS, Hs and a shaft-power ceiling
  `Config.p_max_kw`), so the objective carries the expected penalty;
* **hard limits as a pointwise chance constraint** (`Config.hard`, `Config.eps`): at every sample point at
  most a fraction `eps` of the members may exceed a limit. With one member this is the hard limit of
  `--hard` above.

* **limits with a fallback** (`Config.fallback`, with `hard`): the state cost is the pair (violation,
  energy), ordered lexicographically, so the solve returns the least-energy route among those of least
  time-integrated violation. Where a route keeps the limits, that is the hard-limit optimum, bit for bit;
  where none does, it is still a route. The violation (`GpuSolver.violation`) is member 0's largest relative
  excess over TWS, Hs and the power ceiling (`safety="control"`), or the share of members over TWS or Hs
  above `eps` plus member 0's excess over the ceiling (`safety="share"`), integrated over hours. The ceiling
  is the control member's in both, as a ship over it slows rather than breaches; `share_power=True` counts a
  member over it in the share instead. Mirrored in the CPU slab DP (`baseline dp`).
* **limits along the whole track** (`Config.voxel`, with `fallback`): the sample points check the power
  ceiling only, and TWS and Hs are checked along each edge's track as sailed at constant speed, a straight
  segment in grid index and time. The weather is trilinear inside a voxel (a grid cell, refined `voxel`
  times, over a time bin of `voxel_dt_h`), so Hs and, by the triangle inequality, the wind speed anywhere in
  it are at most its largest corner value. A bound grid of member 0's excess, or of the number of members
  exceeding, is built once per solve; each edge's footprint (the cells it crosses and the fraction of the
  edge in each) is static; per candidate, the time in each voxel times its value is the edge's violation.
  A route with zero violation then keeps the limits at every point of its track, where the sample points
  let peaks between them through. Members are folded into the bound grid, so the check costs the same for
  one member as for 51. Mirrored in the CPU slab DP.

A joint chance constraint over the whole voyage, or CVaR of the voyage energy, is not additive along the
route and is not solved exactly. With more than one member the sample table is kept as a ring over the time
span one slab reads and rebuilt slab by slab (`GpuSolver(ring=True)`, the default for ensembles), so 51
members fit on the 12 GB card.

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

`python3 -m pytest` (needs the GPU, `data/` and Rust; ~8 min). On a coarse Atlantic lattice it checks that
the GPU solver, the CPU slab DP and CPU Dijkstra return the same optimum to the bit and the same path, for
soft and hard limits, binding limits and a power ceiling, with and without sails, and for a 4-member
ensemble with uneven frame spacing (expected cost, control member, member weights, chance constraint). It
also checks that the full and ring sample tables agree, that repeated solves are identical, that the
chance constraint relaxes monotonically in `eps`, that hard-limit routes keep the limits in the independent
evaluator, that a route planned with the voxel bound keeps the limits along its whole track (0.01 h
sampling) where the sample-point check does not, that a re-plan from a node of an optimal route is that
route's tail and one from a point on an edge agrees with the CPU slab DP, and that on the production lattice the solver's cost is
within 1% of the evaluator's.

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
| `splatter/evaluate.py` | independent fine-step evaluation with the official model |
| `splatter/export.py` | writes an instance for the Rust baselines |
| `tests/` | exactness and determinism tests (pytest) |
| `tools/prep_weather.py` | crop ERA5 (monthly CDS files) 2024-01…2025-01 to the route regions, or any box and period: wind at 0.25°, waves at 0.5°, hourly |
| `tools/fit_wave_factor.py` | fits the polynomial for the wave directional factor (max error 6e-5) |
| `tools/run_benchmark.py` | all 8 benchmark cases × 366 departures → `out/benchmark/`; `--hard` → `out/benchmark_hard/` |
| `tools/bench.py` | GPU vs CPU benchmark + bit-exactness checks, soft and hard limits → `out/bench.json` |
| `tools/fetch_etopo.py` | downloads ETOPO1 for both route regions from NOAA ERDDAP → `data/etopo/` |
| `tools/scaling.py` | solve time against lattice size, all three solvers → `out/scaling.json` |
| `tools/lattice_check.py` | lattice optimum on finer lattices, on one evaluator → `out/lattice_check.json` |
| `tools/arrival_curves.py`, `tools/arrival_stats.py` | energy against arrival time, one solve per departure → `out/arrival/` |
| `tools/plot_results.py` | `docs/arrival_curves.png`, `docs/scaling.png` |
| `tools/plots.py` | `docs/energy_2024.png`, `docs/timing.png` |
| `tools/refine/` | experimental: continuous refinement of a lattice route (banded Newton with a barrier, JAX); not part of the package, see its README |
| `tools/` (other) | resolution sweep and table-build timing scripts |
| `baseline/` | Rust: Dijkstra and CPU slab-DP on exported instances (ensembles included); cost function mirror + test vs the official crate |
| `third_party/swopp3-performance-model` | vendored RISE model (Apache-2.0) |

## Reproduce

```bash
pip install --user numpy scipy netCDF4 pyproj "cupy-cuda12x[ctk]" pytest
pip install --user -e .                        # the splatter package
python3 tools/prep_weather.py --cds DIR        # ~15 min, writes data/*.npy (~16 GB); --out DIR, or set SPLATTER_DATA
python3 tools/fetch_etopo.py                   # ETOPO1 land mask, data/etopo/ ($SPLATTER_DATA/etopo)
(cd baseline && cargo build --release && cargo test --release)
python3 -m pytest                              # exactness tests (~8 min)
python3 tools/run_benchmark.py                 # all cases, all 2024 departures, soft limits (~13 min)
python3 tools/run_benchmark.py --hard          # hard limits with a soft fallback (~17 min)
python3 tools/bench.py                         # benchmark + exactness checks (~25 min)
python3 tools/scaling.py                       # ~10 min
python3 tools/lattice_check.py                 # ~5 min
python3 tools/arrival_curves.py                # ~30 min
python3 tools/arrival_stats.py && python3 tools/plot_results.py && python3 tools/plots.py timing
```
