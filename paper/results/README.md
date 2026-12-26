# SPLATTER experimental results

These measurements accompany *SPLATTER: A fast, deterministic and exact algorithm for ship weather routing* by Fredrik Olsson (2026). The [CC BY 4.0 licence](LICENSE) applies to the experimental results. See the [reproduction instructions](https://github.com/RISE-Maritime/splatter/tree/main/paper) for the analysis scripts. Use the scripts from the same release as the archive.

## Reading the files

- CSV is comma separated with headers. Read JSON as UTF-8. Load numeric NPY arrays with NumPy and pickle disabled. SHA256SUMS covers the uncompressed files except itself.
- atl and pac identify the Atlantic and Pacific passages. sails or wps1 denotes four wingsails. nosails or wps0 denotes the same hull without them. opt is the optimised track and gc the great-circle reference. Day zero is 1 January 2024, departing at noon UTC. Each case has 366 departures. Within a case the annual CSV and violation arrays are in departure order.
- year_soft uses sampled limits, year_voxel uses voxel limits and year_voxel_lanes refines the latter to 5 nm lanes with D = 8. The base has 10 nm lanes and D = 4. Both have 30 nm stages and 15-minute slots.
- In the annual timing JSON, solver_mwh is planned cost including any penalty. GPU and preparation times are seconds. Preparation is shared by the two sail cases for each passage and day. The annual CSV gives evaluated energy in MWh, wind in m/s, wave height in metres and distance in nautical miles. Count exposure using violations_*.json in hours because CSV maxima are rounded. solver_violation_* holds the primary voxel objective in solver order.
- Benchmark gpu_cost and individual arrival checks use kWh. Curve arrays use MWh with axes day and quarter-hour offset from −48 to +48 hours. summary.json contains offsets, times, evaluator scores and independent checks. Benchmark gpu_s_all contains the five timed repetitions and gpu_s their median. Other series retain repetitions only where saved.
- The annual refinement JSON stores the initial energy, the selected candidate before the finer weather check, elapsed seconds and feasibility. Revert to lattice energy when best.over_h_fine is positive. For paired comparisons require an accepted refinement from both starts. Retain the five stage diagnostics where no candidate passed initial acceptance. The mid-month files preserve date and refined MWh under the original 0.1 h check.
- separation.csv contains the maximum waypoint-to-opposite-polyline distance in nautical miles across both directions, before and after refinement, for 1,412 paired departures. samples_*.csv contains reconstructed sample counts per voyage, exceedance counts, maximum squared wind speed in (m/s)² and maximum significant wave height in metres. Latitude and longitude are in degrees. atl_grid_ok is the mask of reachable non-land nodes for the diagram.

## Evidence map

| Manuscript item | Files and operation |
|---|---|
| Table 1, §5.2 | lattice_sizes.json with geometry, state and arc counts and block-size check. |
| Table 2, §5 | The schedule is typeset in experiments.tex. Cross-check dates, propulsion, limits and settings in bench_*, scaling_soft, lattice_check_soft, year_*, arrival_curves_soft, slab_width.json and lattice_sizes.json. |
| Table 3, §6.1 and §6.3 | bench_*.json with CPU times, counters, GPU repetitions and agreement flags. Pair standalone Pacific CPU path_v with dp1_nodes.csv and path_t with the 15 January annual Pacific voxel track. One slot is 900 s. Match benchmarks to annual planned costs by day, passage and propulsion at single precision. |
| Table 4, §7.2 | lattice_check_soft/lattice_check.json for the single refinements, annual voxel CSV pairs for relative changes against base. |
| Table 5, §§7.1 and 7.3 | Annual timing, energy and exposure files. lattice_fine_steps.json covers the finer check. land_audit.json reports polygon tests. samples_*.csv covers the sampled planning tests. Restrict base planned cost comparisons to zero sampled-route evaluator exposure. |
| Table 6, Appendix A | refine_year plus both annual voxel CSV sets for the 90% filter. separation.csv for the track comparison. refine_mid, refine_mid_it160 and refine_mid_it640 for the convergence check. |
| Figure 1 | atl_grid_*.npy and Atlantic voxel track for 15 January with sails. The other panels are schematic. |
| Figure 2 | Slab schematic drawn entirely in figures.py. |
| Figure 3, §§6.1–6.2 | slab_width.json and scaling_soft/scaling.json. For the fit count each graph size once. The repeated base settings give 15 plotted records for 12 distinct sizes. |
| Figure 4 | Atlantic 10 November voxel tracks with sails and the corresponding annual energy rows. |
| Figure 5, §7.4 | Atlantic wps1 curves and summary.json. All four curve arrays retained for the 80 checks and full annual series. |
| Abstract, discussion and conclusion | Reuse the timing and energy series above. Subtract mean evaluated energy with sails from the corresponding mean without sails on each lattice. |

## Limits of this extraction

The runs used solver v0.1.0 and refinement tool v0.1.1. The extraction used the same grid and reconstructed plotting nodes and planning samples with the unchanged solver in v0.1.2. Measurements of land intersection, route separation, threshold crossings and solver agreement can be aggregated here. Recomputing them from first principles requires the original runs or a rerun. Four tracks are included for the figures and the standalone CPU comparison. The map background requires Natural Earth 1:10m land as GeoJSON. Raw weather and third-party maps are excluded.

The following supplementary observations are transcribed from the earlier technical checks. These observations have no separate raw traces in the ZIP.

- §5, one Atlantic voxel timing on 15 January. The GPU bound grid took about 0.04 s and CPU footprints about 0.06 s. These are outside the GPU timer. The session comparison uses the base benchmark, scaling and lattice-check records.
- §4.5, the geometric comparison had median displacement 0.05 nm and maxima of 0.15–0.18 nm. §4.6 can be tested independently with tools/fit_wave_factor.py.
- §8.1, the 19 GB Pacific estimate is from the lattice-check tool, without a completed run at that size.
- Appendix A, the 0.2% tolerance belongs to test_leg_model_agrees_with_evaluator on two subdivided Pacific starts. The seven cases with no feasible start were diagnosed separately. Lower speed bound failures occurred on Atlantic no sails fine 20241120 and Pacific sails base 20240308 and fine 20240323. Upper speed bound failures occurred on Atlantic sails 20240403 from both starts. Wave margin failures occurred on Pacific no sails base 20241217 and fine 20240225.
