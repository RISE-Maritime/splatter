# Reproducing the SPLATTER paper

*SPLATTER: A fast, deterministic and exact algorithm for ship weather routing* by Fredrik Olsson.

## Reproduce the reported measurements on a CPU

From the repository root, use Python 3.10 or later in a virtual environment.

```bash
python -m pip install numpy "matplotlib>=3.6"
bash paper/reproduce.sh
```

This command uses the [archived measurements](results/README.md) and writes to
`out/reproduced/`. It requires no solver installation, GPU, Rust compiler or ERA5 files.
The first run uses curl to fetch the 9.4 MB Natural Earth 4.1.0 land layer for Figures 1 and 4.
It checks the file and caches it in `out/reproduced/cache/`. To use an existing copy, set
`NATURAL_EARTH` to the directory containing the [original GeoJSON](https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v4.1.0/geojson/ne_10m_land.geojson)
under its original name, `ne_10m_land.geojson`.

For an offline check with NumPy alone, run `bash paper/reproduce.sh --numbers-only`.
This skips all plots and leaves any existing plots untouched.

| File under `out/reproduced/` | Contents |
|---|---|
| `checks.txt` | Tests of the saved solver comparisons, weather and land checks, timing ratios and energy savings |
| `tables/*.tex` | Tables 1, 3, 4, 5 and 6. Table 2 describes the experiment schedule in the manuscript. |
| `tables.txt` | Table contents and supporting statistics |
| `stats.txt` | Benchmark, annual, scaling, arrival and refinement analyses |
| `figures/*.pdf` | Figures 1–5, named lattice, slab, speed, refine and arrival |

The command verifies the ZIP and its members, then compares each generated table with
the manuscript checksum after skipping the generator comment. It stops on a failed check.
For example, the Pacific savings in `checks.txt` are the difference between annual means
without and with wingsails. They round to 136.3 MWh per voyage on the base lattice and
136.0 MWh on the fine lattice.

Figure layout can vary with fonts and Matplotlib. The reference render used TeX Gyre Pagella,
Python 3.13, NumPy 2.5.5 and Matplotlib 3.11.2. The compact archive retains four tracks and
paired route distances. Repeat the experiments below to recompute the distances from coordinates
or to repeat solver and weather checks from the underlying inputs.

The [results licence](results/LICENSE) is CC BY 4.0. The code is Apache-2.0.
Use the archive and scripts from the same release.

## Repeat the experiments from scratch

The original runs used SPLATTER v0.1.0 and the appendix used the refinement tool from
v0.1.1. The solver is unchanged. For the experiment settings see `common.py`.

- speeds of 2 to 16 kn;
- sampled limits with a penalty (`soft`) or voxel limits with the least-violation fallback (`voxel`);
- the land mask from the Natural Earth 1:10m land and minor-island polygons (release 4.1.0), rasterised at one
  arc-minute by `ne_mask.py`, in place of the package's ETOPO1 mask.

### Setup

```bash
pip install -e ".[gpu,refine,test]" shapely "matplotlib>=3.6" netCDF4
python tools/prep_weather.py --cds DIR         # ERA5 for both routes, data/ or $SPLATTER_DATA
python tools/fetch_etopo.py                    # ETOPO1, which fixes the raster grid of the land mask
paper/fetch_natural_earth.sh                   # Natural Earth 4.1.0 GeoJSON
(cd baseline && cargo build --release)
```

### Running

`paper/run_all.sh` runs everything in sequence (about 12 h on an RTX A2000 with 12 GB, excluding data preparation) and then writes the tables,
figures and quoted numbers. Each step can also be run on its own:

| script | produces |
|---|---|
| `ne_mask.py` | the Natural Earth land rasters |
| `year.py soft\|voxel [--lattice lanes]` | all 366 departures of 2024 for the four cases, base or fine lattice |
| `bench.py soft\|voxel` | GPU and CPU solve times and the bit-identity checks on the 12 benchmark instances |
| `tool.py soft <tool>` | the package's `scaling`, `lattice_check` and `arrival_curves` with the preprint's settings |
| `sizes.py` | lattice sizes and the block-size check |
| `slab_width.py` | solve time against the slab width |
| `verify_samples.py` | wind and wave exceedances at the original planning samples from the full annual tracks and ERA5 |
| `fine_steps.py` | the voxel-limit routes re-evaluated at 0.01 h steps |
| `land_audit.py` | every route tested against the Natural Earth polygons |
| `refine.py year\|mid` | the continuous refinement of the appendix (`REFINE_ITERS` sets the steps per level) |
| `dp1_route.py` | the one-thread CPU route against the GPU route of the year run |
| `tables.py`, `figures.py`, `stats.py` | the tables, the data figures and the numbers quoted in the text |

Use a fresh output directory for each campaign. Set `SPLATTER_PAPER_OUT` to an absolute path
or use the default `out/paper_runs/`. The quick reproduction command writes elsewhere.
See `paths.py` for input locations. Timings depend on hardware and system load. The reported
bit agreement applies to identical prepared instances under the arithmetic described in the paper.
