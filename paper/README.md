# Runs of the preprint

These scripts produce every number, table and figure of the preprint *Exact fixed-arrival weather routing need not
be slow: SPLATTER, a bit-reproducible time-slab solver for GPUs*. The solver results were produced with version
0.1.0 of this repository and the continuous refinement with the tool of version 0.1.1. The solver itself is unchanged
since 0.1.0. The scripts run the package's tools unmodified and apply the preprint's settings in `common.py`:

- speeds of 2 to 16 kn;
- sampled limits with a penalty (`soft`) or voxel limits with the least-violation fallback (`voxel`);
- the land mask from the Natural Earth 1:10m land and minor-island polygons (release 4.1.0), rasterised at one
  arc-minute by `ne_mask.py`, in place of the package's ETOPO1 mask.

## Setup

```bash
pip install -e ".[gpu,refine,test]" shapely matplotlib
python tools/prep_weather.py --cds DIR         # ERA5 for both routes, data/ or $SPLATTER_DATA
python tools/fetch_etopo.py                    # ETOPO1, which fixes the raster grid of the land mask
paper/fetch_natural_earth.sh                   # Natural Earth 4.1.0 GeoJSON
(cd baseline && cargo build --release)
```

## Running

`paper/run_all.sh` runs everything in sequence (about 12 h on an RTX A2000 with 12 GB) and then writes the tables,
figures and quoted numbers. Each step can also be run on its own:

| script | produces |
|---|---|
| `ne_mask.py` | the Natural Earth land rasters |
| `year.py soft\|voxel [--lattice lanes]` | all 366 departures of 2024 for the four cases, base or fine lattice |
| `bench.py soft\|voxel` | GPU and CPU solve times and the bit-identity checks on the 12 benchmark instances |
| `tool.py soft <tool>` | the package's `scaling`, `lattice_check` and `arrival_curves` with the preprint's settings |
| `sizes.py` | lattice sizes and the block-size check |
| `slab_width.py` | solve time against the slab width |
| `fine_steps.py` | the voxel-limit routes re-evaluated at 0.01 h steps |
| `land_audit.py` | every route tested against the Natural Earth polygons |
| `refine.py year\|mid` | the continuous refinement of the appendix (`REFINE_ITERS` sets the steps per level) |
| `dp1_route.py` | the one-thread CPU route against the GPU route of the year run |
| `tables.py`, `figures.py`, `stats.py` | the tables, the data figures and the numbers quoted in the text |

Outputs go to `$SPLATTER_PAPER_OUT` (default `out/paper_runs/`); `paths.py` lists the environment variables. Solve
times depend on the hardware. Costs, routes and the bit-identity checks do not.
