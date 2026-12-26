#!/bin/bash
# All runs of the preprint, in sequence (about 12 h on an RTX A2000), then its tables and figures.
# Needs: the package with the gpu and refine extras, shapely and matplotlib; the prepared ERA5 data and ETOPO1
# (tools/prep_weather.py, tools/fetch_etopo.py); the Natural Earth files (paper/fetch_natural_earth.sh); the Rust
# baseline (cd baseline && cargo build --release). Outputs in $SPLATTER_PAPER_OUT (default out/paper_runs).
set -e
cd "$(dirname "$0")"
O=${SPLATTER_PAPER_OUT:-../out/paper_runs}
mkdir -p "$O"
run() { name=$1; shift; echo "$(date -Is) start $name" >> "$O/queue.log"; "$@" > "$O/$name.log" 2>&1; echo "$(date -Is) done $name" >> "$O/queue.log"; }
run ne_mask python ne_mask.py
run year_soft python year.py soft
run year_voxel python year.py voxel
run year_voxel_lanes python year.py voxel --lattice lanes
run bench_soft python bench.py soft
run bench_voxel_atl python bench.py voxel atl
run bench_voxel_pac python bench.py voxel pac --defer-dp1
run bench_voxel_pac_dp1 bash -c "../baseline/target/release/baseline $O/instances/pac_2024-01-15_wps1_voxel dp 1 > $O/bench_voxel_pac_dp1.json"
rm -rf "$O/instances"
run scaling_soft python tool.py soft scaling
run lattice_check_soft python tool.py soft lattice_check
run arrival_curves_soft python tool.py soft arrival_curves
run sizes python sizes.py
run slab_width python slab_width.py
run fine_steps python fine_steps.py
run verify_samples python verify_samples.py
run land_audit python land_audit.py
run refine_year env XLA_PYTHON_CLIENT_PREALLOCATE=false python refine.py year
run refine_mid_it640 env XLA_PYTHON_CLIENT_PREALLOCATE=false REFINE_ITERS=640 python refine.py mid pac sails
run refine_mid_it160 env XLA_PYTHON_CLIENT_PREALLOCATE=false REFINE_ITERS=160 python refine.py mid
run refine_mid env XLA_PYTHON_CLIENT_PREALLOCATE=false python refine.py mid
python dp1_route.py
python tables.py
python figures.py
python stats.py > "$O/stats.txt"
echo "$(date -Is) all done" >> "$O/queue.log"
