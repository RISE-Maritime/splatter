import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cupy as cp, statistics
from splatter import gpu_solver
from splatter.gpu_solver import DeviceWeather, GpuSolver
from splatter.weather import Era5Region
from splatter.lattice import prepare, route_config
for route in ("atl", "pac"):
    grid = Era5Region(route); h0 = grid.hour_index("2024-01-15T12:00")
    g, _ = prepare(route, route_config(route), grid, h0); dw = DeviceWeather(grid, nframes=700)
    s = GpuSolver(g, dw, h0, 1); s.solve()
    orig = s._relax; s._relax = lambda *a, **k: None   # build table only
    tb = statistics.median(s.timed_solve()[1] for _ in range(5))
    s._relax = orig; tt = statistics.median(s.timed_solve()[1] for _ in range(5))
    print(route, f"points={g.nsamples/1e6:.1f}M samples total={tt*1000:.0f}ms table+overhead={tb*1000:.0f}ms", flush=True)
    del s, dw; cp.get_default_memory_pool().free_all_blocks()
