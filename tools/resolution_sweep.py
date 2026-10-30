import os, sys, statistics, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cupy as cp
from splatter.gpu_solver import DeviceWeather, GpuSolver
from splatter.weather import Era5Region
from splatter.lattice import prepare, route_config
route = sys.argv[1]; date = "2024-01-15"
grid = Era5Region(route); h0 = grid.hour_index(date + "T12:00")
dw = DeviceWeather(grid, nframes=900)
V0 = [("base 30nm/10nm/15min", {}),
     ("dt 7.5min", dict(dt_h=0.125)),
     ("lateral 5nm (D=8)", dict(dy_nm=5.0, D=8)),
     ("stage 15nm+lateral 5nm", dict(ds_nm=15.0, dy_nm=5.0)),
     ("all halved", dict(ds_nm=15.0, dy_nm=5.0, dt_h=0.125))]
V = [v for v in V0 if v[0].split()[0] in sys.argv[2].split(",")]
for name, kw in V:
    cfg = route_config(route, **kw)
    t = time.time(); g, _ = prepare(route, cfg, grid, h0); tp = time.time() - t
    win = np.clip(g.whi - g.wlo + 1, 0, None); live = g.src >= 0
    ne = int((((g.kmax.astype(np.int64) - g.kmin + 1) * live).sum(1) * win).sum())
    for wps in (1,):
        s = GpuSolver(g, dw, h0, wps); s.solve()
        rs = [s.timed_solve() for _ in range(3)]
        c = rs[0][0][0]; ts = statistics.median(r[1] for r in rs)
        print(f"{name:26s} V={g.V:6d} DEG={g.DEG:2d} T={g.T:5d} states={win.sum()/1e6:6.1f}M edges={ne/1e9:6.2f}G "
              f"gpu={ts:.3f}s prep={tp:.1f}s cost={c/1000:.2f}MWh mem={cp.get_default_memory_pool().total_bytes()/1e9:.2f}GB", flush=True)
        del s
    del g; cp.get_default_memory_pool().free_all_blocks()
