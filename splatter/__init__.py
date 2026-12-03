"""SPLATTER: Slab-ParalleL Arrival-Time Trellis Exact Routing.

Deterministic, exact minimum-energy weather routing for a fixed passage time on a time-expanded
lattice (a trellis of route-aligned nodes and time slots), relaxed one time slab per GPU launch.
"""
from .gpu_solver import DeviceWeather, GpuSolver, release_workspace
from .land import GridMask, etopo
from .lattice import ROUTES, Config, Graph, build_graph, prepare, resume, route_config
from .weather import Ensemble, Era5Region, Weather

__version__ = "0.1.2"
__all__ = ["DeviceWeather", "GpuSolver", "release_workspace", "GridMask", "etopo", "ROUTES", "Config", "Graph",
           "build_graph", "prepare", "resume", "route_config", "Ensemble", "Era5Region", "Weather"]
