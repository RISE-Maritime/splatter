"""Route-aligned lattice graph + time-window bounds for the time-expanded routing problem.

Nodes (s, j): stage s = 0..Ns along the great circle A->B, lateral offset j = -J..J along the
great circle perpendicular to the route. Edges (s-1, j-d) -> (s, j), |d| <= D, stored as fixed-degree
in-edge lists (DEG = 2D+1, -1 = absent), which is the generic graph format consumed by the solvers.

Edge costs integrate power with the composite trapezoid rule over three weather sample points: the start node,
the edge midpoint and the end node. Sample points are shared: points 0..V-1 are the nodes, and
the midpoints of all edges lie on a half-stage lattice (s - 1/2, m/2), m = -2J..2J (points V..).
Each point gets a time window, and the solvers precompute one weather sample per (point, time):
nodes at slot times t, midpoints at half-slot times (ts + t) / 2.
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np
from pyproj import Geod

from .land import etopo
from .weather import DATA

NM = 1852.0
R_EARTH_NM = 180 * 60 / math.pi  # nm per radian (1 arc-minute = 1 nm); lattice layout only
# Leg lengths and headings: WGS84 geodesic (Karney), or great circles on a sphere of 6371 km, for scorers that
# measure distance that way.
WGS84 = Geod(ellps="WGS84")
SPHERE = Geod(a=6371000.0, b=6371000.0)
EARTH = {"wgs84": WGS84, "sphere": SPHERE}

ROUTES = {
    # name: (A, B, passage time [h], region of the bundled ERA5 / ETOPO1 data)
    "atl": ((43.6, -4.0), (40.6, -69.0), 354.0, "atl"),
    "atl_eb": ((40.6, -69.0), (43.6, -4.0), 354.0, "atl"),   # eastbound
    "pac": ((34.8, 140.0), (34.4, -121.0), 583.0, "pac"),
}


def route_config(route, **kw):
    """Default lattice settings per route (the Pacific gets a wider corridor)."""
    base = {"atl": dict(width_nm=600.0), "atl_eb": dict(width_nm=600.0), "pac": dict(width_nm=900.0)}[route]
    base.update(kw)
    return Config(**base)


@dataclass
class Config:
    ds_nm: float = 30.0       # target stage spacing along the route
    dy_nm: float = 10.0       # lateral spacing
    width_nm: float = 600.0   # max lateral offset
    D: int = 4                # max lateral index change per stage
    dt_h: float = 0.25        # time slot
    vmin_kn: float = 4.0
    vmax_kn: float = 13.0
    port_radius_nm: float = 0.0   # land checks are skipped this close to the ports (all four are >= 8 nm offshore)
    min_depth_m: float = 0.0      # no shallow-water constraint by default: only land (ETOPO1 altitude >= 0) blocks
    mask_step_nm: float = 0.5     # spacing of the land checks along each edge (ETOPO1 cells are 1 arc-minute)
    tws_max: float = 20.0
    hs_max: float = 7.0
    p_max_kw: float = math.inf    # shaft-power ceiling; a sample above it counts as a violated limit
    pen_kw: float = 5.0e4         # soft limits: penalty [kW] per violated limit per sample point (member-weighted)
    hard: bool = False            # True: limits are hard (an edge with any sample over a limit is infeasible)
    eps: float = 0.0              # hard limits with an ensemble: at every sample point, at most a fraction eps of
                                  # the members may violate a limit (0 = none; with one member, eps < 1 means none)
    fine_h: float = 0.1           # hard limits are also checked at the evaluator's sub-steps (evaluate.py step_h);
                                  # single-member weather only
    fallback: bool = False        # hard limits with a fallback: minimise the time-integrated violation first, then
                                  # energy, so a departure with no route that keeps the limits still gets a route
    earth: str = "wgs84"          # leg lengths and headings: "wgs84" geodesic, or "sphere" (R 6371 km)
    safety: str = "share"         # fallback only: "share", the share of members violating a limit above eps;
                                  # "control", member 0's relative excess over its limits (TWS, Hs, p_max)
    voxel: int = 0                # > 0 (fallback only): TWS and Hs are checked along each edge's whole track, through
                                  # a bound over the voxels it crosses (splatter/voxel.py), on the wind grid refined
                                  # `voxel` times and time bins of voxel_dt_h; the sample points check power only
    voxel_dt_h: float = 0.5       # must divide an hour (frames lie at whole hours)
    share_power: bool = False     # safety="share": False, the share counts members over TWS or Hs and the power
                                  # ceiling is member 0's relative excess (as with "control"); True, a member over
                                  # the ceiling counts in the share too

    def __post_init__(self):
        assert self.safety in ("share", "control"), self.safety
        assert self.earth in EARTH, self.earth
        assert not self.fallback or self.hard, "fallback needs hard=True"
        assert self.safety == "share" or self.fallback, "safety='control' needs fallback=True"
        assert not self.voxel or self.fallback, "voxel needs fallback=True"
        assert not self.voxel or abs(1.0 / self.voxel_dt_h - round(1.0 / self.voxel_dt_h)) < 1e-9
        assert not self.share_power or self.lex_mode == 2, "share_power needs fallback=True, safety='share'"

    @property
    def lex_mode(self):
        """Kernel mode of the fallback (kernels.cu Params.lex): 0 off, 1 member 0's excess, 2 member share."""
        return 0 if not self.fallback else (1 if self.safety == "control" else 2)

    @property
    def pen(self):
        """Penalty [kW] per violated limit at a sample point, as used by the solvers."""
        return math.inf if self.hard else self.pen_kw


def to_vec(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def from_vec(p):
    p = p / np.linalg.norm(p, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0]))


def arc(p, q):
    return np.arctan2(np.linalg.norm(np.cross(p, q), axis=-1), np.sum(p * q, axis=-1))


def heading_unit(p, q):
    """Heading (east, north) unit vector at the midpoint of great-circle segment p->q."""
    m = p + q
    m = m / np.linalg.norm(m, axis=-1, keepdims=True)
    d = q - p
    d = d - np.sum(d * m, axis=-1, keepdims=True) * m
    lat, lon = from_vec(m)
    la, lo = np.radians(lat), np.radians(lon)
    east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
    north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    hx, hy = np.sum(d * east, -1), np.sum(d * north, -1)
    n = np.hypot(hx, hy)
    return hx / n, hy / n, m


def geodesic(p, q, geod=WGS84):
    """Geodesic p->q (n-vectors [..., 3]) on `geod` (WGS84 by default): length [nm] and heading (east, north
    unit vector) at the geodesic's midpoint."""
    shape = p.shape[:-1]
    la1, lo1 = from_vec(p.reshape(-1, 3))
    la2, lo2 = from_vec(q.reshape(-1, 3))
    az, _, s = geod.inv(lo1, la1, lo2, la2)
    _, _, baz = geod.fwd(lo1, la1, az, s / 2)
    hdg = np.radians(np.where(s > 0, baz + 180.0, az))
    return (s / NM).reshape(shape), np.sin(hdg).reshape(shape), np.cos(hdg).reshape(shape)


@dataclass
class Graph:
    route: str
    cfg: Config
    Ns: int
    J: int
    lat: np.ndarray        # [V]
    lon: np.ndarray        # [V]
    src: np.ndarray        # [V, DEG] int32
    elen: np.ndarray       # [V, DEG] float32 meters
    emid: np.ndarray       # [V, DEG] int32 sample point of the edge midpoint
    pfi: np.ndarray        # [P] float32 fractional wave-grid lat index of sample points (nodes, then midpoints)
    pfj: np.ndarray        # [P] float32 fractional wave-grid lon index
    ptsc: np.ndarray       # [P] float32 hours per time index: dt (nodes) or dt/2 (midpoints)
    ehx: np.ndarray
    ehy: np.ndarray
    kmin: np.ndarray       # int16
    kmax: np.ndarray
    start: int
    target: int
    T: int                 # passage time in slots (nominal arrival)
    T1: int = None         # arrival window [T1, T2] in slots (default [T, T]); one solve gives the optimum
    T2: int = None         # for every arrival slot in it (energy against arrival time)
    wlo: np.ndarray = field(default=None)
    whi: np.ndarray = field(default=None)
    plo: np.ndarray = field(default=None)   # [P] int32 sample time-index window per point
    phi: np.ndarray = field(default=None)
    poff: np.ndarray = field(default=None)  # [P] int64 offset of (p, plo[p]) in the sample table

    @property
    def V(self):
        return len(self.lat)

    @property
    def DEG(self):
        return self.src.shape[1]

    def node(self, s, j):
        return s * (2 * self.J + 1) + (j + self.J)


def _route(route):
    """(A, B, passage time [h], region or None) from a ROUTES name or such a tuple."""
    if isinstance(route, str):
        return ROUTES[route]
    A, B, T_h, *region = route
    return A, B, T_h, (region[0] if region else None)


def build_graph(route, cfg: Config, grid, land=None):
    """Static geometry for a route (ROUTES name or (A, B, hours[, region])) on weather `grid`
    (splatter.weather). land: exclusion mask callable(lat, lon) -> bool (splatter.land); default the
    ETOPO1 mask of the route's region when its data exist, False for none."""
    A, B, T_h, region = _route(route)
    if land is None:
        land = (etopo(region, cfg.min_depth_m)
                if region and os.path.exists(f"{DATA}/etopo/{region}_alt.npy") else False)
    a, b = to_vec(*A), to_vec(*B)
    omega = arc(a, b)
    Ns = int(round(omega * R_EARTH_NM / cfg.ds_nm))
    J = int(round(cfg.width_nm / cfg.dy_nm))
    n = np.cross(a, b); n /= np.linalg.norm(n)
    t_dir = np.cross(n, a)
    f = np.arange(Ns + 1) / Ns
    P = np.cos(f * omega)[:, None] * a + np.sin(f * omega)[:, None] * t_dir         # [Ns+1, 3]
    y = np.arange(-J, J + 1) * cfg.dy_nm / R_EARTH_NM
    Q = np.cos(y)[None, :, None] * P[:, None, :] + np.sin(y)[None, :, None] * n      # [Ns+1, 2J+1, 3]
    W = 2 * J + 1
    V = (Ns + 1) * W
    pos = Q.reshape(V, 3)
    lat, lon = from_vec(pos)

    D = cfg.D
    DEG = 2 * D + 1
    src = -np.ones((V, DEG), np.int32)
    s_idx = np.repeat(np.arange(Ns + 1), W)
    j_idx = np.tile(np.arange(-J, J + 1), Ns + 1)
    for q, d in enumerate(range(-D, D + 1)):
        js = j_idx - d
        ok = (s_idx > 0) & (np.abs(js) <= J)
        src[ok, q] = (s_idx[ok] - 1) * W + (js[ok] + J)

    # hop reachability (|j| <= D*s from A and <= D*(Ns-s) to B) + start/target only at center
    reach = (np.abs(j_idx) <= D * s_idx) & (np.abs(j_idx) <= D * (Ns - s_idx))
    srcv = np.where(src >= 0, src, 0)
    src[(src >= 0) & ~reach[srcv]] = -1
    src[~reach] = -1

    live = src >= 0
    p2 = np.broadcast_to(pos[:, None, :], (V, DEG, 3))
    # absent edges get a dummy geometry (never read by the solvers)
    p1 = np.where(live[..., None], pos[np.where(live, src, 0)], np.roll(p2, 1, axis=0))
    elen_nm, hx, hy = geodesic(p1, p2, EARTH[cfg.earth])
    # midpoint lattice (s - 1/2, m/2), s = 1..Ns, m = -2J..2J; edge (s-1, j-d) -> (s, j) has m = 2j - d
    M = 4 * J + 1
    fm = (np.arange(1, Ns + 1) - 0.5) / Ns
    Pm = np.cos(fm * omega)[:, None] * a + np.sin(fm * omega)[:, None] * t_dir
    ym = np.arange(-2 * J, 2 * J + 1) * 0.5 * cfg.dy_nm / R_EARTH_NM
    Qm = (np.cos(ym)[None, :, None] * Pm[:, None, :] + np.sin(ym)[None, :, None] * n).reshape(Ns * M, 3)
    emid = np.full((V, DEG), -1, np.int32)
    for q, d in enumerate(range(-D, D + 1)):
        ok = live[:, q]
        emid[ok, q] = V + (s_idx[ok] - 1) * M + (2 * j_idx[ok] - d + 2 * J)
    plat, plon = from_vec(np.concatenate([pos, Qm]))
    pfi, pfj = grid.frac_index(plat, plon)
    ptsc = np.concatenate([np.full(V, cfg.dt_h), np.full(Ns * M, cfg.dt_h / 2)])

    kmin = np.ceil(elen_nm / (cfg.vmax_kn * cfg.dt_h) - 1e-9).astype(np.int64)
    kmax = np.floor(elen_nm / (cfg.vmin_kn * cfg.dt_h) + 1e-9).astype(np.int64)
    kmin[~live], kmax[~live] = 1, 0
    assert kmax.max() < 256 and kmin[live].min() >= 1

    g = Graph(route, cfg, Ns, J, lat, lon, src,
              (elen_nm * NM).astype(np.float32), emid, pfi.astype(np.float32), pfj.astype(np.float32),
              ptsc.astype(np.float32), hx.astype(np.float32), hy.astype(np.float32), kmin.astype(np.int16), kmax.astype(np.int16),
              start=0 * W + J, target=Ns * W + J, T=int(round(T_h / cfg.dt_h)))
    g._pos = pos
    g._ports = pos[[g.start, g.target]]
    g._plat, g._plon = plat, plon
    g._reach = reach
    g._land_node, g._land_edge = land_mask(g, land)
    return g


def resume(g: Graph, cfg: Config, grid, hours, v, u=None, pos=None):
    """The static graph g (build_graph) for the rest of a voyage on the same lattice, arriving `hours` from now:
    from node v, or, with u and pos = (lat, lon) on the edge u -> v, from pos. Then the ship sails on to v (its
    path fixed, its speed free) and on along the lattice: node u moves to pos and keeps only that edge. Limits,
    weights and so on come from `cfg` (its lattice settings must be g's); pass the result to prepare."""
    out = Graph(**{k: getattr(g, k) for k in g.__dataclass_fields__})
    out.cfg, out.T, out.T1, out.T2 = cfg, int(round(hours / cfg.dt_h)), None, None
    assert abs(out.T * cfg.dt_h - hours) < 1e-6, f"{hours} h is not a whole number of {cfg.dt_h} h slots"
    for k in ("_ports", "_reach", "_land_node", "_land_edge"):
        setattr(out, k, getattr(g, k))
    plat, plon, pos_ = g._plat, g._plon, g._pos
    out.start = v
    if u is not None:
        q = int(np.flatnonzero(g.src[v] == u)[0])
        out.start = u
        p = to_vec(*pos)
        pos_ = pos_.copy(); pos_[u] = p
        out.lat, out.lon = g.lat.copy(), g.lon.copy()
        out.lat[u], out.lon[u] = from_vec(p)
        # u's other edges go, edge u -> v gets the remaining length and a midpoint sample of its own
        out.src = np.where(g.src == u, -1, g.src)
        out.src[v, q] = u
        ln, hx, hy = geodesic(p, pos_[v], EARTH[cfg.earth])
        out.elen, out.ehx, out.ehy = g.elen.copy(), g.ehx.copy(), g.ehy.copy()
        out.elen[v, q], out.ehx[v, q], out.ehy[v, q] = ln * NM, hx, hy
        out.emid = g.emid.copy()
        out.emid[v, q] = len(plat)
        mlat, mlon = from_vec(p + pos_[v])
        plat, plon = np.append(plat, mlat), np.append(plon, mlon)
        plat[u], plon[u] = out.lat[u], out.lon[u]
        out.ptsc = np.append(g.ptsc, np.float32(cfg.dt_h / 2))
        # at least one slot: a stretch shorter than vmin_kn * dt_h is sailed in one slot, a little slower
        kmin = max(int(np.ceil(ln / (cfg.vmax_kn * cfg.dt_h) - 1e-9)), 1)
        out.kmin, out.kmax = g.kmin.copy(), g.kmax.copy()
        out.kmin[v, q] = kmin
        out.kmax[v, q] = max(int(np.floor(ln / (cfg.vmin_kn * cfg.dt_h) + 1e-9)), kmin)
        out._land_node = g._land_node.copy(); out._land_node[u] = False
    pfi, pfj = grid.frac_index(plat, plon)
    out.pfi, out.pfj = pfi.astype(np.float32), pfj.astype(np.float32)
    out._pos, out._plat, out._plon = pos_, plat, plon
    return out


def _near_port(g: Graph, p):
    r = g.cfg.port_radius_nm / R_EARTH_NM
    return (arc(p, g._ports[0]) < r) | (arc(p, g._ports[1]) < r)


def land_mask(g: Graph, land):
    """Static exclusion mask (land, shallow water; splatter.land): nodes, and edges checked every
    cfg.mask_step_nm along the great circle between their end nodes. With the dilated ETOPO1 mask a
    sample is blocked if its cell or any neighbour is land, so no edge clips a land cell between samples:
    a point is at most step/2 from a sample, under one cell width (cos(lat) nm) for the default 0.5 nm
    step up to 75 deg latitude."""
    cfg = g.cfg
    if land is False:
        return np.zeros(g.V, bool), np.zeros(g.src.shape, bool)

    def is_land(p):
        lat, lon = from_vec(p)
        return land(lat, lon) & ~_near_port(g, p)

    node_bad = is_land(g._pos)
    live = g.src >= 0
    p1 = g._pos[np.where(live, g.src, 0)]
    p2 = np.broadcast_to(g._pos[:, None, :], p1.shape)
    elen_nm = g.elen / NM
    n = int(math.ceil(elen_nm[live].max() / cfg.mask_step_nm)) + 1
    edge_bad = np.zeros(g.src.shape, bool)
    for f in np.linspace(0, 1, n):
        edge_bad |= is_land((1 - f) * p1 + f * p2)
    return node_bad, edge_bad & live


def apply_mask(g: Graph, grid, hour0: int, n_samples: int = 9):
    """Remove nodes/edges on land (static mask) or in cells the weather blocks during the voyage (ERA5:
    sea ice, a wave-data gap in a cell that has data at other times; nearest wave-grid cell)."""
    cfg = g.cfg
    h1 = hour0 + int(math.ceil(g.T2 * cfg.dt_h)) + 2
    ice = grid.blocked_cells(hour0, h1)
    if ice is None:
        ice = np.zeros((grid.nlat, grid.nlon), bool)

    def is_blocked(p):
        lat, lon = from_vec(p)
        fi, fj = grid.frac_index(lat, lon)
        inside = grid.inside(fi, fj)
        ii = np.clip(np.rint(fi).astype(int), 0, grid.nlat - 1)
        jj = np.clip(np.rint(fj).astype(int), 0, grid.nlon - 1)
        return (ice[ii, jj] & ~_near_port(g, p)) | ~inside

    src = g.src.copy()
    node_bad = is_blocked(g._pos) | ~g._reach | g._land_node
    srcv = np.where(src >= 0, src, 0)
    p1 = g._pos[srcv]
    p2 = np.broadcast_to(g._pos[:, None, :], p1.shape)
    edge_bad = g._land_edge.copy()
    for f in np.linspace(0, 1, n_samples):
        p = (1 - f) * p1 + f * p2
        edge_bad |= is_blocked(p)
    # edge sample points must lie inside the weather grid for interpolation
    p_in = grid.inside(g.pfi, g.pfj)
    edge_bad |= ~p_in[np.where(g.emid >= 0, g.emid, 0)] | ~p_in[srcv] | ~p_in[:g.V, None]
    src[(src >= 0) & (edge_bad | node_bad[srcv] | node_bad[:, None])] = -1
    return src


def time_windows(g: Graph, src):
    """Exact-ish feasible slot windows: earliest/latest arrival from A and to B using kmin/kmax sums."""
    V, W, Ns = g.V, 2 * g.J + 1, g.Ns
    BIG = 1 << 28
    emin = np.full(V, BIG, np.int64); emax = np.full(V, -BIG, np.int64)
    emin[g.start] = 0; emax[g.start] = 0
    has = src >= 0
    sv = np.where(has, src, 0)
    for s in range(g.start // W + 1, Ns + 1):
        sl = slice(s * W, (s + 1) * W)
        cmin = np.where(has[sl], emin[sv[sl]] + g.kmin[sl], BIG)
        cmax = np.where(has[sl], emax[sv[sl]] + g.kmax[sl], -BIG)
        cmin[emin[sv[sl]] >= BIG] = BIG
        cmax[emax[sv[sl]] <= -BIG] = -BIG
        emin[sl] = cmin.min(1); emax[sl] = cmax.max(1)
    # reverse: min/max slots needed from node to B
    rmin = np.full(V, BIG, np.int64); rmax = np.full(V, -BIG, np.int64)
    rmin[g.target] = 0; rmax[g.target] = 0
    for s in range(Ns, 0, -1):
        sl = slice(s * W, (s + 1) * W)
        for q in range(g.DEG):
            ok = has[sl, q] & (rmin[sl] < BIG)
            u = sv[sl, q][ok]
            np.minimum.at(rmin, u, rmin[sl][ok] + g.kmin[sl, q][ok])
            np.maximum.at(rmax, u, rmax[sl][ok] + g.kmax[sl, q][ok])
    lo = np.maximum(emin, g.T1 - rmax)
    hi = np.minimum(emax, g.T2 - rmin)
    ok = (emin < BIG) & (rmin < BIG) & (lo <= hi)
    lo = np.where(ok, lo, 1).astype(np.int32)
    hi = np.where(ok, hi, 0).astype(np.int32)
    lo[g.start], hi[g.start] = 0, 0  # departure is at t = 0 exactly
    return lo, hi


def prepare(route, cfg: Config, grid, hour0: int, g: Graph = None, arrive=None, land=None):
    """Voyage graph for a departure hour0 hours after grid.t0 (g: the static graph from build_graph, built
    here if None). arrive = (T1, T2): arrival window in slots (default [T, T])."""
    if g is None:
        g = build_graph(route, cfg, grid, land)
    g.T1, g.T2 = arrive if arrive is not None else (g.T, g.T)
    assert g.T1 <= g.T <= g.T2
    src = apply_mask(g, grid, hour0)
    lo, hi = time_windows(g, src)
    # drop edges whose source is never feasible
    srcv = np.where(src >= 0, src, 0)
    src = np.where((src >= 0) & (lo[srcv] <= hi[srcv]), src, -1).astype(np.int32)
    out = Graph(**{k: getattr(g, k) for k in g.__dataclass_fields__})
    out.src, out.wlo, out.whi = src, lo, hi
    out._pos = g._pos
    assert lo[g.target] <= g.T1 and g.T2 <= hi[g.target], "target infeasible"
    sample_windows(out)
    return out, g


def sample_windows(g: Graph):
    """Time-index window and table offset of every sample point: nodes need slots [wlo, whi];
    the midpoint of a live edge u -> v needs half-slot indices ts + t over both windows."""
    P = len(g.pfi)
    plo = np.full(P, 1 << 30, np.int64); phi = np.full(P, -(1 << 30), np.int64)
    plo[:g.V], phi[:g.V] = g.wlo, g.whi
    live = g.src >= 0
    u = g.src[live]
    v = np.broadcast_to(np.arange(g.V)[:, None], g.src.shape)[live]
    mid = g.emid[live]
    np.minimum.at(plo, mid, g.wlo[u].astype(np.int64) + g.wlo[v])
    np.maximum.at(phi, mid, g.whi[u].astype(np.int64) + g.whi[v])
    n = np.maximum(phi - plo + 1, 0)
    g.plo, g.phi = plo.astype(np.int32), phi.astype(np.int32)
    g.poff = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
    g.nsamples = int(n.sum())
