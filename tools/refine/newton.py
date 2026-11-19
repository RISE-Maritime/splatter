"""Continuous refinement of a fixed-arrival route: Newton steps on the block-tridiagonal system with a log barrier on
the limits (experimental tool, outside the splatter package).

The route is L waypoints. Waypoint i may move along a fixed normal to the starting route (offset y_i, nm) and
change its time t_i (h); the end waypoints and the arrival time are fixed. Each leg's cost depends only on its two
end waypoints, so the Hessian is block-tridiagonal with 2x2 blocks and a Newton step is a block-Thomas solve.

Leg model (matching splatter.evaluate): constant speed along the leg, S midpoint samples per leg, trilinear ERA5,
SWOPP3 power model. Leg length and heading use the WGS84 radii at the leg's mid-latitude (legs of ~15 nm), the
heading turns along the leg with the meridian convergence. The barrier, per sample, keeps Hs < 7 m, TWS < 20 m/s
and the distance to the nearest cell of the (dilated) land raster, as a square, above LAND_CELLS; per leg, the speed within [VMIN, VMAX] and the length above MIN_LEG of its starting length. Slacks are
capped at 1, so the barrier is zero away from a limit.

The derivatives are computed on the device; the banded system (2(L-2) unknowns) is solved on the host by banded
Cholesky. Damping: Levenberg-Marquardt (lam I in scaled variables), a step is kept if it stays strictly
feasible and the actual decrease is at least ETA of the predicted one. The barrier weight mu is lowered in stages;
each stage's end route is returned so the caller can pick the best one by the host evaluator.
"""
import os
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "third_party/swopp3-performance-model/differentiable"))
from performance_model import predict_power_batch  # noqa: E402

A_WGS, F_WGS = 6378137.0, 1 / 298.257223563
E2 = F_WGS * (2 - F_WGS)
NM = 1852.0
KN = NM / 3600.0
HS_MAX, TWS_MAX = 6.99, 19.98  # barrier limits, inside 7 m / 20 m/s: the evaluator samples each leg at other points
S_LIM = 64                     # limit samples per leg, end to end
VMIN, VMAX = 2.0, 16.0          # kn
LAND_CELLS = 0.25               # land threshold [raster cells]: distance to the nearest dilated-land cell (square),
S_LAND = 64                     # at S_LAND points per leg; a leg whose start is closer gets half its start distance.
LAND_WIN, LAND_CAP = 2, 2.0     # Distance is 1-Lipschitz, so a threshold of half the point spacing keeps the whole
                                # leg off land. Window half-width and cap of the distance search [cells].
MIN_LEG = 0.25                  # a leg keeps at least this share of its starting length (waypoints move along
                                # normals, which meet on the inside of a turn; without it a leg can collapse)
Y_SCALE = 10.0                  # nm per unit of the scaled offset variable
ETA = 1e-4
LAM_MIN, LAM_MAX = 1e-6, 1e8   # per-waypoint damping range (scaled variables)


def radii(lat_deg):
    """Meridional and prime-vertical radii of WGS84 [nm per radian]."""
    s2 = jnp.sin(jnp.radians(lat_deg)) ** 2
    w = jnp.sqrt(1 - E2 * s2)
    return A_WGS * (1 - E2) / w**3 / NM, A_WGS / w / NM


def subdivide(h, lat, lon, L):
    """Each edge of a polyline (lon continuous) split into k equal pieces, k such that the result has about L
    points; keeps the vertices, so the route does not cut corners. Times interpolated."""
    k = max(1, round((L - 1) / (len(lat) - 1)))
    f = np.arange(k) / k
    out = [np.r_[(np.asarray(a)[:-1, None] + f * np.diff(a)[:, None]).ravel(), a[-1]] for a in (h, lat, lon)]
    return tuple(out)


def normals(lat, lon):
    """Unit lateral directions (deg lat, deg lon per nm) to the polyline, from central-difference tangents."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    M, N = (np.asarray(r) for r in radii(lat))
    de = np.gradient(lon) * np.radians(1) * N * np.cos(np.radians(lat))
    dn = np.gradient(lat) * np.radians(1) * M
    n = np.hypot(de, dn)
    ee, en = -dn / n, de / n                                  # tangent rotated +90 deg (to the left)
    return en / (np.radians(1) * M), ee / (np.radians(1) * N * np.cos(np.radians(lat)))


@jax.tree_util.register_pytree_node_class
class Fields:
    """Device copies of the weather frames and the land distance needed for one departure (a pytree, passed to the
    compiled functions as an argument so one compilation serves every departure of the same shape)."""

    def __init__(self, grid, frame0, hours, land=None, cubic_t=False):
        f_start, f1 = max(frame0 - 1, 0), frame0 + int(np.ceil(hours)) + 3   # one spare frame each side (cubic)
        self.wind = jnp.asarray(np.asarray(grid.wind[0, f_start:f1]))   # float32 storage, float64 after gathers
        self.wave = jnp.asarray(np.asarray(grid.wave[0, f_start:f1]))
        self.t_off, self.cubic_t = frame0 - f_start, cubic_t
        self.lat0, self.lon0, self.res, self.ws = grid.lat0, grid.lon0, grid.res, grid.wscale
        self.nlat, self.nlon = grid.nlat, grid.nlon
        self.land = None
        if land is not None:                                              # splatter.land.GridMask
            self.land, self.l_lat0, self.l_lon0, self.l_res = jnp.asarray(land.b), land.lat0, land.lon0, land.res

    _META = ("lat0", "lon0", "res", "ws", "nlat", "nlon", "l_lat0", "l_lon0", "l_res", "t_off", "cubic_t")

    def tree_flatten(self):
        return (self.wind, self.wave, self.land), tuple(getattr(self, k, None) for k in self._META)

    @classmethod
    def tree_unflatten(cls, aux, children):
        F = object.__new__(cls)
        F.wind, F.wave, F.land = children
        for k, v in zip(cls._META, aux):
            setattr(F, k, v)
        return F


def _interp(arr, fh, fi, fj, cubic_t):
    """Bilinear in space; in time linear (as splatter.evaluate) or Catmull-Rom (interpolating, C1, so the Hessian
    sees the weather's curvature in time)."""
    h0, i0, j0 = (jax.lax.stop_gradient(jnp.floor(x)).astype(jnp.int32) for x in (fh, fi, fj))
    at, ai, aj = (fh - h0)[:, None], (fi - i0)[:, None], (fj - j0)[:, None]
    if cubic_t:
        tw = ((-1, 0.5 * (-at + 2 * at**2 - at**3)), (0, 0.5 * (2 - 5 * at**2 + 3 * at**3)),
              (1, 0.5 * (at + 4 * at**2 - 3 * at**3)), (2, 0.5 * (at**3 - at**2)))
    else:
        tw = ((0, 1 - at), (1, at))
    out = 0.0
    for dh, wt in tw:
        for di, wi in ((0, 1 - ai), (1, ai)):
            for dj, wj in ((0, 1 - aj), (1, aj)):
                out = out + wt * wi * wj * arr[h0 + dh, i0 + di, j0 + dj].astype(jnp.float64)
    return out


def _land_distance(mask, fi, fj):
    """Distance [cells] from each point to the nearest blocked cell of a GridMask raster, the cell taken as the unit
    square around its centre (the mask's nearest-cell lookup flags exactly the points inside one), searched in a
    (2 LAND_WIN + 1)^2 window and capped at LAND_CAP."""
    i0, j0 = (jax.lax.stop_gradient(jnp.rint(x)).astype(jnp.int32) for x in (fi, fj))
    d = jnp.full(fi.shape, LAND_CAP)
    for di in range(-LAND_WIN, LAND_WIN + 1):
        for dj in range(-LAND_WIN, LAND_WIN + 1):
            i = jnp.clip(i0 + di, 0, mask.shape[0] - 1)
            j = jnp.clip(j0 + dj, 0, mask.shape[1] - 1)
            dx = jnp.maximum(jnp.abs(fj - j) - 0.5, 0.0)
            dy = jnp.maximum(jnp.abs(fi - i) - 0.5, 0.0)
            d = jnp.where(mask[i, j], jnp.minimum(d, jnp.sqrt(dx * dx + dy * dy + 1e-12)), d)
    return d


def sample(F, hours, lat, lon):
    """[u10, v10, swh, cos mwd, sin mwd] as splatter.evaluate.sample_weather."""
    fi = jnp.clip((lat - F.lat0) / F.res, 0, F.nlat - 1.0001)
    fj = jnp.clip((jnp.mod(lon - F.lon0, 360.0)) / F.res, 0, F.nlon - 1.0001)
    fh = hours + F.t_off
    return jnp.concatenate([_interp(F.wind, fh, F.ws * fi, F.ws * fj, F.cubic_t),
                            _interp(F.wave, fh, fi, fj, F.cubic_t)], axis=1)


def _leg_land(zA, zB, b, F):
    """Land distance [cells] at S_LAND points from end to end of the leg (straight in lat/lon, as the land check)."""
    if F.land is None:
        return jnp.full(S_LAND, LAND_CAP)
    f = jnp.linspace(0.0, 1.0, S_LAND)
    latA, lonA, latB, lonB = _ends(zA, zB, b)
    lat, lon = latA + f * (latB - latA), lonA + f * (lonB - lonA)
    return _land_distance(F.land, (lat - F.l_lat0) / F.l_res, jnp.mod(lon - F.l_lon0, 360.0) / F.l_res)


def _ends(zA, zB, b):
    """End positions of a leg; z = (y / Y_SCALE, t), b = (latA, lonA, nA_lat, nA_lon, latB, lonB, nB_lat, nB_lon,
    land threshold)."""
    return (b[0] + Y_SCALE * zA[0] * b[2], b[1] + Y_SCALE * zA[0] * b[3],
            b[4] + Y_SCALE * zB[0] * b[6], b[5] + Y_SCALE * zB[0] * b[7])


def _geom(zA, zB, b, S):
    """Energy sample positions, times and headings of one leg (S midpoints)."""
    f = (jnp.arange(S) + 0.5) / S
    latA, lonA, latB, lonB = _ends(zA, zB, b)
    phi = 0.5 * (latA + latB)
    M, N = radii(phi)
    dn = jnp.radians(latB - latA) * M
    de = jnp.radians(lonB - lonA) * N * jnp.cos(jnp.radians(phi))
    dist = jnp.sqrt(dn * dn + de * de)
    hdg = jnp.degrees(jnp.arctan2(de, dn)) + (f - 0.5) * (lonB - lonA) * jnp.sin(jnp.radians(phi))
    dt = zB[1] - zA[1]
    return latA + f * (latB - latA), lonA + f * (lonB - lonA), zA[1] + f * dt, hdg, dist, dt


def leg(zA, zB, b, F, S, wps):
    """Energy [kWh] of one leg and its barrier slacks (capped at 1, so the barrier is zero away from a limit);
    b[8] is the leg's land threshold [cells], b[9] its starting length [nm]."""
    lat, lon, hrs, hdg, dist, dt = _geom(zA, zB, b, S)
    w = sample(F, hrs, lat, lon)
    dl = _leg_land(zA, zB, b, F)
    u, v, hs = w[:, 0], w[:, 1], w[:, 2]
    mwd = jnp.degrees(jnp.arctan2(w[:, 4], w[:, 3]))
    tws = jnp.sqrt(u * u + v * v)
    twa = jnp.degrees(jnp.arctan2(-u, -v)) - hdg
    vs = dist / dt
    pw = predict_power_batch(tws, twa, hs, mwd - hdg, vs * KN, wps=wps, xp=jnp)
    energy = jnp.sum(pw) * dt / S
    f = jnp.linspace(0.0, 1.0, S_LIM)                                  # limits: end to end, denser than energy
    latA, lonA, latB, lonB = _ends(zA, zB, b)
    wl = sample(F, zA[1] + f * dt, latA + f * (latB - latA), lonA + f * (lonB - lonA))
    hs, tws = wl[:, 2], jnp.sqrt(wl[:, 0] ** 2 + wl[:, 1] ** 2)
    slack = jnp.concatenate([1 - hs / HS_MAX, 1 - tws / TWS_MAX, jnp.minimum(dl / b[8] - 1, 1.0),
                             jnp.minimum(jnp.stack([vs / VMIN - 1, 1 - vs / VMAX, dist / (MIN_LEG * b[9]) - 1]), 1.0)])
    return energy, slack


def _leg_obj(zA, zB, b, F, S, wps, mu):
    e, s = leg(zA, zB, b, F, S, wps)
    bar = jnp.where(jnp.all(s > 0), -jnp.sum(jnp.log(jnp.where(s > 0, s, 1.0))), jnp.inf)
    return e + mu * bar


@partial(jax.jit, static_argnames=("S", "wps"))
def leg_objs(z, mu, base, F, S, wps):
    """Per-leg energy plus barrier [L-1] (inf where a leg is not strictly feasible)."""
    return jax.vmap(_leg_obj, (0, 0, 0, None, None, None, None))(z[:-1], z[1:], base, F, S, wps, mu)


@partial(jax.jit, static_argnames=("S", "wps"))
def legs(z, base, F, S, wps):
    return jax.vmap(leg, (0, 0, 0, None, None, None))(z[:-1], z[1:], base, F, S, wps)


@partial(jax.jit, static_argnames=("S", "wps"))
def parts(z, mu, base, F, S, wps):
    """Gradient [n, 2], diagonal blocks [n, 2, 2] and couplings i -> i+1 [n-1, 2, 2] of the objective in the
    n = L - 2 interior waypoints, assembled from the per-leg derivatives in (zA, zB), which are also returned."""
    def f4(x, b):
        return _leg_obj(x[:2], x[2:], b, F, S, wps, mu)
    x = jnp.concatenate([z[:-1], z[1:]], axis=1)
    G, H = jax.vmap(jax.grad(f4))(x, base), jax.vmap(jax.hessian(f4))(x, base)
    return G[:-1, 2:] + G[1:, :2], H[:-1, 2:, 2:] + H[1:, :2, :2], H[1:-1, :2, 2:], G, H


def newton_step(g, D, B, lam, frozen=None):
    """Solve (H + diag(lam)) p = -g (lam: scalar or one value per interior waypoint) for the block-tridiagonal H
    by banded Cholesky (host; 2n unknowns, bandwidth 3); waypoints in `frozen` do not move.
    Returns the step [n, 2] and the predicted decrease of the undamped model, or None if H + lam I is not
    positive definite."""
    from scipy.linalg import cho_solve_banded, cholesky_banded
    g, D, B = (np.asarray(a) for a in (g, D, B))
    n = len(g)
    ab = np.zeros((4, 2 * n))                                      # upper form: ab[3 + i - j, j] = A[i, j]
    lam = np.broadcast_to(lam, (n,))
    if frozen is not None:
        lam = np.where(frozen, 1e30, lam)
    ab[3, 0::2], ab[3, 1::2] = D[:, 0, 0] + lam, D[:, 1, 1] + lam
    ab[2, 1::2] = D[:, 0, 1]
    ab[1, 2::2], ab[0, 3::2] = B[:, 0, 0], B[:, 0, 1]              # rows 2i, 2i+1; columns 2i+2, 2i+3
    ab[2, 2::2], ab[1, 3::2] = B[:, 1, 0], B[:, 1, 1]
    try:
        c = cholesky_banded(ab)
    except np.linalg.LinAlgError:
        return None
    p = -cho_solve_banded((c, False), g.ravel()).reshape(n, 2)
    if frozen is not None:
        p[frozen] = 0.0
    Hp = np.einsum("nij,nj->ni", D, p)
    Hp[:-1] += np.einsum("nij,nj->ni", B, p[1:])
    Hp[1:] += np.einsum("nji,nj->ni", B, p[:-1])
    return p, -(np.sum(g * p) + 0.5 * np.sum(p * Hp))


@jax.jit
def _start_land(z, base, F):
    return jax.vmap(lambda zA, zB, b: jnp.min(_leg_land(zA, zB, b, F)))(z[:-1], z[1:], base)


def make_solver(F, base, z0, S=20, wps=True):
    """base: [L-1, 8] per-leg end points and normals; z0 the start, which sets each leg's land threshold. Returns
    parts(z, mu), leg_objs(z, mu), legs(z) on z [L, 2] (ends fixed), bound to one departure, and the interior
    waypoints to freeze: both ends of every leg whose start is closer to land than 2 LAND_CELLS, where the land
    samples no longer guarantee that the leg stays off land."""
    d0 = np.asarray(_start_land(jnp.asarray(z0), jnp.asarray(base), F))
    base9 = jnp.asarray(np.c_[base, np.minimum(LAND_CELLS, 0.5 * d0)])
    len0 = np.asarray(jax.vmap(lambda zA, zB, b: _geom(zA, zB, b, 1)[4])(jnp.asarray(z0)[:-1], jnp.asarray(z0)[1:], base9))
    base = jnp.asarray(np.c_[np.asarray(base9), len0])
    near = d0 < 2 * LAND_CELLS
    return (lambda z, mu: parts(z, mu, base, F, S, wps), lambda z, mu: leg_objs(z, mu, base, F, S, wps),
            lambda z: legs(z, base, F, S, wps), near[:-1] | near[1:])


def setup(h, lat, lon, L):
    """Subdivided route (about L points), its normals and the per-leg base array; z0 [points, 2]."""
    th, la, lo = subdivide(np.asarray(h, np.float64), np.asarray(lat, np.float64), np.asarray(lon, np.float64), L)
    nla, nlo = normals(la, lo)
    base = np.stack([la[:-1], lo[:-1], nla[:-1], nlo[:-1], la[1:], lo[1:], nla[1:], nlo[1:]], axis=1)
    return base, np.stack([np.zeros(len(th)), th], axis=1), (la, lo, nla, nlo)


def positions(z, geo):
    la, lo, nla, nlo = geo
    y = Y_SCALE * np.asarray(z[:, 0])
    return la + y * nla, lo + y * nlo, np.asarray(z[:, 1])


def refine(parts, leg_objs, z0, frozen=None, mus=(1.0, 0.1, 1e-2, 1e-3, 1e-4), iters=40, lam0=1e3, log=None):
    """Barrier stages of damped Newton steps with one damping value per interior waypoint. A step is kept if the
    total objective decreases by at least ETA of the predicted decrease. After each step the predicted and actual
    change of every leg are compared: the damping rises at the end waypoints of legs where they disagree (kinks:
    the power clamp at zero, angle folding, interpolation cells, a limit) and falls elsewhere. Returns per stage the
    end z and the counts of accepted steps, damped systems that were not positive definite, and rejected steps."""
    z = jnp.asarray(z0)
    lam = np.full(z.shape[0] - 2, lam0)
    out = []
    for mu in mus:
        o = np.asarray(leg_objs(z, mu))
        assert np.all(np.isfinite(o)), "starting route not strictly feasible for the barrier"
        n = dict(acc=0, notpd=0, rej=0)
        g, D, B, G, H = parts(z, mu)
        for _ in range(iters):
            r = newton_step(g, D, B, lam, frozen)
            if r is None:
                n["notpd"] += 1
                lam = np.minimum(lam * 10.0, LAM_MAX)
                continue
            p, pred = r
            step = np.zeros(z.shape)
            step[1:-1] = p
            dx = np.concatenate([step[:-1], step[1:]], axis=1)
            pred_leg = -(np.einsum("ni,ni->n", G, dx) + 0.5 * np.einsum("ni,nij,nj->n", dx, H, dx))
            o_new = np.asarray(leg_objs(z + step, mu))
            act_leg = o - o_new
            bad_leg = ~(np.abs(act_leg - pred_leg) <= 0.25 * np.maximum(np.abs(pred_leg), np.abs(pred_leg).mean()))
            bad = bad_leg[:-1] | bad_leg[1:]                       # interior waypoint i: legs i-1 and i
            dec = o.sum() - o_new.sum()
            if np.isfinite(dec) and dec >= ETA * pred:
                z, o = z + step, o_new
                n["acc"] += 1
                lam = np.clip(np.where(bad, lam * 4.0, lam / 2.0), LAM_MIN, LAM_MAX)
                g, D, B, G, H = parts(z, mu)
            else:
                n["rej"] += 1
                lam = np.minimum(np.where(bad, lam * 10.0, lam * 2.0), LAM_MAX)
        if log:
            log(f"mu {mu:g}: J {o.sum():.2f} {n}, lam median {np.median(lam):.3g} max {lam.max():.3g}, "
                f"|g| {float(jnp.linalg.norm(g)):.3g}")
        out.append((np.asarray(z), n))
    return out
