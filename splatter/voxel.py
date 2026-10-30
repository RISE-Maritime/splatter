"""Voxel bound of the weather limits along each edge's track (Config.voxel, kernels.cu voxel_violation).

An edge sailed at constant speed is a straight segment in grid-index space: positions linear in lat/lon between
its end nodes, time linear in distance. The weather is
trilinear inside a voxel (a cell of the refined wind grid times a time bin), so its largest corner excess
bounds TWS and Hs at every point of the voxel. footprint() lists, per edge, the refined cells its segment
crosses and the fractions of the edge spent in each; the kernel times them per departure slot and duration.
"""
import numpy as np


def footprint(g, wscale, r):
    """Box (vi0, vj0, vni, vnj: origin in wind grid index, cells along lat and lon of the grid refined r times)
    and, for every edge slot of g.src (V*DEG, absent edges empty), its pieces in CSR form: eoff [V*DEG + 1],
    cell index (row-major in the box) and the fractions s0 < s1 of the edge."""
    live = g.src >= 0
    u = np.where(live, g.src, 0)
    vv = np.broadcast_to(np.arange(g.V)[:, None], g.src.shape)
    wi, wj = wscale * g.pfi[:g.V].astype(np.float64), wscale * g.pfj[:g.V].astype(np.float64)
    used = np.zeros(g.V, bool)
    used[u[live]] = True
    used[vv[live]] = True
    vi0, vj0 = int(np.floor(wi[used].min())), int(np.floor(wj[used].min()))
    vni, vnj = (int(np.ceil(wi[used].max())) - vi0) * r, (int(np.ceil(wj[used].max())) - vj0) * r
    # end points in refined cell coordinates
    a0, b0 = (wi[u] - vi0) * r, (wj[u] - vj0) * r
    a1, b1 = (wi[vv] - vi0) * r, (wj[vv] - vj0) * r
    e = np.flatnonzero(live.reshape(-1))
    a0, b0, a1, b1 = (x.reshape(-1)[e] for x in (a0, b0, a1, b1))
    # crossings of integer lines along each axis, padded with 1.0 (a zero-length piece, dropped below)
    K = int(np.ceil(max(np.abs(a1 - a0).max(), np.abs(b1 - b0).max()))) + 1
    cuts = [np.zeros((len(e), 1)), np.ones((len(e), 1))]
    for x0, x1 in ((a0, a1), (b0, b1)):
        lo = np.minimum(x0, x1)
        n = np.floor(lo)[:, None] + 1 + np.arange(K)[None]
        d = (x1 - x0)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (n - x0[:, None]) / d
        cuts.append(np.where((d != 0) & (s > 0) & (s < 1), s, 1.0))
    s = np.sort(np.concatenate(cuts, axis=1), axis=1)
    s0, s1 = s[:, :-1], s[:, 1:]
    keep = s1 > s0
    sm = 0.5 * (s0 + s1)
    ca = np.floor(a0[:, None] + sm * (a1 - a0)[:, None]).astype(np.int64)
    cb = np.floor(b0[:, None] + sm * (b1 - b0)[:, None]).astype(np.int64)
    assert (ca[keep] >= 0).all() and (ca[keep] < vni).all() and (cb[keep] >= 0).all() and (cb[keep] < vnj).all()
    cnt = np.zeros(g.src.size, np.int64)
    cnt[e] = keep.sum(axis=1)
    eoff = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32)
    cell = (ca * vnj + cb)[keep].astype(np.int32)
    return (vi0, vj0, vni, vnj), eoff, cell, s0[keep].astype(np.float32), s1[keep].astype(np.float32)
