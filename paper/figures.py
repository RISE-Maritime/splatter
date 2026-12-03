"""Data figures of the preprint, drawn from the v0.1.0 run outputs in out/paper_runs (no solver runs here).

    python paper/figures.py [lattice slab speed scaling refine arrival]   # -> $SPLATTER_PAPER_OUT/figures/*.pdf
"""
import csv
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import paths

RUNS = paths.OUT
FIG = paths.FIGURES
NE = os.path.join(paths.NE, paths.NE_FILES[0])
INK, MUTED, GRID, BLUE, ORANGE, LAND = "#1f2630", "#5b6470", "#d9d6cd", "#2c5d8f", "#c8642a", "#e6e3da"
ROUTES = (("atl", "Atlantic"), ("pac", "Pacific"))

plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "axes.titlelocation": "left"})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f"{FIG}/{name}.pdf")
    plt.close(fig)


def coast(ax, box):
    x0, x1, y0, y1 = box
    for f in json.load(open(NE))["features"]:
        g = f["geometry"]
        for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            r = np.array(poly[0])
            if r[:, 0].max() < x0 or r[:, 0].min() > x1 or r[:, 1].max() < y0 or r[:, 1].min() > y1:
                continue
            ax.fill(r[:, 0], r[:, 1], color=LAND, lw=0, zorder=0)


def year_gpu(run, route):
    return [x["gpu_s"] for x in json.load(open(f"{RUNS}/{run}/timing_{route}.json")) if "_opt_" in x["case"]]


def speed():
    """Solve time per departure: the GPU over all departures of 2024, the CPU solvers on the benchmark instances."""
    soft = json.load(open(f"{RUNS}/bench_soft.json"))
    vox = json.load(open(f"{RUNS}/bench_voxel_atl.json")) + json.load(open(f"{RUNS}/bench_voxel_pac.json"))
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5), sharey=True, constrained_layout=True)
    labels = ["GPU, sampled limits", "GPU, voxel limits", "CPU slab DP, 16 threads, sampled",
              "CPU slab DP, 16 threads, voxel", "CPU Dijkstra, sampled"]
    for ax, (route, name) in zip(axes, ROUTES):
        for y, (run, c) in enumerate((("year_soft", BLUE), ("year_voxel", BLUE))):
            v = year_gpu(run, route)
            ax.boxplot(v, positions=[y], orientation="horizontal", widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=c, edgecolor=c), medianprops=dict(color="white", lw=1.2),
                       whiskerprops=dict(color=c), capprops=dict(color=c))
        for y, (rows, key) in enumerate(((soft, "dp_16_s"), (vox, "dp_16_s"), (soft, "dijkstra_s")), start=2):
            v = [r[key] for r in rows if r["route"] == route and r.get(key)]
            ax.plot(v, [y] * len(v), ls="", marker="o", ms=3.5, mfc="none", mec=MUTED, mew=0.8)
        ax.set_xscale("log")
        ax.set_xlim(0.1, 600)
        ax.set_yticks(range(5), labels)
        ax.grid(True, axis="x", which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(name)
        ax.set_xlabel("solve time [s]")
    axes[0].invert_yaxis()  # shared axis: once
    save(fig, "speed")


def scaling():
    """Solve time against the number of time-expanded edges, 15 Atlantic lattices."""
    s = json.load(open(f"{RUNS}/scaling_soft/scaling.json"))
    marks = {"time slot": "o", "corridor width": "s", "stage spacing": "^", "lateral moves": "D"}
    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    for key, c, lab in (("dijkstra_s", MUTED, "CPU Dijkstra"), ("dp_16_s", ORANGE, "CPU slab DP, 16 threads"),
                        ("gpu_s", BLUE, "GPU")):
        for series, m in marks.items():
            r = [x for x in s if x["series"] == series]
            ax.plot([x["time_expanded_edges"] for x in r], [x[key] for x in r], ls="", marker=m, ms=4, mfc="none",
                    mec=c, mew=0.9)
        e = max(s, key=lambda x: x["time_expanded_edges"])
        ax.annotate(lab, (e["time_expanded_edges"], e[key]), xytext=(6, 0), textcoords="offset points", color=c,
                    va="center", fontsize=7.5)
    for series, m in marks.items():
        ax.plot([], [], ls="", marker=m, ms=4, mfc="none", mec=INK, mew=0.9, label=series)
    ax.legend(frameon=False, fontsize=7, loc="lower right", title="varied", title_fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3e8, 6e10)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("arcs of the time-expanded graph")
    ax.set_ylabel("solve time [s]")
    save(fig, "scaling")


def track(run, case, day):
    t = list(csv.DictReader(open(f"{RUNS}/{run}/tracks/{case}/{day}.csv")))
    return [float(r["lon_deg"]) for r in t], [float(r["lat_deg"]) for r in t]


def energy(run, case, day):
    d = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    return next(float(r["energy_mwh"]) for r in csv.DictReader(open(f"{RUNS}/{run}/{case}.csv"))
                if r["departure_time_utc"].startswith(d))


def refine(day="20241110", case="atl_opt_sails"):
    """Base and fine lattice optimum of one departure (voxel limits): the Atlantic departure with
    sails on which the fine lattice lowers the evaluated energy most, relative to the base lattice, among the
    departures whose fine-lattice route does not cross Natural Earth land (land_audit.py)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.7), constrained_layout=True)
    box = (-76, -1, 33, 54)
    coast(ax, box)
    for run, c, lw, lab in (("year_voxel", BLUE, 1.2, "base lattice"), ("year_voxel_lanes", ORANGE, 1.2, "fine lattice")):
        ax.plot(*track(run, case, day), color=c, lw=lw, label=f"{lab}, {energy(run, case, day):.1f} MWh")
    ax.set_xlim(box[:2])
    ax.set_ylim(box[2:])
    ax.set_aspect(1 / np.cos(np.radians(43.5)))
    ax.set_xlabel("longitude [deg]")
    ax.set_ylabel("latitude [deg]")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)
    save(fig, "refine")


def arrival():
    """(a) Optimal energy against arrival time for four departures; (b) energy saved per hour of later arrival."""
    arr = f"{RUNS}/arrival_curves_soft/arrival"
    s = json.load(open(f"{arr}/summary.json"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.0, 2.6), constrained_layout=True)
    e = np.load(f"{arr}/curves_atl_wps1.npy").astype(np.float64)
    x = np.array(s["atl_wps1"]["offsets_h"])
    for day, lab in ((14, "15 Jan"), (105, "15 Apr"), (196, "15 Jul"), (288, "15 Oct")):
        ax.plot(x, e[day], color=BLUE, lw=1.1)
        ax.annotate(lab, (x[-1], e[day][-1]), xytext=(3, 4 if day == 14 else -4 if day == 288 else 0),
                    textcoords="offset points", fontsize=7, color=INK, va="center")
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xlim(-48, 60)
    ax.set_xticks(range(-48, 49, 24))
    ax.set_xlabel("arrival relative to nominal [h]")
    ax.set_ylabel("planned energy [MWh]")
    ax.set_title("(a) Atlantic with sails, four departures")
    for route, wps, c, ls, lab in (("atl", 0, BLUE, "--", "Atlantic, no sails"), ("atl", 1, BLUE, "-", "Atlantic, sails"),
                                   ("pac", 0, ORANGE, "--", "Pacific, no sails"), ("pac", 1, ORANGE, "-", "Pacific, sails")):
        e = np.load(f"{arr}/curves_{route}_wps{wps}.npy").astype(np.float64)
        x = np.array(s[f"{route}_wps{wps}"]["offsets_h"])
        i0, k = int(np.argmin(np.abs(x))), int(round(1 / (x[1] - x[0])))
        slope = np.sort((e[:, i0 - k] - e[:, i0 + k]) / (x[i0 + k] - x[i0 - k]))  # MWh saved per hour later
        bx.plot(slope, (np.arange(len(slope)) + 0.5) / len(slope), color=c, ls=ls, lw=1.2, label=lab)
    bx.set_xlim(0, 2.5)
    bx.set_xlabel("energy saved per hour of later arrival [MWh/h]")
    bx.set_ylabel("share of departures")
    bx.set_title("(b) slope at the nominal arrival, 2024")
    bx.grid(True, which="major", color=GRID, lw=0.5)
    bx.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "arrival")


def lattice():
    """(a) The Atlantic base lattice on a map (every third lane and stage) with the great circle and one optimum;
    (b) the edges out of one node; (c) one edge in time: the number of slots fixes the speed."""
    import common
    route_config = common.use("soft")  # the settings and the land mask of the runs
    from splatter.lattice import build_graph
    from splatter.weather import Era5Region
    g = build_graph("atl", route_config("atl"), Era5Region("atl"))
    W = 2 * g.J + 1
    lat, lon = g.lat.reshape(g.Ns + 1, W), g.lon.reshape(g.Ns + 1, W)
    ok = (g._reach & ~g._land_node).reshape(g.Ns + 1, W)
    fig = plt.figure(figsize=(6.0, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], width_ratios=[1.3, 1])
    ax, bx, cx = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    box = (-76, -1, 28, 57)
    coast(ax, box)
    for j in range(0, W, 3):
        ax.plot(np.where(ok[:, j], lon[:, j], np.nan), np.where(ok[:, j], lat[:, j], np.nan), color=GRID, lw=0.35)
    for s in range(0, g.Ns + 1, 3):
        ax.plot(np.where(ok[s], lon[s], np.nan), np.where(ok[s], lat[s], np.nan), color=GRID, lw=0.35)
    ax.plot(lon[:, g.J], lat[:, g.J], color=BLUE, lw=0.9, ls="--", label="central great circle")
    ax.plot(*track("year_voxel", "atl_opt_sails", "20240115"), color=ORANGE, lw=1.3, label="optimum, 15 January 2024")
    ax.set_xlim(box[:2])
    ax.set_ylim(box[2:])
    ax.set_aspect(1 / np.cos(np.radians(43.5)))
    ax.set_xlabel("longitude [deg]")
    ax.set_ylabel("latitude [deg]")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax.set_title("(a) stages along the central great circle and lateral lanes")

    NS, NY, D = 8, 4, 2  # drawn coarse: the runs use D = 4
    for s in range(NS):
        bx.plot(np.full(2 * NY + 1, s), np.arange(-NY, NY + 1), "o", ms=2.2, color=MUTED)
    s0, y0 = 3, 1
    for dy in range(-D, D + 1):
        bx.plot([s0, s0 + 1], [y0, y0 + dy], color=ORANGE, lw=0.9)
    bx.plot(s0, y0, "o", ms=3.5, color=ORANGE)
    bx.set_xlim(-0.5, NS - 0.5)
    bx.set_ylim(-NY - 0.7, NY + 0.7)
    bx.set_xticks([])
    bx.set_yticks([])
    bx.set_xlabel("stage")
    bx.set_ylabel("lane")
    bx.set_title("(b) edges out of one node, $D = 2$")

    t0 = 2
    for k, c in ((3, ORANGE), (5, BLUE), (8, MUTED)):
        cx.plot([0, 1], [t0, t0 + k], color=c, lw=1.1)
        cx.plot(1, t0 + k, "o", ms=3, color=c)
        cx.annotate(f"$k = {k}$", (1, t0 + k), xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=c,
                    va="center")
    cx.plot(0, t0, "o", ms=3.5, color=INK)
    cx.set_xlim(-0.25, 1.45)
    cx.set_ylim(0, 11.5)
    cx.set_xticks([0, 1], ["node $u$", "node $v$"])
    cx.set_yticks(range(0, 12, 2))
    cx.set_ylabel("time slot")
    cx.grid(True, axis="y", color=GRID, lw=0.5)
    cx.set_axisbelow(True)
    cx.set_title("(c) one edge sailed in $k$ slots")
    save(fig, "lattice")


def slab():
    """The time slab: every edge spans at least k_min slots, so k_min layers depend only on earlier layers."""
    from matplotlib.patches import Rectangle
    kmin, T, N, t0 = 3, 13, 7, 6
    fig, ax = plt.subplots(figsize=(5.2, 2.5), constrained_layout=True)
    ax.add_patch(Rectangle((t0 - 0.45, -0.6), kmin - 0.1, N + 0.2, color=BLUE, alpha=0.12, lw=0))
    for t in range(T):
        done, now = t < t0, t0 <= t < t0 + kmin
        ax.plot([t] * N, range(N), ls="", marker="o", ms=3.2, mec=BLUE if now else MUTED, mew=0.8,
                mfc=MUTED if done else BLUE if now else "white")
    for (ts, ns), (tt, nt) in (((3, 1), (6, 2)), ((2, 4), (6, 3)), ((5, 5), (8, 4)), ((1, 0), (7, 1)),
                               ((4, 6), (7, 5)), ((3, 3), (8, 2))):
        ax.annotate("", (tt, nt), (ts, ns), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.9,
                                                             shrinkA=2.5, shrinkB=2.5))
    ax.annotate("", (t0 + kmin - 0.55, N + 0.25), (t0 - 0.45, N + 0.25), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7))
    ax.text(t0 + kmin / 2 - 0.5, N + 0.45, r"$\kappa$ slots", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.text(t0 - 3.2, -1.35, "final", ha="center", fontsize=7.5, color=MUTED)
    ax.text(t0 + 1, -1.35, "slab, evaluated in one launch", ha="center", fontsize=7.5, color=BLUE)
    ax.text(t0 + kmin + 1.7, -1.35, "not yet", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(-0.6, T - 0.4)
    ax.set_ylim(-1.7, N + 1.2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("time slot")
    ax.set_ylabel("lattice node")
    save(fig, "slab")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["lattice", "slab", "speed", "scaling", "refine", "arrival"]:
        globals()[name]()
