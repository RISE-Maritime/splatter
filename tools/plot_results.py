"""Figures for the arrival-time curves and the scaling benchmark (style as tools/plots.py).

    python3 tools/plot_results.py      # -> docs/arrival_curves.png, docs/scaling.png
"""
import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
BAND = "#b7d3f6"  # blue ramp step 150
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "text.color": INK})


def tidy(ax):
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_arrival():
    s = json.load(open(f"{O}/arrival/summary.json"))
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    panels = [("atl", 1, "Atlantic westbound, with wingsails"), ("atl", 0, "Atlantic westbound, no wingsails"),
              ("pac", 1, "Pacific eastbound, with wingsails"), ("pac", 0, "Pacific eastbound, no wingsails")]
    for ax, (r, w, title) in zip(axs.flat, panels):
        c = np.load(f"{O}/arrival/curves_{r}_wps{w}.npy").astype(np.float64)
        x = np.array(s[f"{r}_wps{w}"]["offsets_h"])
        i0 = int(np.argmin(np.abs(x)))
        rel = c - c[:, i0:i0 + 1]
        lo, med, hi = np.nanpercentile(rel, [10, 50, 90], axis=0)
        ax.fill_between(x, lo, hi, color=BAND, lw=0, label="10–90% of departures")
        ax.plot(x, med, color=S1, lw=2, label="median")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(f"{title}   (median E(T₀) {np.median(c[:, i0]):.0f} MWh)", fontsize=9.5, loc="left")
        ax.set_ylabel("Change from nominal arrival [MWh]")
        tidy(ax)
    for ax in axs[1]:
        ax.set_xlabel("Arrival relative to the nominal passage time [h]")
        ax.set_xticks(range(-48, 49, 12))
    axs[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Optimal voyage energy against arrival time, one GPU solve per departure (366 departures, 2024)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{DOCS}/arrival_curves.png", dpi=130)


def fig_scaling():
    rows = json.load(open(f"{O}/scaling.json"))
    seen, pts = set(), []
    for r in rows:  # the base lattice is listed in every series; plot it once
        k = json.dumps(r["cfg"], sort_keys=True)
        if k not in seen:
            seen.add(k)
            pts.append(r)
    x = np.array([p["time_expanded_edges"] for p in pts]) / 1e9
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for key, col, name in (("dijkstra_s", S2, "Dijkstra, CPU"), ("dp_16_s", S3, "slab DP, 16 CPU threads"),
                           ("gpu_s", S1, "slab DP, GPU")):
        y = np.array([p[key] for p in pts])
        o = np.argsort(x)
        ax.plot(x[o], y[o], "o", color=col, ms=6, mec=SURF, mew=1.5, label=name)
        ax.annotate(name, (x[o][-1], y[o][-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time-expanded edges [billions]")
    ax.set_ylabel("Solve time [s]")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    tidy(ax)
    ax.set_title("Solve time against problem size (Atlantic, 2024-01-15, one lattice dimension varied at a time)",
                 fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(f"{DOCS}/scaling.png", dpi=130)


if __name__ == "__main__":
    fig_arrival()
    fig_scaling()
