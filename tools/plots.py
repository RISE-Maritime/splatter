"""README figures: yearly energy (optimised vs great circle) and solver timing."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "text.color": INK})


def energy(case):
    r = list(csv.DictReader(open(f"{O}/benchmark/{case}.csv")))
    return np.array([float(x["energy_mwh"]) for x in r])


def fig_energy():
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True)
    days = np.arange(366)
    panels = [("atl", "sails", "Atlantic westbound, with wingsails"), ("atl", "nosails", "Atlantic westbound, no wingsails"),
              ("pac", "sails", "Pacific eastbound, with wingsails"), ("pac", "nosails", "Pacific eastbound, no wingsails")]
    for ax, (r, w, title) in zip(axs.flat, panels):
        o, gc = energy(f"{r}_opt_{w}"), energy(f"{r}_gc_{w}")
        ax.plot(days, gc, color=S2, lw=1.4, label="Great circle, constant speed")
        ax.plot(days, o, color=S1, lw=1.4, label="GPU-optimised route + speed")
        ax.set_title(f"{title}   (mean {o.mean():.0f} vs {gc.mean():.0f} MWh, −{100 * (1 - o.mean() / gc.mean()):.0f}%)",
                     fontsize=9.5, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(0, None)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_ylabel("Energy per voyage [MWh]")
    ticks = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    for ax in axs[1]:
        ax.set_xticks(ticks, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        ax.set_xlabel("Departure date (2024, daily 12:00 UTC)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{DOCS}/energy_2024.png", dpi=130)


def fig_timing():
    b = json.load(open(f"{O}/bench.json"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, route, name in zip(axs, ("atl", "pac"), ("Atlantic (3.8 M states)", "Pacific (16 M states)")):
        rr = [x for x in b if x["route"] == route and not x.get("hard")]  # soft limits; hard rows in the README table
        rows = [("CPU Dijkstra (1 core)", np.median([x["dijkstra_s"] for x in rr]), S2),
                ("CPU slab-DP (16 threads)", np.median([x["dp_16_s"] for x in rr]), S2),
                ("GPU slab-DP (RTX A2000)", np.median([x["gpu_s"] for x in rr]), S1)]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.55)
        ax.set_xscale("log")
        ax.set_yticks(y, [r[0] for r in rows])
        for yi, r in zip(y, rows):
            ax.text(r[1] * 1.15, yi, f"{r[1]:.2f} s" if r[1] < 10 else f"{r[1]:.0f} s", va="center", color=INK, fontsize=9)
        ax.set_xlim(min(r[1] for r in rows) / 2, max(r[1] for r in rows) * 6)
        ax.set_title(f"{name}: seconds per optimal route", fontsize=9.5, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.text(0.01, 0.01, "Median over benchmark instances; log scale. All solvers return the bit-identical optimum.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{DOCS}/timing.png", dpi=130)


if __name__ == "__main__":
    import sys
    fig_energy()
    if "timing" in sys.argv:
        fig_timing()
