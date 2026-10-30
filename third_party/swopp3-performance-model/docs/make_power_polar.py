#!/usr/bin/env python
"""Generate the README power-polar figure (docs/power-polar.png).

A split (mirrored) polar: the left and right halves show two different true-wind
conditions, each comparing required shaft power with and without wind propulsion.

Requires the compiled package plus matplotlib/numpy:
    pip install -r ../requirements-dev.txt
    pip install <a built wheel of swopp3_performance_model>
    python docs/make_power_polar.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import swopp3_performance_model as m

SWH, V = 2.0, 8.0           # waves [m], ship speed [m/s] (common to both halves)
TWS_R, TWS_L = 8.0, 16.0    # true wind [m/s] for the right / left half

twa = np.linspace(0, 180, 361)
ones = np.ones_like(twa)


def curves(tws):
    no = m.predict_no_wps_batch(tws * ones, twa, SWH * ones, twa, V * ones)
    wi = m.predict_with_wps_batch(tws * ones, twa, SWH * ones, twa, V * ones)
    return no, wi


Rno, Rwi = curves(TWS_R)
Lno, Lwi = curves(TWS_L)
thR = np.radians(twa)       # right half: wind angle 0(top)->90(right)->180(bottom)
thL = np.radians(-twa)      # left half: mirror image

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(7.0, 7.6))
ax = plt.subplot(111, projection="polar")
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)

c_no, c_wps = "#c0392b", "#16806a"
for th, no, wi in [(thR, Rno, Rwi), (thL, Lno, Lwi)]:
    ax.fill_between(th, wi, no, where=(no >= wi), color=c_wps, alpha=0.13, lw=0, zorder=1)
    ax.plot(th, no, color=c_no, lw=2.3, zorder=3)
    ax.plot(th, wi, color=c_wps, lw=2.3, zorder=3)

ax.set_thetagrids(
    range(0, 360, 45),
    labels=["head\n0°", "45°", "beam\n90°", "135°", "following\n180°",
            "135°", "beam\n90°", "45°"])
ax.tick_params(axis="x", pad=8, labelsize=10, colors="#333")

ymax = max(Rno.max(), Lno.max())
ax.set_ylim(0, ymax * 1.06)
ax.set_yticks([1000, 2000, 3000, 4000])
ax.set_yticklabels(["1000", "2000", "3000", "4000 kW"], fontsize=8.5, color="#555")
ax.set_rlabel_position(8)
for lbl in ax.get_yticklabels():
    lbl.set_bbox(dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))
ax.grid(color="#dcdcdc", lw=0.7)
ax.spines["polar"].set_color("#bbbbbb")

fig.suptitle("Required shaft power vs. wind angle", y=0.96, fontsize=14)
fig.text(0.5, 0.915, "waves 2 m   ·   ship speed 8 m/s", ha="center", fontsize=10, color="#666")
fig.text(0.135, 0.85, "true wind\n16 m/s", ha="left", va="top", fontsize=10.5, color="#333", weight="bold")
fig.text(0.865, 0.85, "true wind\n8 m/s", ha="right", va="top", fontsize=10.5, color="#333", weight="bold")

handles = [
    Line2D([], [], color=c_no, lw=2.3, label="No wind propulsion"),
    Line2D([], [], color=c_wps, lw=2.3, label="With wind propulsion (sails)"),
    Patch(facecolor=c_wps, alpha=0.18, label="Power saved by the sails"),
]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08),
          frameon=False, fontsize=10, labelspacing=0.7, handlelength=1.8)

fig.subplots_adjust(top=0.83, bottom=0.14)
plt.savefig("docs/power-polar.png", dpi=150, bbox_inches="tight", facecolor="white")
print("wrote docs/power-polar.png")
