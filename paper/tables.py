"""Tables of the preprint from the v0.1.0 run outputs in out/paper_runs. Writes $SPLATTER_PAPER_OUT/tables/*.tex and prints the
same numbers.

    python paper/tables.py   # -> $SPLATTER_PAPER_OUT/tables/*.tex
"""
import csv
import json
import os
import statistics as st

import numpy as np

import paths

RUNS = paths.OUT
TAB = paths.TABLES
ROUTES = (("atl", "Atlantic"), ("pac", "Pacific"))
CASES = [(r, w) for r, _ in ROUTES for w in ("nosails", "sails")]
# The fine lattice of both routes is 5 nm lanes with D = 8: year.py voxel --lattice lanes.
FINE_RUN = {"atl": "year_voxel_lanes", "pac": "year_voxel_lanes"}


def rdir(run, route):
    return FINE_RUN[route] if run == "year_voxel_fine" else run


NAME = {"atl": "Atlantic", "pac": "Pacific", "nosails": "no sails", "sails": "sails"}


def write(name, lines):
    os.makedirs(TAB, exist_ok=True)
    with open(f"{TAB}/{name}.tex", "w") as f:
        f.write("% Written by paper/tables.py; do not edit.\n" + "\n".join(lines) + "\n")
    print(f"--- {name}")
    print("\n".join(lines))


def rng(v, fmt):
    return fmt % min(v) if min(v) == max(v) else f"{fmt % min(v)}--{fmt % max(v)}"


def lattices():
    """Table 1: the lattices (sizes for the departure of 15 January 2024, from sizes.py)."""
    out = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
           r"Passage & Lattice & $\Delta s$ & $\Delta y$ & $D$ & $\Delta t$ & Half-width & Nodes & Edges & States & Arcs \\",
           r" & & [nm] & [nm] & & [min] & [nm] & & & [$10^6$] & [$10^9$] \\", r"\midrule"]
    for r in json.load(open(f"{RUNS}/lattice_sizes.json"))["lattices"]:
        out.append(f"{NAME[r['route']]} & {r['lattice']} & {r['ds_nm']:g} & {r['dy_nm']:g} & {r['D']} & "
                   f"{60 * r['dt_h']:g} & {r['width_nm']:g} & \\num{{{r['nodes']}}} & \\num{{{r['edges']}}} & "
                   f"{r['states'] / 1e6:.1f} & {r['arcs'] / 1e9:.1f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("lattices", out)


def speed():
    """Table 3: solve time and exactness on the benchmark instances."""
    soft = json.load(open(f"{RUNS}/bench_soft.json"))
    vox = json.load(open(f"{RUNS}/bench_voxel_atl.json")) + json.load(open(f"{RUNS}/bench_voxel_pac.json"))
    dp1_pac = json.load(open(f"{RUNS}/bench_voxel_pac_dp1.json"))
    out = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
           r"Passage & Limits & $n$ & GPU [s] & \multicolumn{2}{c}{Slab DP, 16 thr.} & \multicolumn{2}{c}{Dijkstra} "
           r"& Identical \\",
           r" & & & & [s] & ratio & [s] & ratio & \\", r"\midrule"]
    for mode, rows in (("sampled", soft), ("voxel", vox)):
        for route, name in ROUTES:
            r = [x for x in rows if x["route"] == route]
            cpu = [k for k in ("dp_16", "dp_1", "dijkstra") if all(x.get(f"{k}_s") for x in r)]
            ident = sum(all(x[f"{k}_bit_identical"] and x[f"{k}_same_path"] for k in cpu)
                        and x["gpu_deterministic"] for x in r)
            cell = {}
            for k in ("dp_16", "dijkstra"):
                if k in cpu:
                    cell[k] = (rng([x[f"{k}_s"] for x in r], "%.1f" if k == "dp_16" else "%.0f"),
                               rng([round(x[f"{k}_s"] / x["gpu_s"]) for x in r], "%d"))
                else:
                    cell[k] = ("n/a", "n/a")
            out.append(f"{name} & {mode} & {len(r)} & {rng([x['gpu_s'] for x in r], '%.2f')} & {cell['dp_16'][0]} & "
                       f"{cell['dp_16'][1]} & {cell['dijkstra'][0]} & {cell['dijkstra'][1]} & {ident}/{len(r)} \\\\")
            if "dp_1" in cpu:
                print(f"   dp_1 ratio {route} {mode}: {rng([round(x['dp_1_s'] / x['gpu_s']) for x in r], '%d')}")
    print(f"   dp_1 pac along track, standalone: {dp1_pac['secs']:.0f} s")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("speed", out)


def year_rows(run, route, kind, wps):
    return list(csv.DictReader(open(f"{RUNS}/{rdir(run, route)}/{route}_{kind}_{wps}.csv")))


def mean_over(run, route, kind, wps):
    """Mean evaluated energy and the number of departures with any time over a limit (evaluator, 0.1 h steps).
    The count uses the saved hours over the limits: the maxima in the CSV are rounded to three decimals."""
    e = st.mean(float(r["energy_mwh"]) for r in year_rows(run, route, kind, wps))
    v = json.load(open(f"{RUNS}/{rdir(run, route)}/violations_{route}_{kind}_{wps}.json"))
    assert len(v) == 366
    return e, sum(x > 0 for x in v), st.mean(v)


def year():
    """Table 5: the year of departures. Departures over a limit, mean hours over, and the energy of the optimum with
    voxel limits relative to sampled limits. Mean energies are not tabulated."""
    out = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
           r"Passage & Sails & \multicolumn{2}{c}{Great-circle route} & \multicolumn{2}{c}{Sampled limits} & "
           r"\multicolumn{2}{c}{Voxel limits} & Energy \\",
           r" & & over & hours & over & hours & base & fine & [\%] \\", r"\midrule"]
    for route, wps in CASES:
        _, gc_over, gc_h = mean_over("year_soft", route, "gc", wps)
        e_soft, soft_over, soft_h = mean_over("year_soft", route, "opt", wps)
        e_vox, vox_over, _ = mean_over("year_voxel", route, "opt", wps)
        _, fine_over, _ = mean_over("year_voxel_fine", route, "opt", wps)
        out.append(f"{NAME[route]} & {NAME[wps]} & {gc_over} & {gc_h:.1f} & {soft_over} & {soft_h:.1f} & "
                   f"{vox_over} & {fine_over} & ${100 * (e_vox / e_soft - 1):+.2f}$ \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("year", out)
    for run in ("year_soft", "year_voxel", "year_voxel_fine"):
        for route, _ in ROUTES:
            t = sorted(x["gpu_s"] for x in json.load(open(f"{RUNS}/{rdir(run, route)}/timing_{route}.json")) if "_opt_" in x["case"])
            q = lambda p: t[int(round(p * (len(t) - 1)))]
            print(f"   gpu_s {run} {route}: median {st.median(t):.2f} (p5 {q(0.05):.2f}, p95 {q(0.95):.2f}), "
                  f"sum {sum(t) / 60:.1f} min, n {len(t)}")


def refine():
    """Table 4: lattice refinement, evaluated energy relative to the base lattice."""
    lc = json.load(open(f"{RUNS}/lattice_check_soft/lattice_check.json"))
    base = {(r["route"], r["date"], r["wps"]): r["eval_mwh"] for r in lc if r["variant"] == "base"}
    variants = []
    for r in lc:
        if r["variant"] != "base" and (r["route"], r["variant"]) not in variants:
            variants.append((r["route"], r["variant"]))
    out = [r"\begin{tabular}{llrrrr}", r"\toprule",
           r"Passage & Lattice & \multicolumn{2}{c}{No sails [\%]} & \multicolumn{2}{c}{Sails [\%]} \\",
           r" & & median & largest & median & largest \\", r"\midrule",
           r"\multicolumn{6}{l}{\emph{12 departures, sampled limits}} \\"]
    for route, v in variants:
        cells = []
        for wps in (0, 1):
            d = [100 * (r["eval_mwh"] / base[(route, r["date"], wps)] - 1) for r in lc
                 if r["route"] == route and r["variant"] == v and r["wps"] == wps]
            assert len(d) == 12
            cells.append(f"${st.median(d):+.2f}$ & ${min(d):+.2f}$")
        out.append(f"{NAME[route]} & {v.replace('±', r'$\pm$')} & " + " & ".join(cells) + r" \\")
    out += [r"\midrule", r"\multicolumn{6}{l}{\emph{366 departures, voxel limits, fine lattice}} \\"]
    for route, name in ROUTES:
        cells = []
        for wps in ("nosails", "sails"):
            b = [float(r["energy_mwh"]) for r in year_rows("year_voxel", route, "opt", wps)]
            f = [float(r["energy_mwh"]) for r in year_rows("year_voxel_fine", route, "opt", wps)]
            d = [100 * (y / x - 1) for x, y in zip(b, f)]
            cells.append(f"${st.median(d):+.2f}$ & ${min(d):+.2f}$")
            print(f"   fine year {route} {wps}: mean of year {100 * (st.mean(f) / st.mean(b) - 1):+.2f}%, "
                  f"worse than base on {sum(x > 0 for x in d)} days")
        out.append(f"{name} & fine & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("refine", out)


def refinement():
    """Table 6: continuous refinement (paper/refine.py) from the base and from the fine lattice optimum, for
    all departures and for those on which no route (lattice or refined, either start) reaches 90 % of a limit."""
    out = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
           r"Passage & Sails & $n$ & $n_p$ & \multicolumn{2}{c}{Lowered by [\%]} & \multicolumn{4}{c}{Refined from base minus from fine [\%]} & "
           r"Within \\",
           r" & & & & base & fine & mean & median & 5th & 95th & 0.5\% [\%] \\", r"\midrule"]
    blocks = {"all": [r"\multicolumn{11}{l}{\emph{All departures}} \\"],
              "calm": [r"\midrule", r"\multicolumn{11}{l}{\emph{Departures on which no route reaches 90\% of a limit}} \\"]}
    for route, wps in CASES:
        c = f"{route}_opt_{wps}"
        b, f = (json.load(open(f"{RUNS}/refine_year/{s}_{c}.json")) for s in ("base", "fine"))
        assert len(b) == len(f) == 366 and [x["date"] for x in b] == [x["date"] for x in f]
        for rows in (b, f):  # an accepted route over a limit at 0.01 h steps is not counted: the lattice route is kept
            for x in rows:
                if x["best"] and x["best"]["over_h_fine"] > 0:
                    x["refined"], x["kept_lattice"], x["best"] = x["lattice"], True, None
        lb, rb, lf, rf = (np.array([x[k] for x in rows]) for rows in (b, f) for k in ("lattice", "refined"))
        near = np.zeros(366)
        for rows, run in ((b, "year_voxel"), (f, "year_voxel_lanes")):
            mx = {r["departure_time_utc"][:10].replace("-", ""): max(float(r["max_wind_mps"]) / 20, float(r["max_hs_m"]) / 7)
                  for r in csv.DictReader(open(f"{RUNS}/{run}/{c}.csv"))}
            near = np.maximum(near, [max(mx[x["date"]], max(x["best"]["max_tws"] / 20, x["best"]["max_hs"] / 7) if x["best"] else 0)
                                     for x in rows])
        both = np.array([bool(x["best"]) and bool(y["best"]) for x, y in zip(b, f)])  # refined from both lattices
        for name, k in (("all", near > 0), ("calm", near < 0.9)):
            gap = 100 * (rb[k & both] / rf[k & both] - 1)
            kept = f"{sum(x['kept_lattice'] for x in b)}/{sum(x['kept_lattice'] for x in f)}" if name == "all" else \
                f"{sum(x['kept_lattice'] for x, y in zip(b, k) if y)}/{sum(x['kept_lattice'] for x, y in zip(f, k) if y)}"
            blocks[name].append(
                f"{NAME[route]} & {NAME[wps]} & {k.sum()} & {(k & both).sum()} & {100 * (1 - rb[k].mean() / lb[k].mean()):.2f} & "
                f"{100 * (1 - rf[k].mean() / lf[k].mean()):.2f} & ${100 * (rb[k & both].mean() / rf[k & both].mean() - 1):+.2f}$ & ${np.median(gap):+.2f}$ & "
                f"${np.percentile(gap, 5):+.2f}$ & ${np.percentile(gap, 95):+.2f}$ & {100 * np.mean(np.abs(gap) < 0.5):.0f} \\\\")
        for s, rows in (("base", b), ("fine", f)):
            print(f"   {route} {wps} from {s}: accepted {sum(bool(x['best']) for x in rows)}, kept {sum(x['kept_lattice'] for x in rows)} "
                  f"(start outside the barrier {sum(not x['feasible_start'] for x in rows)}), median {st.median(x['secs'] for x in rows):.1f} s")
    write("refinement", out + blocks["all"] + blocks["calm"] + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    lattices()
    speed()
    year()
    refine()
    refinement()
