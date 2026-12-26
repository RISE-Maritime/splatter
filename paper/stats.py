"""Numbers quoted in the text of the results and appendix that are not in a table. Prints; writes nothing.

    python paper/stats.py
"""
import csv
import json
import os
import statistics as st

import numpy as np

import paths

R = paths.OUT
J = lambda p: json.load(open(f"{R}/{p}"))
rng = lambda v, f=".2f": f"{min(v):{f}} to {max(v):{f}}"
CASES = [(r, w) for r in ("atl", "pac") for w in ("nosails", "sails")]


def bench():
    soft = J("bench_soft.json")
    vox = J("bench_voxel_atl.json") + J("bench_voxel_pac.json")
    print("== benchmark instances")
    for name, b in (("sampled", soft), ("along track", vox)):
        print(f" {name}: n {len(b)}, gpu deterministic {sum(x['gpu_deterministic'] for x in b)}, "
              f"dp16 bits {sum(x['dp_16_bit_identical'] for x in b)}, dp16 path {sum(x['dp_16_same_path'] for x in b)}")
        for route in ("atl", "pac"):
            x = [y for y in b if y["route"] == route]
            print(f"  {route}: gpu {rng([y['gpu_s'] for y in x])} s, dp16/gpu {rng([y['dp_16_s'] / y['gpu_s'] for y in x], '.1f')}")
        print(f"  all: dp16/gpu {rng([y['dp_16_s'] / y['gpu_s'] for y in b], '.1f')}")
        d1 = [y for y in b if y.get("dp_1_s")]
        print(f"  dp1 on {len(d1)}: dp1/gpu {[round(y['dp_1_s'] / y['gpu_s'], 1) for y in d1]}, bits {[y['dp_1_bit_identical'] for y in d1]}, "
              f"path {[y['dp_1_same_path'] for y in d1]}" + (f", dp1/dijkstra {[round(y['dp_1_s'] / y['dijkstra_s'], 2) for y in d1]}" if name == "sampled" else ""))
    print(f" dijkstra: bits {sum(x['dijkstra_bit_identical'] for x in soft)}, path {sum(x['dijkstra_same_path'] for x in soft)}, "
          f"ratio to gpu {rng([x['dijkstra_s'] / x['gpu_s'] for x in soft], '.0f')}")
    print(f" arcs evaluated by slab DP / arcs: {rng([100 * x['dp_16_counters']['edge_evals'] / x['time_expanded_edges'] for x in soft + vox], '.0f')} % "
          f"(sampled {rng([100 * x['dp_16_counters']['edge_evals'] / x['time_expanded_edges'] for x in soft], '.0f')})")
    print(f" dijkstra evals / slab evals: {rng([100 * x['dijkstra_counters']['edge_evals'] / x['dp_16_counters']['edge_evals'] for x in soft], '.0f')} %")
    d = J("bench_voxel_pac_dp1.json")
    p = [x for x in vox if x["route"] == "pac" and x["date"] == "2024-01-15" and x["wps"] == 1][0]
    print(f" pac dp1 standalone: {d['secs']:.0f} s, cost bits equal {d['cost_bits'] == p['gpu_cost_bits']}")
    # the year runs reproduce the benchmark costs
    n = ok = 0
    for mode, b in (("soft", soft), ("voxel", vox)):
        for x in b:
            t = J(f"year_{mode}/timing_{x['route']}.json")
            day = (np.datetime64(x["date"]) - np.datetime64("2024-01-01")).astype(int)
            case = f"{x['route']}_opt_{'sails' if x['wps'] else 'nosails'}"
            y = [z for z in t if z["case"] == case and z["day"] == day][0]
            n += 1
            ok += np.float32(y["solver_mwh"]) == np.float32(x["gpu_cost"] / 1000)
    print(f" year runs reproduce the benchmark cost: {ok}/{n}")
    print(" block sizes:", J("lattice_sizes.json")["block_sizes"])


def year():
    print("== year")
    for mode in ("soft", "voxel", "voxel_lanes"):
        for route in ("atl", "pac"):
            t = [x for x in J(f"year_{mode}/timing_{route}.json") if "_opt_" in x["case"]]
            prep = {x["day"]: x["prep_s"] for x in t}
            print(f" {mode} {route}: gpu median {st.median(x['gpu_s'] for x in t):.2f} s, prep median {st.median(prep.values()):.2f} s, "
                  f"fallbacks {sum(bool(x['fallback']) for x in t)}")
    E = lambda mode, route, kind, w: np.array([float(r["energy_mwh"]) for r in csv.DictReader(open(f"{R}/year_{mode}/{route}_{kind}_{w}.csv"))])
    for route, w in CASES:
        t = {x["day"]: x["solver_mwh"] for x in J(f"year_soft/timing_{route}.json") if x["case"] == f"{route}_opt_{w}"}
        plan = np.array([t[d] for d in range(366)])
        es, ev, ef = E("soft", route, "opt", w), E("voxel", route, "opt", w), E("voxel_lanes", route, "opt", w)
        d = es - plan
        print(f" {route} {w}: evaluated - planned (sampled): {100 * d.mean() / es.mean():.2f} % of mean, single {d.min():+.2f} to {d.max():+.2f} MWh; "
              f"along track vs sampled: {100 * (ev.mean() / es.mean() - 1):+.2f} %, largest single {np.max(ev - es):.1f} MWh, smallest {np.min(ev - es):+.2f}; "
              f"fine vs base: mean {100 * (ef.mean() / ev.mean() - 1):+.2f} %, median {100 * np.median(ef / ev - 1):+.2f} %, worse on {(ef > ev).sum()}, "
              f"largest rel {100 * (ef / ev - 1).min():+.1f} % ({ev[np.argmin(ef / ev)]:.1f} -> {ef[np.argmin(ef / ev)]:.1f} MWh, day {np.argmin(ef / ev)})")
        for mode in ("voxel", "voxel_lanes"):
            v = J(f"year_{mode}/violations_{route}_opt_{w}.json")
            print(f"    {mode}: evaluator hours over, max {max(v)}")
    for mode in ("voxel", "voxel_lanes"):
        for route in ("atl", "pac"):
            s = J(f"year_{mode}/solver_violation_{route}.json")
            print(f" {mode} {route} solver violation:", str(s)[:90] if not isinstance(s, list) else (len(s), "max", np.max(np.array(s, float))))
    ef, ev = E("voxel_lanes", "atl", "opt", "sails"), E("voxel", "atl", "opt", "sails")
    o = np.argsort(ef / ev)[:5]
    print(" atl sails, largest fine gains (day index, %):", [(int(i), round(100 * (ef[i] / ev[i] - 1), 2)) for i in o])


def scaling():
    print("== scaling")
    s = J("scaling_soft/scaling.json")
    u = {x["time_expanded_edges"]: x for x in s}
    a = np.array(sorted(u)) / 1e9
    t = np.array([u[k]["gpu_s"] for k in sorted(u)])
    k, m = np.polyfit(a, t, 1)
    print(f" {len(s)} rows, {len(u)} distinct lattices; arcs {a.min():.2f} to {a.max():.1f} e9; gpu {t.min():.3f} to {t.max():.2f} s; "
          f"fit {k:.3f} s per 1e9 arcs + {m:.3f} s, r {np.corrcoef(a, t)[0, 1]:.4f}")
    print(f" dp16/gpu {rng([x['dp_16_s'] / x['gpu_s'] for x in s], '.0f')}; dijkstra/gpu {rng([x['dijkstra_s'] / x['gpu_s'] for x in s], '.0f')}; "
          f"bits dp16 {sum(x['dp_16_bit_identical'] for x in s)}, dijkstra {sum(x['dijkstra_bit_identical'] for x in s)}, det {sum(x['gpu_deterministic'] for x in s)}")
    print(" time-slot series dijkstra/gpu:", [(x["label"], round(x["dijkstra_s"] / x["gpu_s"])) for x in s if x["series"] == "time slot"])


def arrival():
    print("== arrival")
    arr = f"{R}/arrival_curves_soft/arrival"
    s = json.load(open(f"{arr}/summary.json"))
    for key, v in s.items():
        if not isinstance(v, dict):
            print(" ", key, str(v)[:200])
            continue
        print(" ", key, {k: (x if not isinstance(x, (list, dict)) else f"<{type(x).__name__} {len(x)}>") for k, x in v.items()})
        route, wps = key.split("_wps")
        e = np.load(f"{arr}/curves_{key}.npy").astype(np.float64)
        x = np.array(v["offsets_h"])
        i0, k = int(np.argmin(np.abs(x))), int(round(1 / (x[1] - x[0])))
        slope = (e[:, i0 - k] - e[:, i0 + k]) / (x[i0 + k] - x[i0 - k])
        i24 = int(np.argmin(np.abs(x - 24)))
        up = np.diff(e, axis=1)
        print(f"    slots {len(x)}, 24 h later: median {100 * np.median(1 - e[:, i24] / e[:, i0]):.1f} %; slope median {np.median(slope):.2f}, "
              f"p5 {np.percentile(slope, 5):.2f}, p95 {np.percentile(slope, 95):.2f} MWh/h; non-monotone on {(up.max(axis=1) > 0).sum()} departures, largest rise {up.max():.2f} MWh")


def _track(run, case, day):
    r = list(csv.DictReader(open(f"{R}/{run}/tracks/{case}/{day}.csv")))
    return np.array([float(x["lat_deg"]) for x in r]), np.array([float(x["lon_deg"]) for x in r])


def _sep(a, b):
    """Largest distance [nm] from a waypoint of either route to the other polyline (local flat earth)."""
    def one(p, q):
        (la, lo), (lb, lob) = p, q
        lo, lob = np.unwrap(np.radians(lo)), np.unwrap(np.radians(lob))
        lob = lob + 2 * np.pi * np.round((lo.mean() - lob.mean()) / (2 * np.pi))
        c = np.cos(np.radians(la))[:, None]
        px, py = np.degrees(lo)[:, None] * 60 * c, la[:, None] * 60
        ax, ay, bx, by = np.degrees(lob)[None, :-1] * 60 * c, lb[None, :-1] * 60, np.degrees(lob)[None, 1:] * 60 * c, lb[None, 1:] * 60
        dx, dy = bx - ax, by - ay
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-12), 0, 1)
        return np.hypot(px - ax - t * dx, py - ay - t * dy).min(axis=1).max()
    return max(one(a, b), one(b, a))


def refinement():
    """Appendix A: the split by distance to the limits, and how far apart the two refined routes are."""
    print("== refinement")
    for route, w in CASES:
        c = f"{route}_opt_{w}"
        b, f = J(f"refine_year/base_{c}.json"), J(f"refine_year/fine_{c}.json")
        over = [sum(1 for x in rows if x["best"] and x["best"]["over_h_fine"] > 0) for rows in (b, f)]
        mxo = max([x["best"]["over_h_fine"] for rows in (b, f) for x in rows if x["best"]] + [0])
        raw = [100 * (1 - sum(x["refined"] for x in rows) / sum(x["lattice"] for x in rows)) for rows in (b, f)]
        for rows in (b, f):  # as in tables.py: an accepted route over a limit at 0.01 h steps is not counted
            for x in rows:
                if x["best"] and x["best"]["over_h_fine"] > 0:
                    x["refined"], x["kept_lattice"], x["best"] = x["lattice"], True, None
        print(f" {c}: over a limit at 0.01 h (base, fine) {over}, max {mxo:.2f} h; lowered before dropping them {raw[0]:.2f} / {raw[1]:.2f} %; "
              f"kept after {[sum(x['kept_lattice'] for x in rows) for rows in (b, f)]}")
        mx = {s: {r["departure_time_utc"][:10].replace("-", ""): (float(r["max_wind_mps"]), float(r["max_hs_m"]))
                  for r in csv.DictReader(open(f"{R}/{run}/{c}.csv"))} for s, run in (("base", "year_voxel"), ("fine", "year_voxel_lanes"))}
        frac = lambda x, s: max(max(mx[s][x["date"]][0], x["best"]["max_tws"] if x["best"] else 0) / 20, max(mx[s][x["date"]][1], x["best"]["max_hs"] if x["best"] else 0) / 7)
        lb, rb, lf, rf = (np.array([x[k] for x in rows]) for rows in (b, f) for k in ("lattice", "refined"))
        m = np.array([max(frac(x, "base"), frac(y, "fine")) for x, y in zip(b, f)])
        for name, k in (("all", m > 0), ("below 90 % of the limits", m < 0.9), ("at 97 % or more", m >= 0.97)):
            kb = k & np.array([bool(x["best"]) and bool(y["best"]) for x, y in zip(b, f)])  # refined from both, as tables.py
            print(f" {c} {name}: n {k.sum()}, lowered base {100 * (1 - rb[k].mean() / lb[k].mean()):.2f} %, fine {100 * (1 - rf[k].mean() / lf[k].mean()):.2f} %, "
                  f"refined base against fine (n {kb.sum()}) {100 * (rb[kb].mean() / rf[kb].mean() - 1):+.2f} %, fine lattice against base lattice {100 * (lf[k].mean() / lb[k].mean() - 1):+.2f} %")
        gap = np.abs(rb / rf - 1)
        ok = [i for i in range(366) if b[i]["best"] and f[i]["best"]]
        # The compact evidence set stores the two per-voyage distances.
        distances = os.path.join(R, "separation.csv")
        if os.path.isfile(distances):
            with open(distances) as fh:
                pairs = [row for row in csv.DictReader(fh) if row["case"] == c]
            assert [r["date"] for r in pairs] == [b[i]["date"] for i in ok]
            sr = np.array([float(r["refined_nm"]) for r in pairs])
            sl = np.array([float(r["lattice_nm"]) for r in pairs])
        else:
            sr = np.array([_sep((np.array(b[i]["best"]["lat"]), np.array(b[i]["best"]["lon"])), (np.array(f[i]["best"]["lat"]), np.array(f[i]["best"]["lon"]))) for i in ok])
            sl = np.array([_sep(_track("year_voxel", c, b[i]["date"]), _track("year_voxel_lanes", c, b[i]["date"])) for i in ok])
        a = gap[ok] < 0.005
        print(f"   largest separation of the two refined routes [nm]: median {np.median(sr):.1f} (lattice routes {np.median(sl):.1f}); where the energies agree within 0.5 % "
              f"(n {a.sum()}): median {np.median(sr[a]):.1f}, 90th pct {np.percentile(sr[a], 90):.0f}, over 10 nm on {100 * np.mean(sr[a] > 10):.0f} % (lattice median {np.median(sl[a]):.1f})")



def convergence():
    """Appendix: more Newton steps per barrier level on the 12 departures of the 15th of each month (refine.py mid with
    REFINE_ITERS = 640 on the Pacific with sails, 160 in all cases) against the 40 steps of the runs."""
    print("refinement steps (12 departures):")
    mean = lambda d, s, c: np.mean([r["refined"] for r in J(f"{d}/{s}_{c}.json")])
    c = "pac_opt_sails"
    low = [100 * (1 - mean("refine_mid_it640", s, c) / mean("refine_mid", s, c)) for s in ("base", "fine")]
    gap = [100 * (mean(d, "base", c) / mean(d, "fine", c) - 1) for d in ("refine_mid", "refine_mid_it640")]
    print(f" {c}, 640 steps: mean refined energy lowered by a further {rng(low)} % (the two starts); "
          f"refined from base against from fine {gap[0]:.2f} % -> {gap[1]:.2f} %")
    ch = [100 * (mean("refine_mid_it160", s, c) / mean("refine_mid", s, c) - 1)
          for c in ("atl_opt_nosails", "atl_opt_sails", "pac_opt_nosails") for s in ("base", "fine")]
    print(f" other three cases, 160 steps: change of the mean refined energy at most {max(map(abs, ch)):.2f} %")


if __name__ == "__main__":
    bench()
    year()
    scaling()
    arrival()
    refinement()
    convergence()
