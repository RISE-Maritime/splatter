"""Verify the archived measurements after extraction by reproduce.py."""

import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import median

import numpy as np

import paths

ROOT = Path(paths.OUT)


def rows(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def benchmark():
    sampled = load("bench_soft")
    voxel = load("bench_voxel_atl") + load("bench_voxel_pac")
    assert len(sampled) == len(voxel) == 12
    key = lambda x: (x["route"], x["date"], x["wps"])
    assert len(set(map(key, sampled)) & set(map(key, voxel))) == 12
    for x in sampled + voxel:
        assert len(x["gpu_s_all"]) == 5 and median(x["gpu_s_all"]) == x["gpu_s"]
        assert x["gpu_deterministic"]
        assert np.float32(x["gpu_cost"]).view(np.uint32) == x["gpu_cost_bits"]
        for k in ("dp_16", "dijkstra", "dp_1"):
            if k == "dp_16" or (k == "dijkstra" and x["mode"] == "soft") or k + "_s" in x:
                assert x[k + "_bit_identical"] and x[k + "_same_path"], key(x)
    assert sum("dp_1_s" in x for x in sampled + voxel) == 3
    solo = load("bench_voxel_pac_dp1")
    pac = next(x for x in voxel if key(x) == ("pac", "2024-01-15", 1))
    assert solo["cost_bits"] == pac["gpu_cost_bits"]
    for rows in (sampled, voxel):
        ratios = [x["dp_16_s"] / x["gpu_s"] for x in rows]
        print(rows[0]["mode"], "CPU16/GPU range", min(ratios), max(ratios))
    widths = load("slab_width")
    for route in ("atl", "pac"):
        w = {r["width"]: r for r in widths if r["route"] == route}
        assert set(w) == {1, 2, 4, 8}
        for r in w.values():
            assert median(r["gpu_s_all"]) == r["gpu_s"] and len(r["gpu_s_all"]) == 5
            assert r["cost_bits"] == w[8]["cost_bits"] and r["same_route"]
        print(route, "width 1 / width 8", w[1]["gpu_s"] / w[8]["gpu_s"])


def annual():
    for run in ("year_soft", "year_voxel", "year_voxel_lanes"):
        seconds = []
        for route in ("atl", "pac"):
            t = load(f"{run}/timing_{route}")
            assert len(t) == 732 and not any(x["fallback"] for x in t)
            assert {(x["case"], x["day"]) for x in t} == {
                (f"{route}_opt_{s}", d) for s in ("sails", "nosails") for d in range(366)
            }
            if run != "year_soft":
                assert load(f"{run}/solver_violation_{route}") == [0] * 732
            seconds += [x["gpu_s"] for x in t]
            print(run, route, "median s", median(seconds[-732:]))
        print(run, "total min", sum(seconds) / 60)
    steps = load("lattice_fine_steps")
    assert len(steps) == 8 and all(x["over"] == 0 for x in steps.values())
    kept = dropped = 0
    for start in ("base", "fine"):
        for case in (
            "atl_opt_sails",
            "atl_opt_nosails",
            "pac_opt_sails",
            "pac_opt_nosails",
        ):
            rows = load(f"refine_year/{start}_{case}")
            assert len({x["date"] for x in rows}) == len(rows) == 366
            kept += sum(x["kept_lattice"] for x in rows)
            dropped += sum(x["best"]["over_h_fine"] > 0 for x in rows if x["best"])
    assert (kept, dropped) == (10, 62)
    print("Original paths retained before and after finer check", kept, kept + dropped)


def arrivals():
    root = "arrival_curves_soft/arrival"
    summary = load(root + "/summary")
    assert len(summary) == 4
    for name, run in summary.items():
        costs = np.load(ROOT / root / f"curves_{name}.npy")
        assert costs.shape == (366, 385) and np.isfinite(costs).all()
        assert run["days"] == list(range(366))
        assert np.array_equal(run["offsets_h"], np.arange(-192, 193) / 4)
        checks = run["checks"]
        assert len({(x["day"], x["offset_h"]) for x in checks}) == len(checks) == 20
        for x in checks:
            assert x["same_path"] and x["curve"] == x["separate"]
            assert costs[x["day"], 192 + int(4 * x["offset_h"])] == np.float32(x["curve"] / 1000)
        ratios = np.divide(run["curve_s"], run["single_s"])
        delta = np.diff(costs, axis=1)
        gaps = [
            costs[i, 192 + 4 * int(h)] - v["energy_mwh"]
            for i, row in enumerate(run["evals"])
            for h, v in row.items()
        ]
        assert len(gaps) == 366 * 5
        print(
            name,
            "median time ratio",
            median(ratios),
            "days with rises",
            (delta.max(1) > 0).sum(),
            "max absolute cost vs evaluator gap at five offsets (MWh)",
            max(map(abs, gaps)),
        )


def check():
    d = load("bench_voxel_pac_dp1")
    nodes = rows("dp1_nodes.csv")
    track = rows("year_voxel/tracks/pac_opt_sails/20240115.csv")
    t0 = datetime.fromisoformat(track[0]["time_utc"])
    for v, t, pt, obs in zip(d["path_v"], d["path_t"], nodes, track, strict=True):
        assert v == int(pt["node"])
        assert abs(float(pt["lat_deg"]) - float(obs["lat_deg"])) < 1e-5
        assert abs((float(pt["lon_deg"]) - float(obs["lon_deg"]) + 180) % 360 - 180) < 1e-5
        assert (datetime.fromisoformat(obs["time_utc"]) - t0).total_seconds() == t * 900
    assert load("lattice_sizes")["block_sizes"]["identical"]
    scale = load("scaling_soft/scaling")
    assert len({x["time_expanded_edges"] for x in scale}) == 12
    assert all(x["dp_16_bit_identical"] and x["dijkstra_bit_identical"] for x in scale)
    land = load("land_audit")
    assert sum(x["tracks"] for x in land.values()) == 4392 and not any(x["on_land"] for x in land.values())
    samples = rows("samples_atl.csv") + rows("samples_pac.csv")
    assert len({(x["case"], x["day"]) for x in samples}) == 1464
    assert sum(int(x["samples"]) for x in samples) == 366000
    assert all(int(x["wind_hits"]) == int(x["wave_hits"]) == 0 for x in samples)
    for route in ("atl", "pac"):
        times = {r["width"]: r for r in load("slab_width") if r["route"] == route}
        ms = 1000 * (times[1]["gpu_s"] - times[8]["gpu_s"]) / (times[1]["launches"] - times[8]["launches"])
        assert round(ms, 1) == {"atl": 1.0, "pac": 1.7}[route]
    failed = []
    rejected = []
    over = []
    for path in sorted((ROOT / "refine_year").glob("*.json")):
        for record in json.loads(path.read_text()):
            if not record["feasible_start"]:
                failed.append((path.stem, record["date"]))
            elif record["kept_lattice"]:
                assert len(record["stages"]) == 5
                rejected.append(
                    (all(s["land"] for s in record["stages"]), all(s["over_h"] > 0 for s in record["stages"]))
                )
            elif record["best"]["over_h_fine"] > 0:
                over.append((path.stem, record["best"]["over_h_fine"]))
    assert len(failed) == 7 and sorted(rejected) == [(False, True)] * 2 + [(True, False)]
    assert len(over) == 62 and all("nosails" in name for name, _ in over)
    assert sum("pac" in name for name, _ in over) == 60 and round(max(h for _, h in over), 2) == 0.06
    assert len(rows("separation.csv")) == 1412
    changes = []
    for route in ("atl", "pac"):
        times = [
            {(x["case"], x["day"]): x["solver_mwh"] for x in load(f"year_{run}/timing_{route}")}
            for run in ("soft", "voxel")
        ]
        savings = []
        for run in ("voxel", "voxel_lanes"):
            energies = []
            for sails in ("nosails", "sails"):
                case = f"{route}_opt_{sails}"
                if run == "voxel":
                    changes.extend(
                        times[1][case, i] - times[0][case, i]
                        for i, v in enumerate(load(f"year_soft/violations_{case}"))
                        if v == 0
                    )
                data = rows(f"year_{run}/{case}.csv")
                assert len(data) == 366
                energies.append(np.mean([float(r["energy_mwh"]) for r in data]))
            savings.append(energies[0] - energies[1])
        print(route, "mean savings (MWh)", *savings)
        if route == "pac":
            assert np.round(savings, 1).tolist() == [136.3, 136.0]
    assert (len(changes), sum(d > 0 for d in changes), round(max(changes), 1)) == (1075, 112, 2.7)
    print(
        "Planned cost increases", sum(d > 0 for d in changes), "of", len(changes), "maximum MWh", max(changes)
    )
    print("Standalone CPU route, block sizes, scaling, land, samples and planned cost checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    benchmark()
    annual()
    arrivals()
    check()
