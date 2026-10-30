"""Numbers behind docs/arrival_curves.png (out/arrival from tools/arrival_curves.py).

    python3 tools/arrival_stats.py      # -> out/arrival/stats.json
"""
import os
import json
from datetime import date, timedelta

import numpy as np

O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out/arrival")


def main():
    s = json.load(open(f"{O}/summary.json"))
    stats = {}
    for key, v in s.items():
        c = np.load(f"{O}/curves_{key}.npy").astype(np.float64)
        x = np.array(v["offsets_h"])
        at = lambda h: c[:, int(np.argmin(np.abs(x - h)))]  # noqa: E731
        e0 = at(0)
        slope = (at(1) - at(-1)) / 2  # MWh per hour of later arrival, at the nominal time
        # some later arrival >0.5 MWh dearer than an earlier one in the window (the curve is not monotone)
        later_costs_more = (c - np.minimum.accumulate(c, axis=1)) > 0.5
        win = (np.abs(x) <= 24)
        best = x[win][np.argmin(c[:, win], axis=1)]
        months = np.array([(date(2024, 1, 1) + timedelta(days=d)).month for d in v["days"]])
        ev = v["evals"]
        ev_d24 = [e["24"]["energy_mwh"] - e["0"]["energy_mwh"] for e in ev if "24" in e and "0" in e]
        stats[key] = dict(
            n=len(e0), e0_mean=e0.mean(),
            late12_mean=(at(12) - e0).mean(), late24_mean=(at(24) - e0).mean(),
            early12_mean=(at(-12) - e0).mean(), early24_mean=(at(-24) - e0).mean(),
            late24_eval_mean=float(np.mean(ev_d24)),
            slope_median=float(np.median(slope)), slope_p10=float(np.percentile(slope, 10)),
            slope_p90=float(np.percentile(slope, 90)),
            slope_by_month=[float(np.median(slope[months == m])) for m in range(1, 13)],
            share_later_costs_more=float(later_costs_more.any(axis=1).mean()),
            share_best_in_24h_window_not_latest=float((best < 24).mean()),
            curve_s=float(np.mean(v["curve_s"])), single_s=float(np.mean(v["single_s"])),
            slots=len(x), checks=len(v["checks"]), bit_identical=v["all_bit_identical"], same_path=v["all_same_path"])
        r = stats[key]
        print(f"{key}: E(T0) {r['e0_mean']:.1f} MWh; +12 h {r['late12_mean']:+.1f}, +24 h {r['late24_mean']:+.1f} "
              f"(evaluated {r['late24_eval_mean']:+.1f}), -12 h {r['early12_mean']:+.1f}, -24 h {r['early24_mean']:+.1f}; "
              f"slope median {r['slope_median']:.2f} MWh/h (p10 {r['slope_p10']:.2f}, p90 {r['slope_p90']:.2f}); "
              f"later dearer somewhere {100 * r['share_later_costs_more']:.0f}%, best in ±24 h not the latest "
              f"{100 * r['share_best_in_24h_window_not_latest']:.0f}%; curve {r['curve_s']:.3f} s vs single "
              f"{r['single_s']:.3f} s for {r['slots']} slots; checks {r['checks']} bit {r['bit_identical']} "
              f"path {r['same_path']}")
    json.dump(stats, open(f"{O}/stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
