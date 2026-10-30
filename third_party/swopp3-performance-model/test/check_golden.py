#!/usr/bin/env python
"""Release verification: assert the installed wheel reproduces the golden values.

Exits non-zero on any mismatch. Used by the release workflow to verify every
published wheel; also runnable locally after installing a wheel.
"""

import importlib.metadata as md
import sys

import numpy as np

import swopp3_performance_model as m

TOL = 1e-6
GOLDEN = [
    ("with_wps", m.predict_with_wps, (12.0, 60.0, 2.0, 45.0, 8.0), 2329.128382522680),
    ("with_wps", m.predict_with_wps, (10.0, 50.0, 2.0, 90.0, 5.144), 511.122048915490),
    ("no_wps", m.predict_no_wps, (12.0, 60.0, 2.0, 45.0, 8.0), 3292.232247208213),
    ("no_wps", m.predict_no_wps, (10.0, 50.0, 2.0, 90.0, 5.144), 858.622917938654),
]

ok = True
print("version:", md.version("swopp3_performance_model"))
for name, fn, args, exp in GOLDEN:
    got = fn(*args)
    good = abs(got - exp) < TOL
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name}{args} = {got:.6f} (golden {exp:.6f})")

rng = np.random.default_rng(0)
n = 20000
a = [rng.uniform(0, 25, n), rng.uniform(0, 360, n), rng.uniform(0, 8, n),
     rng.uniform(0, 360, n), rng.uniform(0.5, 12, n)]
for wps, bf, sf in [(True, m.predict_with_wps_batch, m.predict_with_wps),
                    (False, m.predict_no_wps_batch, m.predict_no_wps)]:
    b = bf(*a)
    s = np.array([sf(a[0][i], a[1][i], a[2][i], a[3][i], a[4][i]) for i in range(1000)])
    err = float(np.max(np.abs(b[:1000] - s)))
    good = err < 1e-9
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} batch vs scalar (wps={wps}) max err {err:.1e}")

print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
