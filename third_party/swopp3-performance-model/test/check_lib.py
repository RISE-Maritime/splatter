#!/usr/bin/env python
"""Release verification: load the shared library (.so/.dll) via ctypes and assert
golden values. Cross-platform (no C compiler needed). Exits non-zero on mismatch.

Usage: python test/check_lib.py <directory containing the .so/.dll>
"""

import ctypes
import glob
import os
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "."
libs = glob.glob(os.path.join(d, "*.so")) + glob.glob(os.path.join(d, "*.dll"))
assert libs, f"no shared library (.so/.dll) found in {d!r}"
libpath = os.path.abspath(libs[0])
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(os.path.dirname(libpath))
lib = ctypes.CDLL(libpath)
print("loaded:", os.path.basename(libpath))

D = ctypes.c_double
P = ctypes.POINTER(D)
for nm in ("predict_with_wps", "predict_no_wps"):
    f = getattr(lib, "swopp3_performance_model_" + nm)
    f.restype, f.argtypes = D, [D] * 5
for nm in ("predict_with_wps_batch", "predict_no_wps_batch"):
    f = getattr(lib, "swopp3_performance_model_" + nm)
    f.restype, f.argtypes = None, [P] * 5 + [P, ctypes.c_size_t]

W = lib.swopp3_performance_model_predict_with_wps
N = lib.swopp3_performance_model_predict_no_wps

ok = True


def chk(name, got, exp, tol=1e-6):
    global ok
    good = abs(got - exp) < tol
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name} = {got:.6f} (golden {exp:.6f})")


def batch(nm):
    arr = lambda xs: (D * 2)(*xs)
    out = (D * 2)()
    getattr(lib, "swopp3_performance_model_" + nm)(
        arr([12, 10]), arr([60, 50]), arr([2, 2]), arr([45, 90]), arr([8, 5.144]), out, 2)
    return list(out)


chk("with_wps", W(12, 60, 2, 45, 8), 2329.128382522680)
chk("no_wps", N(12, 60, 2, 45, 8), 3292.232247208213)
bw, bn = batch("predict_with_wps_batch"), batch("predict_no_wps_batch")
chk("batch with_wps[1]", bw[1], 511.122048915490)
chk("batch no_wps[1]", bn[1], 858.622917938654)
chk("batch == scalar", bw[0], W(12, 60, 2, 45, 8), 1e-9)

print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
