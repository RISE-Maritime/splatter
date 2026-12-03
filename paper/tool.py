"""Run an unmodified v0.1.0 tool (scaling, lattice_check, arrival_curves, ...) with the paper's settings.

    python paper/tool.py soft|voxel <tool> [tool args]   # -> out/paper_runs/<tool>_<mode>/
The tool writes into out/ of this checkout as usual; its outputs are moved here afterwards.
"""
import os
import runpy
import shutil
import sys

import common

mode, tool, *args = sys.argv[1:]
common.use(mode)
src, dst = f"{common.V010}/out", f"{common.OUT}/{tool}_{mode}"
assert not os.path.exists(src), f"{src} exists; move it away first"
os.makedirs(src)  # not every tool creates it
sys.argv = [tool, *args]
try:
    runpy.run_path(f"{common.V010}/tools/{tool}.py", run_name="__main__")
finally:
    if os.path.exists(src):
        shutil.rmtree(f"{src}/instances", ignore_errors=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        shutil.rmtree(src)
