"""Reproduce the paper from saved measurements in a temporary run directory."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import paths

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
COAST = "ne_10m_land.geojson"
URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v4.1.0/geojson/" + COAST
COAST_HASH = "8e15ff65f9e9c63d27078f4b68ee10ec433ab32eaaee8e7bda578c0397b8d61e"


def verify(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"Checksum mismatch for {name}")


def coastline(out):
    source = Path(paths.NE) / COAST
    if not source.exists():
        source = out / "cache" / COAST
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Natural Earth 4.1.0 from {URL}", flush=True)
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            download = Path(tmp) / COAST
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "--max-time", "120", "-o", str(download), URL], check=True
            )
            verify(download.read_bytes(), COAST_HASH, COAST)
            download.replace(source)
    else:
        verify(source.read_bytes(), COAST_HASH, source)
    return source.resolve().parent


def reproduce(work, out, numbers_only):
    hashes = {}
    for line in (RESULTS / "checksums.txt").read_text().splitlines():
        digest, name = line.split("  ")
        hashes[name] = digest
    archive = RESULTS / "results.zip"
    verify(archive.read_bytes(), hashes.pop(archive.name), archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(work)
    for line in (work / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        verify((work / name).read_bytes(), digest, name)

    env = dict(os.environ, SPLATTER_PAPER_OUT=str(work), MPLBACKEND="Agg")

    def run(script, report):
        with (work / report).open("w") as log:
            subprocess.run([sys.executable, str(HERE / script)], env=env, stdout=log, check=True)

    run("verify_saved.py", "checks.txt")
    run("tables.py", "tables.txt")
    run("stats.py", "stats.txt")
    for name, digest in hashes.items():
        body = (work / name).read_bytes().split(b"\n", 1)[1]
        verify(body, digest, name)
    print("Verified saved measurements and five table bodies.", flush=True)
    outputs = ["checks.txt", "tables.txt", "stats.txt", *hashes]
    if not numbers_only:
        env["NATURAL_EARTH"] = str(coastline(out))
        subprocess.run([sys.executable, str(HERE / "figures.py")], env=env, check=True)
        outputs.extend(f"figures/{name}.pdf" for name in ("lattice", "slab", "speed", "refine", "arrival"))
    for name in outputs:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / name, out / name)
    print(f"Results written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers-only", action="store_true", help="skip plots and coastline download")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        reproduce(Path(tmp), Path(paths.ROOT) / "out/reproduced", args.numbers_only)
