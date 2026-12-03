"""Where the paper's scripts read and write. Each path can be set by an environment variable.

    SPLATTER_DATA        prepared weather and land data (default: data/ of this checkout), as for the package
    SPLATTER_PAPER_OUT   run outputs, and the tables and figures drawn from them (default: out/paper_runs/)
    NATURAL_EARTH        the Natural Earth 1:10m GeoJSON files (default: $SPLATTER_DATA/natural_earth/geojson/)
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("SPLATTER_DATA", os.path.join(ROOT, "data"))
OUT = os.environ.get("SPLATTER_PAPER_OUT", os.path.join(ROOT, "out", "paper_runs"))
NE = os.environ.get("NATURAL_EARTH", os.path.join(DATA, "natural_earth", "geojson"))
NE_FILES = ("ne_10m_land.geojson", "ne_10m_minor_islands.geojson")
TABLES = os.path.join(OUT, "tables")
FIGURES = os.path.join(OUT, "figures")
