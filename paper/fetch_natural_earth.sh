#!/bin/bash
# Natural Earth 1:10m land and minor islands, release 4.1.0 (public domain), as used by the preprint's runs.
set -e
D=${NATURAL_EARTH:-${SPLATTER_DATA:-$(dirname "$0")/../data}/natural_earth/geojson}
mkdir -p "$D"
for n in land minor_islands; do
  curl -fsSL -o "$D/ne_10m_$n.geojson" "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v4.1.0/geojson/ne_10m_$n.geojson"
done
ls -l "$D"
