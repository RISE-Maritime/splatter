#!/usr/bin/env bash
set -eu
exec python "$(dirname "$0")/reproduce.py" "$@"
