#!/bin/bash
# Runs Python and the port on 20 rows per list (cheapest to dearest) and reports CPU time and peak memory of both:
#   port/speed.sh [GATE ...] [--rows N] [--jobs J] [--cap SECONDS] --out FILE.md      (FILE.tsv beside it holds every row)
cd "$(dirname "$0")/.." || exit 1
. port/env.sh
$PORT_RUN $PORT_PYTHON port/speed.py "$@" --binary rust/target/release/ipomcp
