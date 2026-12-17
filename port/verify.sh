#!/bin/bash
# Runs the port on stored decisions and compares every field, bit for bit:
#   port/verify.sh GATE [GATE ...] [--first N | --up-to SECONDS] [--jobs J]      GATE as in port/golden/data/gates, e.g. intmcp_uav
cd "$(dirname "$0")/.." || exit 1
. port/env.sh
[ -d port/golden/data/gates ] || $PORT_RUN $PORT_PYTHON port/golden/make_gates.py || exit 1
$PORT_RUN $PORT_PYTHON port/verify.py "$@" --binary rust/target/release/ipomcp
