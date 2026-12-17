#!/bin/bash
# Plays short episodes with the Python driver and with the port and compares every step:
#   port/episodes.sh [uav wumpus3 tiger-joint rc-cap3 pe] [--steps T] [--episodes N]
cd "$(dirname "$0")/.." || exit 1
. port/env.sh
$PORT_RUN $PORT_PYTHON port/episodes.py "$@"
