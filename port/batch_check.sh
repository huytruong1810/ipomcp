#!/bin/bash
# Runs `ipomcp batch` on rows of gate lists and compares them with the stored rows:  port/batch_check.sh GATE ... [--first N | --up-to S] [--threads N]
cd "$(dirname "$0")/.." || exit 1
. port/env.sh
$PORT_RUN $PORT_PYTHON port/batch_check.py "$@" --binary rust/target/release/ipomcp
