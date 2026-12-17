#!/usr/bin/env bash
# Author: Ketney Otto
# Alternative operating calendars (model/config/calendars.yaml) under the reference structure M0 and under the structure M4
# (unrepresented load, collection attenuation and resource limits together). Paired with the structural experiment
# (struct_M0, struct_M4: K = 200, R = 10; same parameter draws, structural draws and seeds; only the calendar changes).
set -euo pipefail
cd "$(dirname "$0")/.."
# Interpreter: the one given by the environment variable PYTHON (run_all.py sets it to its own interpreter), otherwise `python` from the PATH.
PY="${PYTHON:-python}"
echo "Interpreter: $("$PY" --version 2>&1) ($(command -v "$PY"))"
K=200; R=10
for CAL in weekend_cellar compressed_week short_shifts; do
  for M in M0 M4; do
    "$PY" model/run_simulation.py --K $K --R $R --tag cal_${CAL}_$M --structure $M --calendar $CAL
  done
done
