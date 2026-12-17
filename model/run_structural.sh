#!/usr/bin/env bash
# Author: Ketney Otto
# Structural uncertainty (audit J.1): model family M0-M4 with paired designs (K = 200, R = 10; same
# parameter draws, structural draws and random streams in every structure).
set -euo pipefail
cd "$(dirname "$0")/.."
# Interpreter: the one given by the environment variable PYTHON (run_all.py sets it to its own interpreter), otherwise `python` from the PATH.
PY="${PYTHON:-python}"
echo "Interpreter: $("$PY" --version 2>&1) ($(command -v "$PY"))"
K=200; R=10
for M in M0 M1 M2 M3 M4; do
  "$PY" model/run_simulation.py --K $K --R $R --tag struct_$M --structure $M
done
# Variants of M1 and M4 in which the unrepresented sources also carry water (stream concentration 5, 10 or 20 g/L);
# same draws and random streams as struct_M1 / struct_M4.
for C in 5 10 20; do
  "$PY" model/run_simulation.py --K $K --R $R --tag m1v$C --structure M1 --extra_conc $C
  "$PY" model/run_simulation.py --K $K --R $R --tag m4v$C --structure M4 --extra_conc $C
done
# Common absolute threshold: the nominal design load of M0 (primary) and of M4 (secondary) defines the fixed threshold of
# family C for every structure (paired draws and random streams as above; tank volumes remain those of each structure).
for T in M0 M4; do
  for M in M0 M1 M2 M3 M4; do
    [ "$M" = "$T" ] && continue
    "$PY" model/run_simulation.py --K $K --R $R --tag thr${T}_$M --structure $M --threshold_structure $T
  done
done
