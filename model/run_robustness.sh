#!/usr/bin/env bash
# Author: Ketney Otto
# Structural robustness experiments (paired with the reference run ref100: same K, R, seeds and
# parameter draws; only the stated assumption changes).
set -euo pipefail
cd "$(dirname "$0")/.."
# Interpreter: the one given by the environment variable PYTHON (run_all.py sets it to its own interpreter), otherwise `python` from the PATH.
PY="${PYTHON:-python}"
echo "Interpreter: $("$PY" --version 2>&1) ($(command -v "$PY"))"
K=100; R=10
"$PY" model/run_simulation.py --K $K --R $R --tag ref100
"$PY" model/run_simulation.py --K $K --R $R --tag dt5  --dt 5
"$PY" model/run_simulation.py --K $K --R $R --tag dt30 --dt 30
"$PY" model/run_simulation.py --K $K --R $R --tag dt60 --dt 60
"$PY" model/run_simulation.py --K $K --R $R --tag durprop --duration_mode proportional
"$PY" model/run_simulation.py --K $K --R $R --tag beta05 --beta 0.5
"$PY" model/run_simulation.py --K $K --R $R --tag firstflush --mass_profile firstflush
"$PY" model/run_simulation.py --K $K --R $R --tag triangular --prior triangular
"$PY" model/run_simulation.py --K $K --R $R --tag comonotonic --dependence comonotonic_losses
"$PY" model/run_simulation.py --K $K --R $R --tag eq025 --eq_residence 0.25 --scenarios S0 S9 S11
"$PY" model/run_simulation.py --K $K --R $R --tag eq100 --eq_residence 1.0 --scenarios S0 S9 S11
