#!/usr/bin/env bash
# Author: Ketney Otto
# Structural robustness experiments (paired with the reference run ref100: same K, R, seeds and
# parameter draws; only the stated assumption changes).
set -euo pipefail
cd "$(dirname "$0")/.."
K=100; R=10
python model/run_simulation.py --K $K --R $R --tag ref100
python model/run_simulation.py --K $K --R $R --tag dt5  --dt 5
python model/run_simulation.py --K $K --R $R --tag dt30 --dt 30
python model/run_simulation.py --K $K --R $R --tag dt60 --dt 60
python model/run_simulation.py --K $K --R $R --tag durprop --duration_mode proportional
python model/run_simulation.py --K $K --R $R --tag beta05 --beta 0.5
python model/run_simulation.py --K $K --R $R --tag firstflush --mass_profile firstflush
python model/run_simulation.py --K $K --R $R --tag triangular --prior triangular
python model/run_simulation.py --K $K --R $R --tag comonotonic --dependence comonotonic_losses
python model/run_simulation.py --K $K --R $R --tag eq025 --eq_residence 0.25 --scenarios S0 S9 S11
python model/run_simulation.py --K $K --R $R --tag eq100 --eq_residence 1.0 --scenarios S0 S9 S11
