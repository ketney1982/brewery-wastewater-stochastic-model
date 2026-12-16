#!/usr/bin/env bash
# Author: Ketney Otto
# Structural uncertainty (audit J.1): model family M0-M4 with paired designs (K = 200, R = 10; same
# parameter draws, structural draws and random streams in every structure).
set -euo pipefail
cd "$(dirname "$0")/.."
K=200; R=10
for M in M0 M1 M2 M3 M4; do
  python model/run_simulation.py --K $K --R $R --tag struct_$M --structure $M
done
