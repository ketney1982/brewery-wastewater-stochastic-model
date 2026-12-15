"""Reproduce the full study (tests -> main Monte Carlo -> robustness -> attribution -> sensitivity ->
benchmark -> statistics). Approximate cost on 2 CPU cores:
main MC ~45 min, structural family ~20 min, robustness ~15 min, sensitivity ~10 min, other steps < 5 min.
Usage: python model/run_all.py [--quick]   (--quick: K=20, R=5 smoke reproduction)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    py = sys.executable
    run([py, "-m", "pytest", "-q", "model/tests"])
    if a.quick:
        run([py, "model/run_simulation.py", "--K", "20", "--R", "5", "--tag", "quick"])
        print("quick reproduction finished (statistics use tag 'main' and are not regenerated)")
        sys.exit(0)
    run([py, "model/run_simulation.py", "--K", "1000", "--R", "20", "--tag", "main"])
    run(["bash", "model/run_structural.sh"])
    run(["bash", "model/run_robustness.sh"])
    run([py, "model/run_attribution.py"])
    run([py, "model/run_sensitivity.py"])
    run([py, "model/run_benchmark.py"])
    run([py, "model/analyze_results.py"])
    run([py, "model/analyze_robustness.py"])
    run([py, "model/analyze_structural.py"])
