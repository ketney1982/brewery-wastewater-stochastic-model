# Author: Ketney Otto
"""Reproduce the full study (tests -> main Monte Carlo -> structural family -> robustness -> attribution ->
sensitivity -> flow peaks -> benchmark -> statistics -> CSV export of the Parquet results).
Approximate cost on 2 CPU cores: main MC ~45 min, structural family ~20 min, robustness ~15 min, sensitivity
~10 min, other steps < 5 min; the worker count is set with the environment variable SBREW_PROCESSES (default 2).
Usage: python model/run_all.py [--quick | --export-only]
  --quick        K=20, R=5 smoke reproduction (tag 'quick'; statistics use tag 'main' and are not regenerated)
  --export-only  only convert the Parquet results in results/ to the CSV files of the repository
"""
import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def export_csv():
    """Convert the Parquet results to the CSV files published in the repository without changing any value:
    trajectory-level results to gzip-compressed CSV (the main run split by scenario), statistical, benchmark and
    sensitivity tables to plain CSV, and the run settings (mc_*_metadata.json) to runs_metadata.csv."""
    import pandas as pd
    raw = ROOT / "results" / "Raw_Simulation"
    for p in sorted(raw.glob("*.parquet")):
        df = pd.read_parquet(p)
        if p.name.startswith("mc_main_") and "scenario" in df.columns:
            cfg = p.stem.split("_")[-1]
            for s, g in df.groupby("scenario", sort=False):
                g.to_csv(raw / f"mc_main_{cfg}_{s}.csv.gz", index=False, compression="gzip")
        else:
            df.to_csv(raw / (p.stem + ".csv.gz"), index=False, compression="gzip")
    for sub in ("Statistical", "Benchmarking", "Sensitivity"):
        for p in sorted((ROOT / "results" / sub).glob("*.parquet")):
            pd.read_parquet(p).to_csv(p.with_suffix(".csv"), index=False)
    rows = []
    for p in sorted(raw.glob("mc_*_metadata.json")):
        m = json.loads(p.read_text())
        t = m.pop("timings", {})
        rows.append({**m, **{f"runtime_s_{c}": v for c, v in t.items()}})
    if rows:
        pd.DataFrame(rows).sort_values("tag").to_csv(raw / "runs_metadata.csv", index=False)
    print("CSV export finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    if a.export_only:
        export_csv()
        sys.exit(0)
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
    run([py, "model/run_flowpeaks.py"])
    run([py, "model/run_benchmark.py"])
    run([py, "model/run_benchmark_ext.py"])
    run([py, "model/analyze_results.py"])
    run([py, "model/analyze_robustness.py"])
    run([py, "model/analyze_structural.py"])
    export_csv()
