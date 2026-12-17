# Author: Ketney Otto
"""Reproduce the full study (tests -> main Monte Carlo -> structural family -> robustness -> alternative operating calendars ->
attribution -> sensitivity -> flow peaks -> benchmark -> statistics -> CSV export of the Parquet results -> industrial temporal
validation and its post hoc analyses, which read the exported CSV files of the main experiment).
Measured cost with SBREW_PROCESSES=14 on a 16-thread workstation: main Monte Carlo (K = 2000, R = 20, three configurations) 67 min; each run of the structural family
or of the unrepresented-load variants (K = 200, R = 10) 3.5-4.2 min; each robustness case (K = 100, R = 10) 1.4-3.5 min; benchmark and statistical steps a few minutes in total;
CSV export about 15 min with the serial version that those measurements used (see `timings` in results/Raw_Simulation/mc_*_metadata.json); the export now
uses SBREW_PROCESSES worker processes (on a 96-vCPU cloud VM: 86 s with 96 processes against about 29 min serial). The worker count is set with the environment variable SBREW_PROCESSES (default 2);
the compute-bound steps scale roughly with it (not measured with 2 processes).
The structural runs with one common absolute threshold (the last eight runs of model/run_structural.sh, K = 200, R = 10) took 3.1-4.1 min each (SBREW_PROCESSES=14).
The alternative calendars (model/run_calendars.sh: three calendars under M0 and M4, K = 200, R = 10) took 2.1-2.9 min per run
(measured with Python 3.11.16, the optimised code with Numba and SBREW_PROCESSES=14; 6 runs). The temporal validation was measured with 12 processes (its worker count now follows SBREW_PROCESSES, and is 12 if that is not set):
regeneration and evaluation of the frozen protocol 34-55 s per configuration, sensitivity analyses about 6 min; the analyses of the compared
quantities (observation operators, structures M0-M4, sampling protocols) have the measured time given in docs/PERFORMANCE.md.
Times measured with the original code are marked as such in docs/PERFORMANCE.md; the 39 min given there for the optimised main
experiment is a projection, not a measurement.
Usage: python model/run_all.py [--quick | --export-only | --temporal-only]
  --quick          K=20, R=5 smoke reproduction (tag 'quick'; statistics use tag 'main' and are not regenerated)
  --export-only    only convert the Parquet results in results/ to the CSV files of the repository
  --temporal-only  only the industrial temporal validation (needs the exported CSV files of the main experiment, results/Raw_Simulation)
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    # the shell scripts of the study use the interpreter of this process (PYTHON), not whichever `python` comes first on the PATH
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "PYTHON": sys.executable})


def temporal_validation(py):
    """Frozen-protocol temporal validation, its sensitivity analyses and the post hoc analyses of the compared quantities. They read the
    stored S0 results of the main experiment as CSV files, so they run after the export."""
    run([py, "model/run_external_validation.py"])
    run([py, "model/run_external_validation_sensitivity.py"])
    run([py, "model/run_external_validation_observation.py"])


def _csv_from_parquet(job):
    """Worker of export_csv: one Parquet file to one CSV file."""
    import pandas as pd
    src, dst, gz = job
    pd.read_parquet(src).to_csv(dst, index=False, **({"compression": "gzip"} if gz else {}))


def _csv_from_frame(job):
    """Worker of export_csv: one DataFrame (here one scenario of a main-run file) to a gzip-compressed CSV file."""
    dst, df = job
    df.to_csv(dst, index=False, compression="gzip")


def export_csv(processes=None):
    """Convert the Parquet results to the CSV files published in the repository without changing any value:
    trajectory-level results to gzip-compressed CSV (the main run split by scenario), statistical, benchmark and
    sensitivity tables to plain CSV, and the run settings (mc_*_metadata.json) to runs_metadata.csv.
    The files are independent and are converted by `processes` worker processes (default: SBREW_PROCESSES, else 2); the content of every
    file is the same as with one process. The main-run files are read here, one at a time, and their scenarios are written by the workers."""
    import contextlib
    import multiprocessing
    import pandas as pd
    n = processes or int(os.environ.get("SBREW_PROCESSES", "2"))
    raw = ROOT / "results" / "Raw_Simulation"
    jobs, mains = [], []
    for p in sorted(raw.glob("*.parquet")):
        if p.name.startswith("mc_main_"):
            mains.append(p)
        else:
            jobs.append((p, raw / (p.stem + ".csv.gz"), True))
    for sub in ("Statistical", "Benchmarking", "Sensitivity"):
        for p in sorted((ROOT / "results" / sub).glob("*.parquet")):
            jobs.append((p, p.with_suffix(".csv"), False))
    with (multiprocessing.Pool(n) if n > 1 else contextlib.nullcontext()) as pool:
        imap = (lambda f, js: pool.imap_unordered(f, js, chunksize=1)) if pool else map
        pending = imap(_csv_from_parquet, jobs)       # runs in the workers while the main-run files are read below
        for p in mains:
            df = pd.read_parquet(p)
            if "scenario" in df.columns:
                cfg = p.stem.split("_")[-1]
                frames = [(raw / f"mc_main_{cfg}_{s}.csv.gz", g) for s, g in df.groupby("scenario", sort=False)]
            else:
                frames = [(raw / (p.stem + ".csv.gz"), df)]
            del df
            for _ in imap(_csv_from_frame, frames):
                pass
            del frames
        for _ in pending:
            pass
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
    ap.add_argument("--temporal-only", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    if a.export_only:
        export_csv()
        sys.exit(0)
    if a.temporal_only:
        temporal_validation(py)
        sys.exit(0)
    run([py, "-m", "pytest", "-q", "model/tests"])
    if a.quick:
        run([py, "model/run_simulation.py", "--K", "20", "--R", "5", "--tag", "quick"])
        print("quick reproduction finished (statistics use tag 'main' and are not regenerated)")
        sys.exit(0)
    run([py, "model/run_simulation.py", "--K", "2000", "--R", "20", "--tag", "main"])
    run(["bash", "model/run_structural.sh"])
    run(["bash", "model/run_robustness.sh"])
    run(["bash", "model/run_calendars.sh"])
    run([py, "model/run_attribution.py"])
    run([py, "model/run_sensitivity.py"])
    run([py, "model/run_flowpeaks.py"])
    run([py, "model/run_benchmark.py"])
    run([py, "model/run_benchmark_ext.py"])
    run([py, "model/analyze_results.py"])
    run([py, "model/analyze_robustness.py"])
    run([py, "model/analyze_structural.py"])
    run([py, "model/analyze_integrated.py"])
    run([py, "model/analyze_calendars.py"])
    run([py, "model/analyze_common_threshold.py"])
    run([py, "model/analyze_classD.py"])
    run([py, "model/analyze_m1volume.py"])
    export_csv()
    temporal_validation(py)
