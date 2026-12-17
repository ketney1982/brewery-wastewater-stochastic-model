# Author: Ketney Otto
"""Main hierarchical Monte Carlo experiment (S0-S11, B1-B3).

Usage: python model/run_simulation.py [--K 1000] [--R 20] [--configs B1 B2 B3] [--tag main] [--structure M0]
Writes results/Raw_Simulation/mc_<tag>_<config>.parquet (one row per trajectory x scenario)
and results/Raw_Simulation/mc_<tag>_metadata.json.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import scipy                # noqa: E402

from sbrew import monte_carlo  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=1000)
    ap.add_argument("--R", type=int, default=20)
    ap.add_argument("--configs", nargs="+", default=["B1", "B2", "B3"])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--base", type=int, default=20261215)
    ap.add_argument("--processes", type=int, default=None, help="worker processes (default: SBREW_PROCESSES or 2)")
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--duration_mode", default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--mass_profile", default="rect")
    ap.add_argument("--prior", default="uniform")
    ap.add_argument("--dependence", default="independent")
    ap.add_argument("--eq_residence", type=float, default=None)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--structure", default="M0")
    ap.add_argument("--calendar", default=None,
                    help="alternative operating calendar of model/config/calendars.yaml (default: the reference calendar of breweries.yaml)")
    ap.add_argument("--threshold_structure", default=None, choices=["M0", "M1", "M2", "M3", "M4"],
                    help="structure whose nominal design load defines the fixed threshold of family C (default: the evaluated "
                         "structure itself); used to apply one absolute threshold (kg COD/h) to several structures")
    ap.add_argument("--extra_conc", type=float, default=0.0,
                    help="structures with unrepresented COD (M1, M4): concentration (g/L) of the water that the omitted "
                         "sources carry with their COD; 0 (default) = no associated volume, as in the reference definition of M1")
    ap.add_argument("--checkpoint_dir", default=None,
                    help="optional: store finished blocks of draws here (resumable; the result does not depend on the worker count)")
    ap.add_argument("--chunk", type=int, default=25, help="draws per stored block with --checkpoint_dir")
    a = ap.parse_args()
    out = ROOT / "results" / "Raw_Simulation"
    out.mkdir(parents=True, exist_ok=True)
    opt = {}
    if a.duration_mode: opt["duration_mode"] = a.duration_mode
    if a.beta is not None: opt["cod_coreduction"] = a.beta
    if a.eq_residence is not None: opt["eq_residence_d"] = a.eq_residence
    meta = dict(vars(a), python=sys.version, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                platform=platform.platform(), started=time.strftime("%Y-%m-%d %H:%M:%S"), timings={})
    for c in a.configs:
        t = time.time()
        df, surf = monte_carlo.run_design(c, a.K, a.R, base=a.base, scenarios=a.scenarios, prior=a.prior,
                                          dependence=a.dependence, processes=a.processes, dt_min=a.dt,
                                          opt_over=opt or None, mass_profile=a.mass_profile, structure=a.structure,
                                          calendar=a.calendar,
                                          **({"thr_structure": a.threshold_structure} if a.threshold_structure else {}),
                                          extra_conc_gL=a.extra_conc, checkpoint_dir=a.checkpoint_dir, chunk=a.chunk,
                                          progress=a.checkpoint_dir is not None)
        df.to_parquet(out / f"mc_{a.tag}_{c}.parquet", index=False)
        surf.to_parquet(out / f"surface_{a.tag}_{c}.parquet", index=False)
        meta["timings"][c] = round(time.time() - t, 1)
        print(c, df.shape, meta["timings"][c], "s", flush=True)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / f"mc_{a.tag}_metadata.json").write_text(json.dumps(meta, indent=2))
