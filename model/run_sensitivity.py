# Author: Ketney Otto
"""Global sensitivity screening (Morris elementary effects, SALib) with stochastic noise handling.

Each model evaluation f(theta) is the mean over R inner aleatory realisations that use the SAME
random streams for every theta (common random numbers), so elementary effects reflect parameter
changes rather than sampling noise. Inputs are independent uniform priors (parameters.yaml), so
the Morris design is applicable without a dependence correction.

Usage: python model/run_sensitivity.py [--r 40] [--R 8] [--configs B1 B2 B3]
Output: results/Sensitivity/morris_<config>.csv, morris_raw_<config>.parquet
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))

import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from SALib.analyze import morris as ma   # noqa: E402
from SALib.sample import morris as ms    # noqa: E402

from sbrew import monte_carlo, params, simulate      # noqa: E402

OUTPUTS = ["SCL", "FWCOD", "SFWC", "TPAF15", "TCEP_day_k2.0", "TRMI_k2.0", "FPDI", "PCC",
           "WPDI_S2", "dTPAF15_S9", "dSCL_S10"]


def evaluate(a):
    config, x, R, base = a
    th = params.from_unit(np.atleast_2d(x))[0]
    acc = {o: [] for o in OUTPUTS}
    for r in range(R):
        out = simulate.run(config, th, np.random.SeedSequence([base, 99, r]), scenarios=["S0", "S2", "S9", "S10"])
        s0 = out["S0"]
        for o in ["SCL", "FWCOD", "SFWC", "TPAF15", "TCEP_day_k2.0", "TRMI_k2.0", "FPDI", "PCC"]:
            acc[o].append(s0[o])
        acc["WPDI_S2"].append(out["S2"]["WPDI"])
        acc["dTPAF15_S9"].append(out["S9"]["TPAF15"] - s0["TPAF15"])
        acc["dSCL_S10"].append(out["S10"]["SCL"] - s0["SCL"])
    return {o: float(np.mean(v)) for o, v in acc.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=40)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--configs", nargs="+", default=["B1", "B2", "B3"])
    ap.add_argument("--base", type=int, default=20261215)
    a = ap.parse_args()
    names = params.epistemic_names()
    problem = {"num_vars": len(names), "names": names, "bounds": [[0.0, 1.0]] * len(names)}
    out_dir = ROOT / "results" / "Sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in a.configs:
        X = ms.sample(problem, N=a.r, num_levels=a.levels, seed=a.base)
        with monte_carlo.mp_context().Pool(monte_carlo.n_processes()) as pool:
            Y = pool.map(evaluate, [(c, x, a.R, a.base) for x in X], chunksize=8)
        Ydf = pd.DataFrame(Y)
        raw = pd.concat([pd.DataFrame(X, columns=[f"u_{n}" for n in names]), Ydf], axis=1)
        raw.to_parquet(out_dir / f"morris_raw_{c}.parquet", index=False)
        rows = []
        for o in OUTPUTS:
            res = ma.analyze(problem, X, Ydf[o].to_numpy(), num_levels=a.levels, conf_level=0.95,
                             num_resamples=1000, seed=a.base)
            for i, n in enumerate(names):
                rows.append(dict(config=c, output=o, parameter=n, mu_star=res["mu_star"][i],
                                 mu_star_conf=res["mu_star_conf"][i], mu=res["mu"][i], sigma=res["sigma"][i]))
        pd.DataFrame(rows).to_csv(out_dir / f"morris_{c}.csv", index=False)
        print(c, "done", X.shape, flush=True)
