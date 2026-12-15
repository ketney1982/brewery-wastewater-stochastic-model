"""Hierarchical (two-loop) Monte Carlo.

Outer loop: K epistemic parameter vectors (Latin hypercube on independent priors).
Inner loop: R aleatory realisations of operations for each parameter vector.
All scenarios of a configuration are evaluated on the same (k, r) realisation (common random
numbers): scenario contrasts are paired. Seeds are derived as SeedSequence([base, cfg, k, r]) so
that any (k, r) trajectory can be reproduced individually.
"""
from __future__ import annotations

import multiprocessing as mp
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from . import params, simulate

CFG_ID = {"B1": 1, "B2": 2, "B3": 3}


def outer_draws(config: str, K: int, base: int, prior: str = "uniform", dependence: str = "independent"):
    par = params.load_yaml("parameters.yaml")
    names = params.epistemic_names(par)
    rng = np.random.default_rng(np.random.SeedSequence([base, CFG_ID[config], 0]))
    p = len(names)
    u = np.empty((K, p))
    for j in range(p):
        u[:, j] = (rng.permutation(K) + rng.random(K)) / K
    if dependence == "comonotonic_losses":      # robustness: losses driven by one latent factor
        idx = [names.index(n) for n in ["transfer_loss", "wort_loss", "pack_loss", "cip_film"]]
        u[:, idx] = u[:, [idx[0]]]
    if prior == "triangular":                  # robustness: mode at nominal value
        for j, n in enumerate(names):
            sp = par["epistemic"][n]
            lo, hi, mo = float(sp["low"]), float(sp["high"]), float(sp["nominal"])
            c = (mo - lo) / (hi - lo)
            x = stats.triang.ppf(u[:, j], c)
            u[:, j] = x
    return params.from_unit(u, par), u


def _task(a):
    config, k, r, th, base, scen, kw = a
    seed = np.random.SeedSequence([base, CFG_ID[config], k + 1, r])
    out = simulate.run(config, th, seed, scenarios=scen, **kw)
    rows = []
    for s, res in out.items():
        if s.startswith("_"):
            continue
        row = {kk: v for kk, v in res.items() if not kk.startswith("_")}
        row.update(config=config, k=k, r=r, scenario=s)
        rows.append(row)
    return rows


def run_design(config: str, K: int, R: int, base: int = 20261215, scenarios: Iterable[str] | None = None,
               prior: str = "uniform", dependence: str = "independent", processes: int = 2, **kw) -> pd.DataFrame:
    thetas, _ = outer_draws(config, K, base, prior, dependence)
    tasks = [(config, k, r, thetas[k], base, scenarios, kw) for k in range(K) for r in range(R)]
    if processes > 1:
        with mp.get_context("fork").Pool(processes) as pool:
            res = pool.map(_task, tasks, chunksize=max(1, len(tasks) // (processes * 20)))
    else:
        res = [_task(t) for t in tasks]
    df = pd.DataFrame([row for rows in res for row in rows])
    th = pd.DataFrame(thetas); th["k"] = np.arange(K)
    return df.merge(th.add_prefix("theta_").rename(columns={"theta_k": "k"}), on="k")


def cluster_bootstrap(df: pd.DataFrame, col: str, stat=np.median, B: int = 500, seed: int = 1) -> tuple:
    """Monte Carlo standard error and 95 % interval of a statistic, resampling whole outer draws
    (each cluster = all inner realisations of one parameter vector)."""
    rng = np.random.default_rng(seed)
    groups = [g[col].to_numpy() for _, g in df.groupby("k")]
    K = len(groups)
    est = stat(np.concatenate(groups))
    bs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, K, K)
        bs[b] = stat(np.concatenate([groups[i] for i in idx]))
    return float(est), float(bs.std(ddof=1)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
