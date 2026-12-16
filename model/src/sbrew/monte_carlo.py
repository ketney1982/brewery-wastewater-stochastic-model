# Author: Ketney Otto
"""Hierarchical (two-loop) Monte Carlo.

Outer loop: K epistemic parameter vectors (Latin hypercube on independent priors).
Inner loop: R aleatory realisations of operations for each parameter vector.
All scenarios of a configuration are evaluated on the same (k, r) realisation (common random
numbers): scenario contrasts are paired. Seeds are derived as SeedSequence([base, cfg, k, r]) so
that any (k, r) trajectory can be reproduced individually.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from . import indicators as ind, params, simulate

CFG_ID = {"B1": 1, "B2": 2, "B3": 3}


def mp_context():
    """Process pool context: fork where available (Linux, macOS), spawn otherwise (Windows)."""
    return mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")


def n_processes(default: int = 2) -> int:
    """Number of worker processes: environment variable SBREW_PROCESSES, otherwise `default`."""
    return int(os.environ.get("SBREW_PROCESSES", default))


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


def structural_draws(config: str, K: int, base: int) -> list[dict]:
    """Latin hypercube of the structural parameters (used only by M1-M4)."""
    sp = params.load_yaml("parameters.yaml")["structural"]
    keys = ["extra_cod_factor", "extra_intermittent", "atten_tau_h"]
    rng = np.random.default_rng(np.random.SeedSequence([base, CFG_ID[config], 0, 777]))
    out = [dict() for _ in range(K)]
    for key in keys:
        u = (rng.permutation(K) + rng.random(K)) / K
        lo, hi = float(sp[key]["low"]), float(sp[key]["high"])
        for k in range(K):
            out[k][key] = lo + u[k] * (hi - lo)
    return out


def _task(a):
    """All R inner realisations of one epistemic draw k (needed for the family-B threshold)."""
    config, k, R, th, base, scen, kw, sp = a
    kw = dict(kw)
    conc = float(kw.pop("extra_conc_gL", 0.0))          # water carried by the unrepresented sources (variant of M1)
    structure = kw.get("structure", "M0")
    st = simulate.STRUCTURES[structure]
    sp_use = dict(extra_cod_factor=sp["extra_cod_factor"] if st.get("extra") else 0.0,
                  extra_intermittent=sp["extra_intermittent"],
                  atten_tau_h=sp["atten_tau_h"] if st.get("atten") else 0.0,
                  extra_conc_gL=conc if st.get("extra") else 0.0)
    kbc = (kw.get("opt_over") or {}).get("kappa_bc") or simulate._SC["options"].get("kappa_bc", [2.0])
    runs = []
    for r in range(R):
        seed = np.random.SeedSequence([base, CFG_ID[config], k + 1, r])
        runs.append(simulate.run(config, th, seed, scenarios=scen, sp=sp_use, return_L=True, **kw))
    rateB = float(np.mean([o["S0"]["mean_L_kgh"] for o in runs]))
    dt = (kw.get("dt_min") or simulate._PAR["simulation"]["dt_min"]) / 60.0
    per_day = int(round(24.0 / dt))
    rows, surf = [], {}
    for r, out in enumerate(runs):
        for s, res in out.items():
            if s.startswith("_"):
                continue
            Lw = res.pop("_Lw")
            for kap in kbc:
                for kk, v in ind.exceedance(Lw, dt, kap * rateB, per_day).items():
                    res[f"B_{kk}_k{kap}"] = v
            for fam in ("A", "C"):
                sf = res.pop(f"_surf{fam}", None)
                if sf:
                    for (kap, h), v in sf.items():
                        surf.setdefault((s, fam, kap, h), []).append(v)
            row = {kk: v for kk, v in res.items() if not kk.startswith("_")}
            row.update(config=config, k=k, r=r, scenario=s, structure=structure, rateB_kgh=rateB)
            rows.append(row)
    srows = [dict(config=config, k=k, scenario=s, family=f, kappa=kap, monitor_h=h, TRMI=float(np.mean(v)),
                  structure=structure) for (s, f, kap, h), v in surf.items()]
    return rows, srows


def run_design(config: str, K: int, R: int, base: int = 20261215, scenarios: Iterable[str] | None = None,
               prior: str = "uniform", dependence: str = "independent", processes: int | None = None, **kw):
    processes = n_processes() if processes is None else processes
    thetas, _ = outer_draws(config, K, base, prior, dependence)
    sps = structural_draws(config, K, base)
    simulate.nominal_design(config, kw.get("structure", "M0"), kw.get("dt_min") or 15.0,
                            extra_conc_gL=float(kw.get("extra_conc_gL", 0.0)) if simulate.STRUCTURES[kw.get("structure", "M0")].get("extra") else 0.0)   # computed once before forking
    tasks = [(config, k, R, thetas[k], base, scenarios, kw, sps[k]) for k in range(K)]
    if processes > 1:
        with mp_context().Pool(processes) as pool:
            res = pool.map(_task, tasks, chunksize=max(1, len(tasks) // (processes * 25)))
    else:
        res = [_task(t) for t in tasks]
    df = pd.DataFrame([row for rows, _ in res for row in rows])
    surf = pd.DataFrame([row for _, srows in res for row in srows])
    th = pd.DataFrame(thetas); th["k"] = np.arange(K)
    spd = pd.DataFrame(sps); spd["k"] = np.arange(K)
    df = df.merge(th.add_prefix("theta_").rename(columns={"theta_k": "k"}), on="k")
    df = df.merge(spd.add_prefix("struct_").rename(columns={"struct_k": "k"}), on="k")
    return df, surf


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
