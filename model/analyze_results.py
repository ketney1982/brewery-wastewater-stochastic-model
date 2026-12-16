# Author: Ketney Otto
"""Statistical post-processing of the main Monte Carlo experiment.

Reports medians and 95 % model-based uncertainty intervals (2.5-97.5 percentiles over all
trajectories, epistemic + aleatory), paired scenario differences (common random numbers),
Monte Carlo standard errors by cluster bootstrap over outer (epistemic) draws, an
aleatory/epistemic variance decomposition, exceedance curves, convergence and the pre-specified
precision check (DECISION_LOG D41). No p-values are computed: trajectories are model
realisations, not independent field observations.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
RAW = ROOT / "results" / "Raw_Simulation"
OUT = ROOT / "results" / "Statistical"
OUT.mkdir(parents=True, exist_ok=True)

FAM = ["", "B_", "C_"]       # threshold families A (per trajectory), B (per epistemic draw), C (fixed nominal)
IND = (["SFWC", "SWWG", "FWCOD", "SCL", "TCL", "PCC", "P99C", "POLR", "TPAF15", "TPAF60", "TPAF_day", "FPDI",
        "ferm_COD_share", "ferm_V_share", "ROL", "WPDI", "R_water", "R_COD", "beer_hL", "postponed_brews",
        "occupancy_violations", "HCEP_day_k2.0", "stored_M_kg", "eq_overflow_kg", "mean_L_kgh", "mean_Q_m3h",
        "Qmaxh_over_mean", "CV_daily_held36h", "CV_comp24h", "mean_comp24h"]
       + [f"{f}{m}_k2.0" for f in FAM for m in ["TCEP_int", "TCEP_day", "TCEP_traj", "exc_hours", "EOL", "TRMI",
                                              "P_B_given_A", "daymean_exc"]])
DIFF = (["SFWC", "SWWG", "FWCOD", "SCL", "PCC", "POLR", "TPAF15", "TPAF60", "TPAF_day", "beer_hL", "HCEP_day_k2.0"]
        + [f"{f}{m}_k2.0" for f in FAM for m in ["TCEP_day", "EOL", "TRMI", "exc_hours"]])
TOL = 0.01   # practical-relevance tolerance (1 % relative change) for decision robustness, fixed before analysis
KAPPAS = [1.25, 1.5, 2.0, 2.5, 3.0]


def load(tag="main"):
    return pd.concat([pd.read_parquet(RAW / f"mc_{tag}_{c}.parquet") for c in ["B1", "B2", "B3"]], ignore_index=True)


def boot_se(df, col, stat, B=200, seed=7):
    rng = np.random.default_rng(seed)
    g = df.groupby("k")[col].apply(lambda s: s.to_numpy())
    arrs = list(g.values); K = len(arrs)
    bs = [stat(np.concatenate([arrs[i] for i in rng.integers(0, K, K)])) for _ in range(B)]
    return float(np.std(bs, ddof=1)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def nanmed(x):
    return float(np.nanmedian(x))


def nanmean(x):
    return float(np.nanmean(x))


def main():
    df = load()
    rows = []
    for (c, s), g in df.groupby(["config", "scenario"]):
        for col in IND:
            x = g[col].to_numpy(dtype=float)
            r = dict(config=c, scenario=s, indicator=col, n=int(np.isfinite(x).sum()), median=nanmed(x),
                     P2_5=float(np.nanpercentile(x, 2.5)), P97_5=float(np.nanpercentile(x, 97.5)), mean=nanmean(x))
            if col in ["SCL", "SFWC", "FWCOD", "TPAF15", "TCEP_day_k2.0", "TRMI_k2.0", "C_TCEP_day_k2.0"] and s in ("S0", "S9", "S11"):
                st = nanmean if col.startswith(("TCEP", "TRMI", "C_TCEP", "B_TCEP")) else nanmed
                r["mc_se"], r["mc_lo"], r["mc_hi"] = boot_se(g, col, st)
            rows.append(r)
    summ = pd.DataFrame(rows); summ.to_csv(OUT / "summary_by_scenario.csv", index=False)

    # paired differences (same k, r)
    base = df[df.scenario == "S0"].set_index(["config", "k", "r"])
    prow = []
    for s in sorted(df.scenario.unique(), key=lambda z: int(z[1:])):
        if s == "S0":
            continue
        cur = df[df.scenario == s].set_index(["config", "k", "r"])
        for col in DIFF:
            d = (cur[col] - base[col]).rename("d").reset_index()
            rel = ((cur[col] / base[col]) - 1.0).rename("rel").reset_index()
            for c in ["B1", "B2", "B3"]:
                x = d.loc[d.config == c, "d"].to_numpy(dtype=float); xr = rel.loc[rel.config == c, "rel"].to_numpy(dtype=float)
                xr = xr[np.isfinite(xr)]
                prow.append(dict(config=c, scenario=s, indicator=col, median_diff=nanmed(x),
                                 P2_5=float(np.nanpercentile(x, 2.5)), P97_5=float(np.nanpercentile(x, 97.5)),
                                 P_decrease=float(np.mean(x < -1e-12)), P_increase=float(np.mean(x > 1e-12)),
                                 median_rel=float(np.median(xr)) if len(xr) else np.nan,
                                 rel_P2_5=float(np.percentile(xr, 2.5)) if len(xr) else np.nan,
                                 rel_P97_5=float(np.percentile(xr, 97.5)) if len(xr) else np.nan))
    pd.DataFrame(prow).to_csv(OUT / "paired_differences.csv", index=False)

    # variance decomposition (S0) and of paired differences of interest; the between-draw variance of the
    # inner means contains residual aleatory noise var_within/R, which is removed (audit C15). A cluster
    # bootstrap over draws gives the uncertainty of the epistemic share.
    def decomp(d, col, R):
        gk = d.groupby("k")[col]
        m, v = gk.mean().to_numpy(), gk.var(ddof=1).to_numpy()
        ve_raw = np.var(m, ddof=1); va = np.mean(v)
        ve = max(0.0, ve_raw - va / R)
        rng = np.random.default_rng(11); bs = []
        for _ in range(200):
            i = rng.integers(0, len(m), len(m))
            e = max(0.0, np.var(m[i], ddof=1) - np.mean(v[i]) / R); a_ = np.mean(v[i])
            bs.append(e / (e + a_))
        return dict(var_total=d[col].var(ddof=1), var_epistemic_raw=ve_raw, var_epistemic=ve, var_aleatory=va,
                    share_epistemic=ve / (ve + va), share_epistemic_raw=ve_raw / (ve_raw + va), share_aleatory=va / (ve + va),
                    share_epistemic_P2_5=float(np.percentile(bs, 2.5)), share_epistemic_P97_5=float(np.percentile(bs, 97.5)))
    vrow = []
    Rn = int(df.groupby(["config", "scenario", "k"]).size().max())
    for c in ["B1", "B2", "B3"]:
        g0 = df[(df.config == c) & (df.scenario == "S0")]
        for col in ["SFWC", "SCL", "FWCOD", "TPAF15", "POLR", "TCEP_day_k2.0", "C_TCEP_day_k2.0", "TRMI_k2.0", "FPDI"]:
            vrow.append(dict(config=c, quantity=f"S0 {col}", **decomp(g0, col, Rn)))
        for s, col in [("S2", "FWCOD"), ("S6", "SCL"), ("S7", "SCL"), ("S9", "TPAF15"), ("S9", "TCEP_day_k2.0"), ("S8", "TPAF15")]:
            a = df[(df.config == c) & (df.scenario == s)].set_index(["k", "r"])[col]
            b = g0.set_index(["k", "r"])[col]
            d = (a - b).reset_index()
            vrow.append(dict(config=c, quantity=f"{s}-S0 {col}", **decomp(d, col, Rn)))
    pd.DataFrame(vrow).to_csv(OUT / "variance_decomposition.csv", index=False)

    # exceedance curves across capacity multiples kappa (family A all kappas; families B and C at kappa_bc)
    erow = []
    for (c, s), g in df.groupby(["config", "scenario"]):
        for fam in FAM:
            for k in KAPPAS:
                if f"{fam}TCEP_day_k{k}" not in g.columns:
                    continue
                r = dict(config=c, scenario=s, family={"": "A", "B_": "B", "C_": "C"}[fam], kappa=k)
                for m in ["TCEP_int", "TCEP_day", "TCEP_traj", "TRMI", "daymean_exc", "exc_hours", "EOL"]:
                    r[m] = nanmean(g[f"{fam}{m}_k{k}"])
                r["P_B_given_A"] = nanmean(g[f"{fam}P_B_given_A_k{k}"])
                if s == "S0" and k == 2.0:
                    r["TCEP_day_se"] = boot_se(g, f"{fam}TCEP_day_k{k}", nanmean, B=100)[0]
                erow.append(r)
    pd.DataFrame(erow).to_csv(OUT / "exceedance_curves.csv", index=False)

    # decision robustness (audit J.4): probability that a scenario improves water use, organic load and the
    # excess load above the fixed capacity simultaneously (tolerance TOL), and pairwise probability that one
    # scenario is no worse than another on every indicator and better on at least one (no weights).
    base = df[df.scenario == "S0"].set_index(["config", "k", "r"])
    crit = ["SFWC", "SCL", "C_EOL_k2.0", "C_TCEP_day_k2.0"]
    drow, dom = [], []
    for c in ["B1", "B2", "B3"]:
        rel = {}
        for s in sorted(df.scenario.unique(), key=lambda z: int(z[1:])):
            cur = df[(df.scenario == s)].set_index(["config", "k", "r"]).loc[c]
            b0 = base.loc[c]
            rel[s] = pd.DataFrame({m: (cur[m] - b0[m]) / b0[m].where(b0[m].abs() > 1e-12) if m != "C_TCEP_day_k2.0" else (cur[m] - b0[m])
                                   for m in crit})
            if s == "S0":
                continue
            x = rel[s]
            allimp = (x["SFWC"] < -TOL) & (x["SCL"] < -TOL) & (x["C_EOL_k2.0"].fillna(0) < -TOL)
            drow.append(dict(config=c, scenario=s, P_all_three=float(allimp.mean()),
                             P_water=float((x["SFWC"] < -TOL).mean()), P_load=float((x["SCL"] < -TOL).mean()),
                             P_excess=float((x["C_EOL_k2.0"].fillna(0) < -TOL).mean()),
                             P_no_worse_any=float(((x[["SFWC", "SCL", "C_EOL_k2.0"]].fillna(0) <= TOL).all(axis=1)).mean())))
        names = [s for s in rel if s != "S0"]
        for a in names:
            for b in names:
                if a == b:
                    continue
                xa, xb = rel[a], rel[b]
                diff = (xa[crit].fillna(0) - xb[crit].fillna(0))
                no_worse = (diff <= TOL).all(axis=1); better = (diff < -TOL).any(axis=1)
                dom.append(dict(config=c, A=a, B=b, P_A_dominates_B=float((no_worse & better).mean())))
    pd.DataFrame(drow).to_csv(OUT / "decision_robustness.csv", index=False)
    pd.DataFrame(dom).to_csv(OUT / "dominance.csv", index=False)

    # masking surface TRMI(kappa, monitoring interval) (audit J.3); means over epistemic draws
    srf = pd.concat([pd.read_parquet(RAW / f"surface_main_{c}.parquet") for c in ["B1", "B2", "B3"]], ignore_index=True)
    srf.groupby(["config", "scenario", "family", "kappa", "monitor_h"])["TRMI"].agg(
        mean="mean", P2_5=lambda v: np.percentile(v, 2.5), P97_5=lambda v: np.percentile(v, 97.5)).reset_index().to_csv(
        OUT / "masking_surface.csv", index=False)

    # convergence over the number of outer draws (all inner realisations of the first K' draws)
    crow = []
    for c in ["B1", "B2", "B3"]:
        g0 = df[(df.config == c) & (df.scenario == "S0")]
        g9 = df[(df.config == c) & (df.scenario == "S9")]
        for Kp in [kk for kk in [25, 50, 100, 200, 400, 600, 800, 1000, 1500, 2000] if kk <= g0.k.nunique()]:
            a = g0[g0.k < Kp]; b = g9[g9.k < Kp]
            dd = b.set_index(["k", "r"])["TPAF15"] - a.set_index(["k", "r"])["TPAF15"]
            ddf = dd.rename("dTPAF").reset_index()
            r = dict(config=c, K=Kp, n_traj=len(a))
            for col, st in [("SCL", nanmed), ("SFWC", nanmed), ("FWCOD", nanmed), ("TPAF15", nanmed),
                            ("TCEP_day_k2.0", nanmean), ("TRMI_k2.0", nanmean)]:
                r[col], (r[col + "_se"], _, _) = st(a[col]), boot_se(a, col, st, B=100)
            r["dTPAF15_S9"], (r["dTPAF15_S9_se"], _, _) = nanmed(ddf.dTPAF), boot_se(ddf, "dTPAF", nanmed, B=100)
            crow.append(r)
    conv = pd.DataFrame(crow); conv.to_csv(OUT / "convergence.csv", index=False)

    # pre-specified precision check (D41) at the full design
    last = conv[conv.K == conv.K.max()]
    prec = []
    for _, r in last.iterrows():
        for col in ["SCL", "SFWC", "FWCOD"]:
            prec.append(dict(config=r.config, criterion=f"SE(median {col}) < 1 % of median", value=r[col + "_se"] / r[col] * 100,
                             threshold=1.0, unit="%", met=bool(r[col + "_se"] / r[col] * 100 < 1.0)))
        for col in ["TCEP_day_k2.0", "TRMI_k2.0"]:
            prec.append(dict(config=r.config, criterion=f"SE(mean {col}) < 0.01", value=r[col + "_se"], threshold=0.01,
                             unit="probability", met=bool(r[col + "_se"] < 0.01)))
        prec.append(dict(config=r.config, criterion="SE(median paired dTPAF15 S9-S0) < 0.05", value=r["dTPAF15_S9_se"],
                         threshold=0.05, unit="-", met=bool(r["dTPAF15_S9_se"] < 0.05)))
    pd.DataFrame(prec).to_csv(OUT / "precision_check.csv", index=False)

    # scenario ranking dependence on the indicator (H6)
    rk_ind = ["SFWC", "SWWG", "SCL", "FWCOD", "PCC", "TPAF15", "POLR", "C_TCEP_day_k2.0", "C_EOL_k2.0", "TRMI_k2.0"]
    rrow = []
    for c in ["B1", "B2", "B3"]:
        med = summ[(summ.config == c) & summ.indicator.isin(rk_ind)].pivot(index="scenario", columns="indicator", values="median")
        ranks = med.rank(method="average")      # 1 = lowest (best for all these indicators)
        ranks.columns = [f"rank_{x}" for x in ranks.columns]
        ranks["config"] = c
        rrow.append(ranks.reset_index())
        # Kendall's W across indicators (concordance of scenario rankings)
        R = med.rank(method="average").to_numpy(); m, n_ = R.shape[1], R.shape[0]
        S = ((R.sum(axis=1) - m * (n_ + 1) / 2) ** 2).sum()
        W = 12 * S / (m ** 2 * (n_ ** 3 - n_))
        rrow[-1]["kendall_W_all_indicators"] = W
    pd.concat(rrow).to_csv(OUT / "scenario_rankings.csv", index=False)
    print("analysis written to", OUT)


if __name__ == "__main__":
    main()
