# Author: Ketney Otto
"""Post-hoc sensitivity analyses of the industrial temporal validation (written AFTER the protocol freeze; they do not replace
the frozen verdicts of `run_external_validation.py`, see data/external_validation/PROTOCOL_ADDENDA.md, Addendum 2).

Inputs : results/ExternalValidation/external_validation_metrics.csv (model bands of the frozen evaluation),
         data/external_validation/xu2022_fig5a_inlet_COD_digitised.csv and xu2022_fig5a_digitisation_error.csv.
Outputs: results/ExternalValidation/sensitivity_xu_digitisation_error.csv   empirical error of the column-based digitiser
         results/ExternalValidation/sensitivity_level_B_digitisation.csv     Level B under digitisation noise (deconvolution bounds)
         results/ExternalValidation/sensitivity_verdict_rules.csv            verdicts of levels A, B, D under alternative decision rules

Usage: python model/run_external_validation_sensitivity.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
from sbrew import extval as ev                                   # noqa: E402

EVD = ROOT / "results" / "ExternalValidation"
DAT = ROOT / "data" / "external_validation"
TAUS = ev.TAUS_H


def _stream(tau):
    return "raw S0" if tau == 0 else f"tau={int(tau)}h"


def _headline_b(per_cfg: dict) -> str:
    v = list(per_cfg.values())
    return "supported" if all(x == "supported" for x in v) else ("not supported" if all(x == "not supported" for x in v) else "inconclusive")


def _cfg_verdict_b(implied, cut=120.0):
    if not implied:
        return "not supported"
    return "supported" if min(implied) <= cut else "inconclusive"


# ---------------------------------------------------------------- 1. empirical digitisation error
def digitisation_error() -> tuple[pd.DataFrame, float]:
    e = pd.read_csv(DAT / "xu2022_fig5a_digitisation_error.csv")
    d = (e.column_mg_L - e.marker_mg_L).to_numpy()
    sd = float(d.std(ddof=1))
    rows = [("n_bins_with_detected_marker", len(d)), ("mean_difference_mg_L", d.mean()), ("sd_difference_mg_L", sd),
            ("mean_absolute_difference_mg_L", np.abs(d).mean()), ("max_absolute_difference_mg_L", np.abs(d).max()),
            ("assumed_sd_in_frozen_protocol_mg_L", ev.DIG_SD_MGL)]
    return pd.DataFrame(rows, columns=["quantity", "value"]), sd


# ---------------------------------------------------------------- 2. Level B under digitisation noise
def level_b_noise(sd_emp: float) -> pd.DataFrame:
    x = ev.read_xu(str(DAT))
    m = pd.read_csv(EVD / "external_validation_metrics.csv")
    mb = m[(m.level == "B")]
    mu, var = x.mean(), x.var(ddof=1)
    r = {k: ev.acf_nan(x, k) for k in (1, 6, 12, 24)}
    p99 = np.percentile(x, 99) / mu
    cv = x.std(ddof=1) / mu
    out = []
    for label, s in (("frozen point estimates (no correction)", 0.0), ("assumed SD 20 mg/L", 20.0),
                     ("empirical SD of the column estimator", sd_emp), ("twice the empirical SD", 2 * sd_emp)):
        vx = max(var - s * s, 1e-9)
        f = np.sqrt(vx / var)
        att = var / vx                                           # deattenuation factor for independent errors
        obs = {"B1_cv": cv * f, "B2_acf1": min(r[1] * att, 1.0), "B3_acf24": r[24] * att, "B4_p99_over_mean": 1 + (p99 - 1) * f}
        implied, rows = [], []
        for tau in TAUS:
            ok = {}
            for met, val in obs.items():
                q = mb[(mb.metric == met) & (mb.stream == _stream(tau))]
                for cfg in ("B1", "B2", "B3"):
                    row = q[q.config == cfg].iloc[0]
                    ok[(cfg, met)] = bool(row.model_P2_5 <= val <= row.model_P97_5)
            for cfg in ("B1", "B2", "B3"):
                rows.append((cfg, tau, all(ok[(cfg, k)] for k in obs), {k: ok[(cfg, k)] for k in obs}))
        per_cfg = {}
        for cfg in ("B1", "B2", "B3"):
            imp = [t for c, t, a, _ in rows if c == cfg and a]
            per_cfg[cfg] = _cfg_verdict_b(imp)
            out.append(dict(digitisation_assumption=label, sd_mg_L=round(s, 2), config=cfg, obs_cv=obs["B1_cv"], obs_acf1=obs["B2_acf1"],
                            obs_acf24=obs["B3_acf24"], obs_p99_over_mean=obs["B4_p99_over_mean"],
                            implied_tau_h=";".join(str(int(t)) for t in imp), verdict_config=per_cfg[cfg]))
        out.append(dict(digitisation_assumption=label, sd_mg_L=round(s, 2), config="headline", verdict_config=_headline_b(per_cfg)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 3. verdicts under alternative decision rules
def rules() -> pd.DataFrame:
    m = pd.read_csv(EVD / "external_validation_metrics.csv")
    out = []

    def add(level, variant, cfg, n_ok, n, verdict, note=""):
        out.append(dict(level=level, variant=variant, config=cfg, n_consistent=n_ok, n_evaluated=n, verdict=verdict, note=note))

    # ---- Level A
    A = m[(m.level == "A") & (m.stream == "wash")]
    keys = ["A2_CV_among_weekdays", "A3_peak_over_mean", "A3_trough_over_mean", "A4_circular_mean_hour", "A5_hourly_band_coverage"]
    heads = {}
    for variant in ("frozen (>=4/5 supported, 2-3 mixed)", "lenient (>=3/5 supported, 1-2 mixed)", "99% interval (A5 unchanged)",
                    "weekend ratio included (6 statistics, 70/40 shares)", "leave-one-out (worst of five drops, 70/40 shares)"):
        vv = {}
        for cfg in ("B1", "B2"):
            a = A[A.config == cfg]
            ok = {k: a[a.metric == k].iloc[0] for k in keys}
            flag = {k: (ok[k].status == "consistent") for k in keys}
            if variant.startswith("99%"):
                flag = {k: (bool(ok[k].consistent_P0_5_99_5) if k != "A5_hourly_band_coverage" else flag[k]) for k in keys}
            n_ok = sum(flag.values())
            if variant.startswith("frozen") or variant.startswith("99%"):
                v = ev.level_a_verdict(n_ok, 5); n = 5
            elif variant.startswith("lenient"):
                v = "supported" if n_ok >= 3 else ("mixed" if n_ok >= 1 else "not supported"); n = 5
            elif variant.startswith("weekend"):
                w = a[a.metric.str.startswith("A1_WKR")].iloc[0].status == "consistent"
                n_ok += int(w); n = 6; v = ev.level_verdict(n_ok, 6)
            else:
                vs = []
                for k in keys:
                    rest = [flag[j] for j in keys if j != k]; vs.append(ev.level_verdict(sum(rest), 4))
                order = ["supported", "mixed", "not supported"]; v = max(vs, key=order.index); n = 4
                n_ok = sum(flag.values())
            vv[cfg] = v; add("A", variant, cfg, n_ok, n, v)
        order = ["supported", "mixed", "not supported"]
        h = max(vv.values(), key=order.index)
        add("A", variant, "headline (less favourable of B1, B2)", "", "", h); heads[variant] = h
    # ---- Level B (model bands of the frozen evaluation)
    b = pd.read_csv(EVD / "level_B_implied_residence_time.csv")
    mb = m[m.level == "B"]
    for variant, cut, cols, use99 in (("frozen (CV, ACF1, ACF24, P99/mean; supported if tau<=120 h)", 120, ["cv_ok", "acf1_ok", "acf24_ok", "p99_ok"], False),
                                      ("99% interval", 120, None, True),
                                      ("without P99/mean", 120, ["cv_ok", "acf1_ok", "acf24_ok"], False),
                                      ("CV and ACF1 only", 120, ["cv_ok", "acf1_ok"], False),
                                      ("supported if tau<=240 h", 240, ["cv_ok", "acf1_ok", "acf24_ok", "p99_ok"], False)):
        per = {}
        for cfg in ("B1", "B2", "B3"):
            imp = []
            for tau in TAUS:
                if use99:
                    q = mb[(mb.stream == _stream(tau)) & (mb.config == cfg) & mb.metric.isin(["B1_cv", "B2_acf1", "B3_acf24", "B4_p99_over_mean"])]
                    ok = bool(q.consistent_P0_5_99_5.all()) and len(q) == 4
                else:
                    row = b[(b.config == cfg) & (b.tau_h == tau)].iloc[0]
                    ok = bool(all(row[c] for c in cols))
                if ok: imp.append(tau)
            per[cfg] = _cfg_verdict_b(imp, cut)
            add("B", variant, cfg, len(imp), len(TAUS), per[cfg], "implied tau (h): " + (";".join(str(int(t)) for t in imp) or "none"))
        add("B", variant, "headline (supported only if all three)", "", "", _headline_b(per))
    # ---- Level D
    D = m[m.level == "D"]
    for variant, hi, lo, mode in (("frozen (70/40 shares; 7 comparisons)", .7, .4, "all"), ("60/30 shares", .6, .3, "all"), ("50/50 shares", .5, .5, "all"),
                                  ("80/50 shares", .8, .5, "all"), ("99% interval", .7, .4, "p99"), ("departmental means only (4)", .7, .4, "means"),
                                  ("Hubert quantiles as one comparison (5)", .7, .4, "hub1"), ("leave-one-out (worst of seven drops)", .7, .4, "loo")):
        for cfg in ("B1", "B2", "B3"):
            d = D[(D.config == cfg) & (D.metric != "D2_Kendall_tau_rank (descriptive)")].reset_index(drop=True)
            flag = list(d.status == "consistent")
            if mode == "p99":
                flag = [bool(x) for x in d.consistent_P0_5_99_5]
            means, hub = flag[:4], flag[4:]
            if mode == "means":
                n_ok, n = sum(means), 4
            elif mode == "hub1":
                n_ok, n = sum(means) + int(sum(hub) >= 2), 5
            elif mode == "loo":
                vs = [ev.level_verdict(sum(flag) - int(flag[i]), 6, hi, lo) for i in range(7)]
                order = ["supported", "mixed", "not supported"]
                add("D", variant, cfg, sum(flag), 7, max(vs, key=order.index)); continue
            else:
                n_ok, n = sum(flag), 7
            add("D", variant, cfg, n_ok, n, ev.level_verdict(n_ok, n, hi, lo))
    return pd.DataFrame(out)


def main():
    err, sd = digitisation_error()
    err.to_csv(EVD / "sensitivity_xu_digitisation_error.csv", index=False)
    level_b_noise(sd).to_csv(EVD / "sensitivity_level_B_digitisation.csv", index=False)
    rules().to_csv(EVD / "sensitivity_verdict_rules.csv", index=False)
    print("empirical digitisation SD (column vs marker) = %.2f mg/L" % sd)
    print(pd.read_csv(EVD / "sensitivity_level_B_digitisation.csv").round(4).to_string())
    r = pd.read_csv(EVD / "sensitivity_verdict_rules.csv"); print(r[r.config.astype(str).str.startswith(("headline", "B3"))].to_string())


if __name__ == "__main__":
    main()
