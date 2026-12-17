# Author: Ketney Otto
"""Post-hoc sensitivity analyses of the industrial temporal validation.

Written AFTER the protocol freeze and after the frozen verdicts were known. They do not replace the frozen verdicts of `run_external_validation.py`; they show how far those verdicts depend on
(a) the digitisation noise of the Xu et al. series, (b) the decision thresholds, (c) the mapping of Mielcarek's departments to
model areas and (d) the reading of the Wusiman error bars. Nothing is recalibrated.

Inputs : results/ExternalValidation/external_validation_metrics.csv and level_B_implied_residence_time.csv (frozen evaluation),
         data/external_validation/*.csv, results/Raw_Simulation/mc_main_<config>_S0.csv.gz (stored main experiment, regenerable).
Outputs: results/ExternalValidation/sensitivity_*.csv

Usage: python model/run_external_validation_sensitivity.py [--processes 12] [--stride 10] [--skip-noise]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
from sbrew import extval as ev                                   # noqa: E402
from sbrew import monte_carlo as mc                              # noqa: E402

# worker processes of the pools below: SBREW_PROCESSES if set (as for the other scripts), else 12; the results do not depend on it
DEFAULT_PROCESSES = int(os.environ.get("SBREW_PROCESSES", "12"))

EVD = ROOT / "results" / "ExternalValidation"
DAT = ROOT / "data" / "external_validation"
RAW = Path(os.environ.get("SBREW_RAW", ROOT / "results" / "Raw_Simulation"))
K, R, BASE = 2000, 20, 20261215
CONFIGS = ["B1", "B2", "B3"]
TAUS = ev.TAUS_H
NOISE_STATS = ["cv", "acf1", "acf24", "p99_over_mean"]
N_WEEKS = 26              # weeks between September 2019 and February 2020: replicates behind each bar of the weekday means (Fig. 4-5A)
N_WEEKDAYS = 130          # 26 weeks x 5 weekdays: replicates behind each bar of the weekday hourly profile (Fig. 4-5B)


def _stream(tau: float) -> str:
    return "raw S0" if tau == 0 else f"tau={int(tau)}h"


def headline_b(per_cfg: dict) -> str:
    v = list(per_cfg.values())
    return "supported" if all(x == "supported" for x in v) else ("not supported" if all(x == "not supported" for x in v) else "inconclusive")


def cfg_verdict_b(implied: list, cut: float = 120.0) -> str:
    """Protocol rule: supported if an implied residence time <= 120 h exists, inconclusive if only longer ones, otherwise not supported."""
    if not implied:
        return "not supported"
    return "supported" if min(implied) <= cut else "inconclusive"


# ------------------------------------------------------------------------------------------------ 1. empirical digitisation error
def digitisation_error() -> tuple[pd.DataFrame, float]:
    """Difference between the column-based estimate and the marker-centre estimate in the bins where both exist (62 of 300)."""
    e = pd.read_csv(DAT / "xu2022_fig5a_digitisation_error.csv")
    d = (e.column_mg_L - e.marker_mg_L).to_numpy()
    sd = float(d.std(ddof=1))
    rows = [("n_bins_with_detected_marker", len(d)), ("mean_difference_mg_L", d.mean()), ("sd_difference_mg_L", sd),
            ("mean_absolute_difference_mg_L", np.abs(d).mean()), ("max_absolute_difference_mg_L", np.abs(d).max()),
            ("sd_of_observed_series_mg_L", float(ev.read_xu(str(DAT)).std(ddof=1))),
            ("assumed_sd_in_frozen_protocol_mg_L", ev.DIG_SD_MGL)]
    return pd.DataFrame(rows, columns=["quantity", "value"]), sd


# ------------------------------------------------------------------------------------------------ 2. Level B with forward noise
def series_all_tau(config: str, th: dict, seed, sp_use: dict) -> list:
    """Hourly flow-weighted COD (mg/L) of the analysis window after each tank of TAUS (events and series built once)."""
    from sbrew import scenarios, simulate
    from sbrew.equalization import linear_reservoir
    sim = simulate._PAR["simulation"]
    dt = sim["dt_min"] / 60.0
    horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"])
    n_bins = int(round(horizon_h / dt)); w0 = int(round(24.0 * sim["warmup_d"] / dt))
    e = simulate.build_events(config, th, seed, "M0", sp_use, horizon_h)
    d = scenarios.apply(e, simulate._SC["S0"], dict(simulate._SC["options"]))
    Q, L = simulate.series(d, n_bins, dt, "rect")
    out = []
    for tau in TAUS:
        Qt = Q if tau == 0 else linear_reservoir(Q, tau, dt)
        Lt = L if tau == 0 else linear_reservoir(L, tau, dt)
        qh = ev._hourly(Qt[w0:], dt); lh = ev._hourly(Lt[w0:], dt)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(np.where(qh > 1e-9, 1000.0 * lh / np.where(qh > 1e-9, qh, 1.0), np.nan))
    return out


def window_stats_with_noise(cs: list, noise_sd: list, z: np.ndarray) -> np.ndarray:
    """(n_win, n_tau, n_noise, 4) statistics of 300-h windows of the series cs, after adding white noise of the given SDs (z ~ N(0,1))."""
    idx = [ev.B_STATS.index(s) for s in NOISE_STATS]
    nwin = len(cs[0]) // ev.WIN_H
    B = np.full((nwin, len(cs), len(noise_sd), len(idx)), np.nan)
    for it, c in enumerate(cs):
        for isd, sd in enumerate(noise_sd):
            x = c + sd * z[: len(c)] if sd > 0 else c
            for w in range(nwin):
                B[w, it, isd] = ev.series_stats(x[w * ev.WIN_H:(w + 1) * ev.WIN_H])[idx]
    return B


def _noise_task(a):
    config, k, th, sp, noise_sd = a
    sp_use = dict(extra_cod_factor=0.0, extra_intermittent=sp["extra_intermittent"], atten_tau_h=0.0, extra_conc_gL=0.0)
    out = []
    for r in range(R):
        seed = np.random.SeedSequence([BASE, mc.CFG_ID[config], k + 1, r])
        cs = series_all_tau(config, th, seed, sp_use)
        z = np.random.default_rng(np.random.SeedSequence([BASE, mc.CFG_ID[config], k + 1, r, 4242])).standard_normal(len(cs[0]))
        out.append(window_stats_with_noise(cs, noise_sd, z))
    return np.stack(out)


def level_b_forward_noise(noise_sd: list, stride: int, processes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Level B with the digitisation noise applied to the MODEL series (the observation is left as digitised)."""
    x = ev.read_xu(str(DAT))
    pt = ev.series_stats(x)
    obs = {s: float(pt[ev.B_STATS.index(s)]) for s in NOISE_STATS}
    bid = {"cv": "B1_cv", "acf1": "B2_acf1", "acf24": "B3_acf24", "p99_over_mean": "B4_p99_over_mean"}
    bands, verd = [], []
    for config in CONFIGS:
        thetas, _ = mc.outer_draws(config, K, BASE); sps = mc.structural_draws(config, K, BASE)
        tasks = [(config, k, thetas[k], sps[k], noise_sd) for k in range(0, K, stride)]
        t0 = time.perf_counter(); mc._single_thread_env()
        with mc.mp_context().Pool(processes, initializer=mc._init_worker) as pool:
            res = pool.map(_noise_task, tasks, chunksize=1)
        B = np.concatenate(res, axis=0)                                  # (n_traj, n_win, n_tau, n_noise, 4)
        print(f"[{config}] {B.shape[0]} trajectories with {len(noise_sd)} noise levels in {time.perf_counter() - t0:.1f} s", flush=True)
        for isd, sd in enumerate(noise_sd):
            ok_all, ok_no_acf1 = [], []
            for it, tau in enumerate(TAUS):
                flags = {}
                for i, s in enumerate(NOISE_STATS):
                    v = ev.verdict_scalar(obs[s], B[:, :, it, isd, i].ravel())
                    bands.append(dict(config=config, tau_h=tau, noise_sd_mgL=round(sd, 2), metric=bid[s], observed=obs[s],
                                      model_P2_5=v["model_P2_5"], model_P50=v["model_P50"], model_P97_5=v["model_P97_5"],
                                      consistent=v["consistent"], consistent_P0_5_99_5=v["consistent_P0_5_99_5"]))
                    flags[s] = bool(v["consistent"])
                if flags["cv"] and flags["acf1"] and flags["acf24"]:
                    ok_all.append(tau)
                if flags["cv"] and flags["acf24"] and flags["p99_over_mean"]:
                    ok_no_acf1.append(tau)
            verd.append(dict(config=config, noise_sd_mgL=round(sd, 2), implied_tau_h=";".join(f"{t:g}" for t in ok_all) or "none",
                             verdict_config=cfg_verdict_b(ok_all),
                             implied_tau_without_acf1_h=";".join(f"{t:g}" for t in ok_no_acf1) or "none",
                             verdict_config_without_acf1=cfg_verdict_b(ok_no_acf1)))
    bands = pd.DataFrame(bands); verd = pd.DataFrame(verd)
    heads = []
    for sd in sorted(set(verd.noise_sd_mgL)):
        v = verd[verd.noise_sd_mgL == sd]
        heads.append(dict(config="headline", noise_sd_mgL=sd, verdict_config=headline_b(dict(zip(v.config, v.verdict_config))),
                          verdict_config_without_acf1=headline_b(dict(zip(v.config, v.verdict_config_without_acf1)))))
    return bands, pd.concat([verd, pd.DataFrame(heads)], ignore_index=True)


# ------------------------------------------------------------------------------------------------ 3. verdicts under other decision rules
def rules() -> pd.DataFrame:
    m = pd.read_csv(EVD / "external_validation_metrics.csv")
    order = ["supported", "mixed", "not supported"]
    out = []

    def add(level, variant, cfg, n_ok, n, verdict, note=""):
        out.append(dict(level=level, variant=variant, config=cfg, n_consistent=n_ok, n_evaluated=n, verdict=verdict, note=note))

    # ---- Level A (stream W_wash, B1 and B2; headline = less favourable of the two)
    A = m[(m.level == "A") & (m.stream == "wash")]
    keys = ["A2_CV_among_weekdays", "A3_peak_over_mean", "A3_trough_over_mean", "A4_circular_mean_hour", "A5_hourly_band_coverage"]
    for variant in ("frozen (>=4/5 supported, 2-3 mixed)", "lenient (>=3/5 supported, 1-2 mixed)", "99% interval (A5 unchanged)",
                    "weekend ratio included (6 statistics, 70/40 shares)", "leave-one-out (best of five drops, 70/40 shares)",
                    "leave-one-out (worst of five drops, 70/40 shares)"):
        vv = {}
        for cfg in ("B1", "B2"):
            a = A[A.config == cfg]
            row = {k: a[a.metric == k].iloc[0] for k in keys}
            flag = {k: row[k].status == "consistent" for k in keys}
            if variant.startswith("99%"):
                flag = {k: (bool(row[k].consistent_P0_5_99_5) if k != "A5_hourly_band_coverage" else flag[k]) for k in keys}
            n_ok = sum(flag.values()); n = 5
            if variant.startswith(("frozen", "99%")):
                v = ev.level_a_verdict(n_ok, 5)
            elif variant.startswith("lenient"):
                v = "supported" if n_ok >= 3 else ("mixed" if n_ok >= 1 else "not supported")
            elif variant.startswith("weekend"):
                n_ok += int(a[a.metric.str.startswith("A1_WKR")].iloc[0].status == "consistent"); n = 6; v = ev.level_verdict(n_ok, 6)
            else:
                drops = [ev.level_verdict(sum(flag[j] for j in keys if j != k), 4) for k in keys]
                v = min(drops, key=order.index) if "best" in variant else max(drops, key=order.index); n = 4
            vv[cfg] = v; add("A", variant, cfg, n_ok, n, v)
        add("A", variant, "headline (less favourable of B1, B2)", "", "", max(vv.values(), key=order.index))
    # ---- Level B (noise-free model bands of the frozen evaluation)
    b = pd.read_csv(EVD / "level_B_implied_residence_time.csv")
    mb = m[m.level == "B"]
    for variant, cut, cols, use99 in (("frozen (CV, ACF1, ACF24; supported if tau<=120 h)", 120, ["cv_ok", "acf1_ok", "acf24_ok"], False),
                                      ("99% interval (CV, ACF1, ACF24, P99/mean)", 120, None, True),
                                      ("with P99/mean (four statistics)", 120, ["cv_ok", "acf1_ok", "acf24_ok", "p99_ok"], False),
                                      ("without ACF1 (CV, ACF24, P99/mean)", 120, ["cv_ok", "acf24_ok", "p99_ok"], False),
                                      ("CV and ACF1 only", 120, ["cv_ok", "acf1_ok"], False),
                                      ("supported if tau<=240 h", 240, ["cv_ok", "acf1_ok", "acf24_ok"], False)):
        per = {}
        for cfg in CONFIGS:
            imp = []
            for tau in TAUS:
                if use99:
                    q = mb[(mb.stream == _stream(tau)) & (mb.config == cfg) & mb.metric.isin(["B1_cv", "B2_acf1", "B3_acf24", "B4_p99_over_mean"])]
                    ok = len(q) == 4 and bool(q.consistent_P0_5_99_5.all())
                else:
                    ok = bool(b[(b.config == cfg) & (b.tau_h == tau)].iloc[0][cols].all())
                if ok:
                    imp.append(tau)
            per[cfg] = cfg_verdict_b(imp, cut)
            add("B", variant, cfg, len(imp), len(TAUS), per[cfg], "implied tau (h): " + (";".join(f"{t:g}" for t in imp) or "none"))
        add("B", variant, "headline (supported only if all three)", "", "", headline_b(per))
    # ---- Level D
    D = m[m.level == "D"]
    for variant, hi, lo, mode in (("frozen (70/40 shares; 7 comparisons)", .7, .4, "all"), ("60/30 shares", .6, .3, "all"), ("50/50 shares", .5, .5, "all"),
                                  ("80/50 shares", .8, .5, "all"), ("99% interval", .7, .4, "p99"), ("departmental means only (4)", .7, .4, "means"),
                                  ("Hubert quantiles as one comparison (5)", .7, .4, "hub1"), ("leave-one-out (best of seven drops)", .7, .4, "loo"),
                                  ("leave-one-out (worst of seven drops)", .7, .4, "loo")):
        for cfg in CONFIGS:
            d = D[(D.config == cfg) & (D.metric != "D2_Kendall_tau_rank (descriptive)")].reset_index(drop=True)
            flag = [bool(x) for x in (d.consistent_P0_5_99_5 if mode == "p99" else (d.status == "consistent"))]
            means, hub = flag[:4], flag[4:]
            if mode == "means":
                n_ok, n = sum(means), 4
            elif mode == "hub1":
                n_ok, n = sum(means) + int(sum(hub) >= 2), 5
            elif mode == "loo":
                drops = [ev.level_verdict(sum(flag) - int(flag[i]), 6, hi, lo) for i in range(7)]
                v = min(drops, key=order.index) if "best" in variant else max(drops, key=order.index)
                add("D", variant, cfg, sum(flag), 7, v); continue
            else:
                n_ok, n = sum(flag), 7
            add("D", variant, cfg, n_ok, n, ev.level_verdict(n_ok, n, hi, lo))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ 4. Level A: how far outside are the discordances?
def level_a_discordance() -> pd.DataFrame:
    m = pd.read_csv(EVD / "external_validation_metrics.csv")
    a = m[(m.level == "A") & (m.stream == "wash") & m.config.isin(["B1", "B2"])]
    cols = ["config", "metric", "observed", "model_P2_5", "model_P50", "model_P97_5", "status", "consistent_P0_5_99_5", "percentile_of_observed",
            "ratio_obs_to_median"]
    return a[cols].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ 5. Level D: other department-to-area mappings
def _conc(st: pd.DataFrame, areas: list) -> np.ndarray:
    c = sum(st[f"COD_share_{a}"].to_numpy(float) for a in areas); v = sum(st[f"V_share_{a}"].to_numpy(float) for a in areas)
    with np.errstate(divide="ignore", invalid="ignore"):
        return st.FWCOD.to_numpy(float) * np.where(v > 0, c / v, np.nan)


def level_d_mapping() -> pd.DataFrame:
    m = pd.read_csv(EVD / "external_validation_metrics.csv")
    maps = {
        "frozen: racking/kegging -> cellar": {},
        "racking/kegging -> fermentation area": {"racking_kegging": ["fermentation"]},
        "racking/kegging -> packaging area": {"racking_kegging": ["packaging"]},
        "racking/kegging -> cellar + packaging (pooled)": {"racking_kegging": ["cellar", "packaging"]},
        "fermentation house and racking/kegging -> fermentation + cellar (pooled)": {"fermentation_house": ["fermentation", "cellar"],
                                                                                    "racking_kegging": ["fermentation", "cellar"]},
    }
    rows = []
    for config in CONFIGS:
        st = pd.read_csv(RAW / f"mc_main_{config}_S0.csv.gz", usecols=["FWCOD"] + [f"{p}_share_{a}" for a in ev.MODEL_AREA.values() for p in ("COD", "V")])
        hub = m[(m.level == "D") & (m.config == config) & m.metric.str.startswith("D3_")].status.eq("consistent").tolist()
        for name, over in maps.items():
            flags, detail = [], []
            for dep, area in ev.MODEL_AREA.items():
                areas = over.get(dep, [area])
                v = ev.verdict_scalar(ev.MIELCAREK_T1[dep][0], _conc(st, areas))
                flags.append(v["status"] == "consistent")
                detail.append(f"{dep}: obs {v['observed']:.0f} vs {v['model_P2_5']:.0f}-{v['model_P97_5']:.0f} ({'ok' if v['status'] == 'consistent' else 'x'})")
            n_ok = sum(flags) + sum(hub)
            rows.append(dict(config=config, mapping=name, n_consistent_of_7=n_ok, verdict=ev.level_verdict(n_ok, 7),
                             departments_consistent=sum(flags), detail=" | ".join(detail)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 6. Wusiman: reading of the error bars
def wusiman_errorbars() -> pd.DataFrame:
    """Alternative readings of the Fig. 4-5 bars (not defined in the thesis): +-1 SD of the daily values (frozen), 95% CI or SE of the mean."""
    b = pd.read_csv(DAT / "wusiman2021_fig4-5B_weekday_hourly_profile.csv")
    a = pd.read_csv(DAT / "wusiman2021_fig4-5A_weekday_means.csv")
    half = ((b.errbar_high_m3_per_d - b.errbar_low_m3_per_d) / 2).to_numpy(); mean = b.flow_m3_per_d.mean()
    m = pd.read_csv(EVD / "external_validation_metrics.csv")
    a6 = m[(m.level == "A") & (m.stream == "wash") & m.config.isin(["B1", "B2"]) & m.metric.str.startswith("A6")].set_index("config")
    wk = a.iloc[5:7]
    rows = []
    for reading, f_h, f_d in (("half-width = 1 SD of the daily values (frozen)", 1.0, 1.0),
                              ("half-width = 95% CI of the mean", np.sqrt(N_WEEKDAYS) / 1.96, np.sqrt(N_WEEKS) / 1.96),
                              ("half-width = 1 SE of the mean", np.sqrt(N_WEEKDAYS), np.sqrt(N_WEEKS))):
        cv = float(half.mean() * f_h / mean)                              # hourly bars: 130 replicates per hour
        hw = ((wk.errbar_high_m3_per_d - wk.errbar_low_m3_per_d) / 2).to_numpy() * f_d   # daily bars: 26 replicates per weekday
        low = wk.printed_label_m3_per_d.to_numpy() - hw
        rows.append(dict(reading=reading, implied_day_to_day_CV_of_hourly_flow=cv,
                         model_B1=f"{a6.loc['B1'].model_P2_5:.2f}-{a6.loc['B1'].model_P97_5:.2f}",
                         model_B2=f"{a6.loc['B2'].model_P2_5:.2f}-{a6.loc['B2'].model_P97_5:.2f}",
                         consistent_B1=bool(a6.loc["B1"].model_P2_5 <= cv <= a6.loc["B1"].model_P97_5),
                         consistent_B2=bool(a6.loc["B2"].model_P2_5 <= cv <= a6.loc["B2"].model_P97_5),
                         weekend_day_mean_minus_one_sd_m3d=";".join(f"{v:.1f}" for v in low)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=DEFAULT_PROCESSES)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--skip-noise", action="store_true")
    a = ap.parse_args()
    EVD.mkdir(parents=True, exist_ok=True)
    err, sd = digitisation_error(); err.to_csv(EVD / "sensitivity_xu_digitisation_error.csv", index=False)
    print(err.to_string(index=False))
    rules().to_csv(EVD / "sensitivity_verdict_rules.csv", index=False)
    level_a_discordance().to_csv(EVD / "sensitivity_level_A_discordance.csv", index=False)
    level_d_mapping().to_csv(EVD / "sensitivity_level_D_mapping.csv", index=False)
    wusiman_errorbars().to_csv(EVD / "sensitivity_wusiman_errorbars.csv", index=False)
    if not a.skip_noise:
        bands, verd = level_b_forward_noise([0.0, ev.DIG_SD_MGL, round(sd, 2), round(2 * sd, 2)], a.stride, a.processes)
        bands.to_csv(EVD / "sensitivity_level_B_noise_bands.csv", index=False)
        verd.to_csv(EVD / "sensitivity_level_B_noise_verdicts.csv", index=False)
        print(verd.to_string(index=False))


if __name__ == "__main__":
    main()
