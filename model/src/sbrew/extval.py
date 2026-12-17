# Author: Ketney Otto
"""Multi-source external temporal validation: metrics, observed-data readers and per-trajectory model descriptors.

Everything here is deterministic. No parameter of the model is fitted to any observation; the decision rules are those of
data/external_validation/VALIDATION_PROTOCOL.md (frozen before the comparison). The metrics are chosen for series that are
neither synchronised nor realisations of the same process: quantiles, dimensionless ratios, profiles, autocorrelation,
distribution distances. RMSE, NSE and KGE are not used.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import scenarios
from .equalization import linear_reservoir
from .events import T
from .profiles import bin_profile

# ----------------------------------------------------------------------------------------------------------------------
# protocol constants (frozen)
WASH_TYPES = ["cip_ferm", "cip_bbt", "filt", "packaging", "utility", "bh_rinse"]      # stream W_wash (Level A)
TAUS_H = [0.0, 6.0, 12.0, 24.0, 36.0, 72.0, 120.0, 240.0]                               # Level B comparators; 0 = raw S0
WIN_H = 300                                                                             # length of the observed Xu series (h)
B_STATS = ["cv", "acf1", "acf6", "acf12", "acf24", "p99_over_mean", "mean_mgL", "z5", "z95"]
ACF_LAGS = (1, 6, 12, 24)
BAND = (2.5, 97.5)
DIG_SD_MGL = 20.0                                                                       # digitisation noise (Xu), mg/L
MIELCAREK_T1 = {                                                                        # COD mg/L: mean, SD, min, max (Table 1)
    "malt_house": (3206.0, 1642.2, 1880.0, 5567.4),
    "brewhouse": (2366.1, 3391.8, 50.0, 8264.6),
    "fermentation_house": (871.9, 763.4, 60.2, 2192.0),
    "racking_kegging": (3936.8, 4517.2, 679.4, 18077.2),
    "bottling": (2457.1, 1319.6, 1204.0, 5190.0)}
MODEL_AREA = {"brewhouse": "brewhouse", "fermentation_house": "fermentation", "racking_kegging": "cellar", "bottling": "packaging"}
HUBERT_T2 = {                                                                           # COD mg/L GEV (MATLAB k, sigma, mu), n
    "bottle_washer": (45, 0.16496, 514.55, 1124.9),
    "case_washer": (14, -0.12762, 114.67, 380.49),
    "vacuum_pump": (51, 0.69483, 351.68, 595.06)}


# ----------------------------------------------------------------------------------------------------------------------
# generic metrics
def circ_mean_hour(p) -> float:
    """Flow-weighted circular mean clock hour of a 24-value hour-of-day profile (value h = hour [h, h+1))."""
    p = np.asarray(p, float)
    ang = 2.0 * np.pi * (np.arange(24) + 0.5) / 24.0
    return float((np.arctan2((p * np.sin(ang)).sum(), (p * np.cos(ang)).sum()) * 24.0 / (2.0 * np.pi)) % 24.0)


def circ_dist_h(a: float, b: float) -> float:
    d = abs(a - b) % 24.0
    return float(min(d, 24.0 - d))


def profile_stats(p) -> dict:
    p = np.asarray(p, float)
    m = p.mean()
    return dict(peak_mean=float(p.max() / m), trough_mean=float(p.min() / m), circ_hour=circ_mean_hour(p),
                peak_hour=int(p.argmax()), amplitude=float((p.max() - p.min()) / m))


def acf_nan(x, lag: int) -> float:
    """Autocorrelation at `lag` on the finite pairs (standard estimator with the mean and variance of the finite values)."""
    x = np.asarray(x, float)
    f = np.isfinite(x)
    if f.sum() < lag + 3:
        return np.nan
    mu = x[f].mean(); var = ((x[f] - mu) ** 2).sum()
    if var <= 0:
        return np.nan
    a, b = x[:-lag], x[lag:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    return float(((a[ok] - mu) * (b[ok] - mu)).sum() / var * (f.sum() / ok.sum()))


def series_stats(c, lags=ACF_LAGS) -> np.ndarray:
    """B_STATS of one concentration series (hourly mg/L, NaN where undefined)."""
    c = np.asarray(c, float)
    f = c[np.isfinite(c)]
    if len(f) < 10:
        return np.full(len(B_STATS), np.nan)
    mu = f.mean(); sd = f.std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = [sd / mu] + [acf_nan(c, l) for l in lags] + [np.percentile(f, 99) / mu, mu,
                                                           (np.percentile(f, 5) - mu) / sd, (np.percentile(f, 95) - mu) / sd]
    return np.array(out, float)


def block_bootstrap_stats(x, block=24, n=1000, seed=1) -> np.ndarray:
    """Moving-block bootstrap of series_stats (rows: replicates)."""
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block)); starts = np.arange(len(x) - block + 1)
    out = np.empty((n, len(B_STATS)))
    for i in range(n):
        idx = (rng.choice(starts, nb)[:, None] + np.arange(block)[None, :]).ravel()[:len(x)]
        out[i] = series_stats(x[idx])
    return out


def band(values, probs=BAND):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return np.percentile(v, probs) if len(v) else np.full(len(probs), np.nan)


def verdict_scalar(obs: float, values, probs=BAND) -> dict:
    """Decision rule of the protocol for one scalar statistic."""
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    if not np.isfinite(obs) or len(v) == 0:
        return dict(observed=obs, n_model=len(v), consistent=None, status="not evaluable")
    lo, med, hi = np.percentile(v, [probs[0], 50, probs[1]])
    wide = (hi - lo) > 2.0 * abs(med) if med != 0 else True
    lo5, hi5 = np.percentile(v, [0.5, 99.5])
    return dict(observed=float(obs), model_P2_5=float(lo), model_P50=float(med), model_P97_5=float(hi),
                consistent=bool(lo <= obs <= hi), consistent_P0_5_99_5=bool(lo5 <= obs <= hi5),
                percentile_of_observed=float(100.0 * (v < obs).mean() + 50.0 * (v == obs).mean()),
                ratio_obs_to_median=float(obs / med) if med != 0 else np.nan,
                band_width_over_median=float((hi - lo) / abs(med)) if med != 0 else np.nan,
                weakly_informative=bool(wide), n_model=int(len(v)), status="consistent" if lo <= obs <= hi else "discordant")


def level_verdict(n_consistent: int, n: int, hi=0.7, lo=0.4) -> str:
    share = n_consistent / n if n else np.nan
    return "supported" if share >= hi else ("mixed" if share >= lo else "not supported")


def level_a_verdict(n_consistent: int, n: int = 5) -> str:
    """Protocol section 4: >= 4 of 5 supported; 2-3 mixed; <= 1 not supported."""
    return "supported" if n_consistent >= 4 else ("mixed" if n_consistent >= 2 else "not supported")


def ks_wasserstein(x, y, standardise=True):
    """Two-sample KS and 1-Wasserstein distance (optionally on z-scores, which removes level and scale)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if standardise:
        x = (x - x.mean()) / x.std(ddof=1); y = (y - y.mean()) / y.std(ddof=1)
    ks = stats.ks_2samp(x, y)
    return float(ks.statistic), float(ks.pvalue), float(stats.wasserstein_distance(x, y))


# ----------------------------------------------------------------------------------------------------------------------
# hydraulic structure of one stream (Level A)
def hydraulic_structure(Q_win, dt: float, dow0: int = 0) -> dict:
    """Q_win: volume per bin (m3) of the analysis window, Monday-aligned. Returns the Level-A descriptors."""
    per_h = int(round(1.0 / dt)); nh = len(Q_win) // per_h
    Qh = Q_win[: nh * per_h].reshape(nh, per_h).sum(axis=1)
    nd = nh // 24
    H = Qh[: nd * 24].reshape(nd, 24)
    Qd = H.sum(axis=1)
    dow = (np.arange(nd) + dow0) % 7
    wk = dow < 5
    dow_means = np.array([Qd[dow == j].mean() for j in range(7)])
    prof = H[wk].mean(axis=0)
    sdh = H[wk].std(axis=0, ddof=1)
    wd = dow_means[:5]
    out = dict(WKR=float(Qd[~wk].mean() / Qd[wk].mean()), CV_wd=float(wd.std(ddof=1) / wd.mean()),
               CV_h_between_days=float(sdh.mean() / prof.mean()), prof=prof / prof.mean(), dow_means=dow_means)
    out.update({f"{k}": v for k, v in profile_stats(prof).items()})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# observed data readers
def read_wusiman(data_dir) -> dict:
    d = Path(data_dir)
    a = pd.read_csv(d / "wusiman2021_fig4-5A_weekday_means.csv")
    b = pd.read_csv(d / "wusiman2021_fig4-5B_weekday_hourly_profile.csv")
    m = a["printed_label_m3_per_d"].to_numpy(float)
    prof = b["flow_m3_per_d"].to_numpy(float)
    wd = m[:5]
    obs = dict(WKR=float(m[5:].mean() / m[:5].mean()), CV_wd=float(wd.std(ddof=1) / wd.mean()),
               CV_h_between_days=float((((b["errbar_high_m3_per_d"] - b["errbar_low_m3_per_d"]) / 2).mean()) / prof.mean()))
    ps = profile_stats(prof)
    obs.update(ps)
    obs["prof"] = prof / prof.mean()
    obs["dow_means"] = m
    obs["mean_weekday_m3d"] = float(m[:5].mean())
    obs["mean_of_profile_m3d"] = float(prof.mean())
    return obs


def read_xu(data_dir) -> np.ndarray:
    d = pd.read_csv(Path(data_dir) / "xu2022_fig5a_inlet_COD_digitised.csv")
    return d["COD_mg_L"].to_numpy(float)


def xu_observed_stats(x, n_dig=1000, n_boot=1000, seed=20261216) -> dict:
    """Point estimate, digitisation interval (independent normal noise DIG_SD_MGL) and moving-block bootstrap interval."""
    rng = np.random.default_rng(seed)
    pt = series_stats(x)
    dig = np.array([series_stats(x + rng.normal(0.0, DIG_SD_MGL, len(x))) for _ in range(n_dig)])
    boot = block_bootstrap_stats(x, 24, n_boot, seed)
    return dict(point=pt, dig_lo=np.nanpercentile(dig, 2.5, axis=0), dig_hi=np.nanpercentile(dig, 97.5, axis=0),
                boot_lo=np.nanpercentile(boot, 2.5, axis=0), boot_hi=np.nanpercentile(boot, 97.5, axis=0))


def hubert_mixture_quantiles(probs=(0.05, 0.5, 0.95), n=200000, seed=7) -> np.ndarray:
    """Sample-weighted mixture of the three fitted GEV COD distributions of Hubert et al. (2015), Table 2.
    The authors' k is the MATLAB shape (xi); scipy's genextreme uses c = -k."""
    rng = np.random.default_rng(seed)
    tot = sum(v[0] for v in HUBERT_T2.values())
    xs = []
    for nm, (ns, k, sig, mu) in HUBERT_T2.items():
        m = int(round(n * ns / tot))
        xs.append(stats.genextreme.rvs(c=-k, loc=mu, scale=sig, size=m, random_state=rng))
    return np.quantile(np.concatenate(xs), probs)


# ----------------------------------------------------------------------------------------------------------------------
# model side
def _hourly(x, dt):
    per_h = int(round(1.0 / dt)); nh = len(x) // per_h
    return x[: nh * per_h].reshape(nh, per_h).sum(axis=1)


# sampling protocols of the post hoc analysis of the sampling operator (run_external_validation_observation.py)
SAMPLING_SCHEMES = ["hourly composite (frozen)", "hourly grab", "hourly grabs 06-18 h", "hourly grabs 18-06 h",
                    "four grabs per day, 6 h apart", "hourly grabs on weekdays", "hourly grabs at the weekend"]
GRAB4_OFFSETS_H = tuple(range(6))                  # clock hour of the first of four grabs 6 h apart
COMP8_OFFSETS_H = tuple(range(8))                  # clock hour at which the first 8-h composite starts
COMP24_OFFSETS_H = (0, 6, 12, 18)                  # clock hour at which the 24-h composite starts


def _window_sampling(Q, L, dt: float) -> dict:
    """Mean and coefficient of variation of the compared composite statistics of the benchmarking (daily composites of four grabs 6 h
    apart, 8-h composites, flow-weighted 24-h composites) for different clock times of the first sample, from the raw 15-min series of
    the analysis window. Offset 0 is the definition used in the benchmarking (simulate.run)."""
    per_h = int(round(1.0 / dt)); per_day = 24 * per_h
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.where(Q > 0, 1000.0 * L / np.where(Q > 0, Q, 1.0), np.nan)
    out = {}
    for o in GRAB4_OFFSETS_H:
        x = C[o * per_h:]; nd = len(x) // per_day
        G = np.nanmean(x[: nd * per_day].reshape(nd, per_day)[:, ::6 * per_h], axis=1)
        out[f"S_grab4_mean_o{o}"] = float(np.nanmean(G)); out[f"S_grab4_cv_o{o}"] = float(np.nanstd(G) / np.nanmean(G))
    for o in COMP8_OFFSETS_H:
        q, l = Q[o * per_h:], L[o * per_h:]; k8 = 8 * per_h; n8 = len(q) // k8
        C8 = 1000.0 * l[: n8 * k8].reshape(n8, k8).sum(1) / q[: n8 * k8].reshape(n8, k8).sum(1)
        out[f"S_comp8_mean_o{o}"] = float(C8.mean()); out[f"S_comp8_cv_o{o}"] = float(C8.std() / C8.mean())
    for o in COMP24_OFFSETS_H:
        q, l = Q[o * per_h:], L[o * per_h:]; nd = len(q) // per_day
        Cd = 1000.0 * l[: nd * per_day].reshape(nd, per_day).sum(1) / q[: nd * per_day].reshape(nd, per_day).sum(1)
        out[f"S_comp24_mean_o{o}"] = float(Cd.mean()); out[f"S_comp24_cv_o{o}"] = float(Cd.std() / Cd.mean())
    return out


def trajectory_record(config: str, th: dict, seed, sp_use: dict, structure: str = "M0", sampling: bool = False) -> dict:
    """S0 trajectory of the main experiment (same events, same seed) and the descriptors needed for Levels A, B, D.
    The series are rebuilt exactly as in simulate.run (apply -> series), so the stored S0 descriptors are reproduced.
    With `sampling=True` the record also holds the level-B statistics of hourly grab-sampling proxies, i.e. the concentration of the first 15-min interval of each hour (`_Bg`), the window means under the
    sampling schemes `SAMPLING_SCHEMES` (`_Sm`) and the benchmark composites for other clock times of the first sample (keys `S_*`);
    the other fields are unchanged."""
    from . import simulate
    sim = simulate._PAR["simulation"]
    dt = sim["dt_min"] / 60.0
    horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"])
    n_bins = int(round(horizon_h / dt)); w0 = int(round(24.0 * sim["warmup_d"] / dt))
    ev = simulate.build_events(config, th, seed, structure, sp_use, horizon_h)
    opt = dict(simulate._SC["options"])
    d = scenarios.apply(ev, simulate._SC["S0"], opt)
    Q, L = simulate.series(d, n_bins, dt, "rect")
    tau_c = float((sp_use or {}).get("atten_tau_h", 0.0) or 0.0)           # collection-system attenuation of M2 and M4 (0 for M0, M1, M3)
    if tau_c > 0:
        Q = linear_reservoir(Q, tau_c, dt); L = linear_reservoir(L, tau_c, dt)
    Qw, Lw = Q[w0:], L[w0:]
    rec = dict(FWCOD=1000.0 * Lw.sum() / Qw.sum(), mean_Q_m3h=Qw.sum() / (len(Qw) * dt), mean_L_kgh=Lw.sum() / (len(Lw) * dt))
    per_day = int(round(24.0 / dt)); nd = len(Qw) // per_day
    Qd = Qw[: nd * per_day].reshape(nd, per_day).sum(axis=1)
    dow = (np.arange(nd) + sim["warmup_d"]) % 7
    rec["weekend_weekday_Q"] = float(Qd[np.isin(dow, [5, 6])].mean() / Qd[~np.isin(dow, [5, 6])].mean())
    hp = _hourly(Qw, dt)[: (len(_hourly(Qw, dt)) // 24) * 24].reshape(-1, 24).mean(axis=0)
    rec["diurnal_Q_peak_mean"] = float(hp.max() / hp.mean())
    # Level A: two streams
    ids = [T[n] for n in WASH_TYPES]
    wash = np.isin(d.typ, ids)
    Qwash, _ = simulate.series(d, n_bins, dt, "rect", wash)
    if tau_c > 0:
        Qwash = linear_reservoir(Qwash, tau_c, dt)
    for name, q in (("all", Qw), ("wash", Qwash[w0:])):
        h = hydraulic_structure(q, dt, 0)
        for k in ("WKR", "CV_wd", "CV_h_between_days", "peak_mean", "trough_mean", "circ_hour", "amplitude"):
            rec[f"A_{name}_{k}"] = h[k]
        for i in range(24):
            rec[f"A_{name}_prof{i:02d}"] = h["prof"][i]
        rec[f"A_{name}_mean_m3d"] = float(q.sum() / (len(q) * dt) * 24.0)
    # Level B: raw and tank-attenuated hourly concentration, 7 windows of 300 h
    nwin = (len(Qw) // int(round(1.0 / dt))) // WIN_H
    B = np.full((nwin, len(TAUS_H), len(B_STATS)), np.nan)
    if sampling:
        Bg = np.full_like(B, np.nan); Sm = np.full((nwin, len(TAUS_H), len(SAMPLING_SCHEMES)), np.nan)
        per_h = int(round(1.0 / dt))
    for it, tau in enumerate(TAUS_H):
        Qt = Q if tau == 0 else linear_reservoir(Q, tau, dt)
        Lt = L if tau == 0 else linear_reservoir(L, tau, dt)
        qh = _hourly(Qt[w0:], dt); lh = _hourly(Lt[w0:], dt)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(qh > 1e-9, 1000.0 * lh / np.where(qh > 1e-9, qh, 1.0), np.nan)
        for w in range(nwin):
            B[w, it] = series_stats(c[w * WIN_H:(w + 1) * WIN_H])
        if sampling:                                   # grab-sampling proxy: concentration of the first 15-min interval of every hour, instead of the hourly mean
            nh = len(qh)
            qi = Qt[w0:][: nh * per_h: per_h]; li = Lt[w0:][: nh * per_h: per_h]
            with np.errstate(divide="ignore", invalid="ignore"):
                cg = np.where(qi > 0, 1000.0 * li / np.where(qi > 0, qi, 1.0), np.nan)
            hod = np.arange(nh) % 24; dow = (np.arange(nh) // 24 + sim["warmup_d"]) % 7
            for w in range(nwin):
                sl = slice(w * WIN_H, (w + 1) * WIN_H)
                x, xc, h, dw = cg[sl], c[sl], hod[sl], dow[sl]
                Bg[w, it] = series_stats(x)
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    Sm[w, it] = [np.nanmean(xc), np.nanmean(x), np.nanmean(x[(h >= 6) & (h < 18)]), np.nanmean(x[(h < 6) | (h >= 18)]),
                                 np.nanmean(x[h % 6 == 0]), np.nanmean(x[dw < 5]), np.nanmean(x[dw >= 5])]
    rec["_B"] = B
    if sampling:
        rec["_Bg"] = Bg; rec["_Sm"] = Sm
        rec.update(_window_sampling(Qw, Lw, dt))
    # Level D (Hubert): concentration of packaging events inside the window
    t_lo = 24.0 * sim["warmup_d"]
    pk = (d.typ == T["packaging"]) & (d.t0 >= t_lo) & (d.V > 0)
    if pk.any():
        cc = 1000.0 * d.M[pk] / d.V[pk]
        rec.update(pack_n=int(pk.sum()), pack_P5=float(np.percentile(cc, 5)), pack_P50=float(np.percentile(cc, 50)),
                   pack_P95=float(np.percentile(cc, 95)))
    else:
        rec.update(pack_n=0, pack_P5=np.nan, pack_P50=np.nan, pack_P95=np.nan)
    return rec


def hourly_concentration(config: str, th: dict, seed, sp_use: dict, tau_h: float, structure: str = "M0") -> np.ndarray:
    """Hourly flow-weighted COD (mg/L) of the analysis window after a perfectly mixed tank of residence time tau_h (0 = raw S0).
    The tank runs through the warm-up, so its state at the start of the window is the stationary one."""
    from . import simulate
    sim = simulate._PAR["simulation"]
    dt = sim["dt_min"] / 60.0
    horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"])
    n_bins = int(round(horizon_h / dt)); w0 = int(round(24.0 * sim["warmup_d"] / dt))
    e = simulate.build_events(config, th, seed, structure, sp_use, horizon_h)
    d = scenarios.apply(e, simulate._SC["S0"], dict(simulate._SC["options"]))
    Q, L = simulate.series(d, n_bins, dt, "rect")
    tau_c = float((sp_use or {}).get("atten_tau_h", 0.0) or 0.0)           # collection-system attenuation of M2 and M4
    if tau_c > 0:
        Q = linear_reservoir(Q, tau_c, dt); L = linear_reservoir(L, tau_c, dt)
    if tau_h > 0:
        Q = linear_reservoir(Q, tau_h, dt); L = linear_reservoir(L, tau_h, dt)
    qh = _hourly(Q[w0:], dt); lh = _hourly(L[w0:], dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(qh > 1e-9, 1000.0 * lh / np.where(qh > 1e-9, qh, 1.0), np.nan)
