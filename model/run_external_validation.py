# Author: Ketney Otto
"""Multi-source external temporal validation (Levels A, B, D; C and E are impossible with the available data).

Stage 1 (generate): the trajectories of the main experiment (original seeds, every STRIDE-th draw of the global K = 2000
hypercube, all R = 20 realisations, structure M0, scenario S0) are regenerated with the descriptors needed here. They are
checked against the stored main-experiment results (reproduction check) before they are used.
Stage 2 (evaluate): the pre-specified decision rules of data/external_validation/VALIDATION_PROTOCOL.md and its addenda are
applied. Nothing is fitted; all results, consistent or not, are written to results/ExternalValidation/.

Usage:  python model/run_external_validation.py [--processes P] [--stride 10] [--stage all|generate|evaluate]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
from sbrew import extval as ev  # noqa: E402
from sbrew import monte_carlo as mc  # noqa: E402

# worker processes of the pools below: SBREW_PROCESSES if set (as for the other scripts), else 12; the results do not depend on it
DEFAULT_PROCESSES = int(os.environ.get("SBREW_PROCESSES", "12"))

DATA = ROOT / "data" / "external_validation"
RAW = Path(os.environ.get("SBREW_RAW", ROOT / "results" / "Raw_Simulation"))   # stored main-experiment results (gitignored; regenerable)
OUT = ROOT / "results" / "ExternalValidation"
K, R, BASE = 2000, 20, 20261215
CONFIGS = ["B1", "B2", "B3"]


def _task(a):
    config, k, R_, th, sp, base = a
    sp_use = dict(extra_cod_factor=0.0, extra_intermittent=sp["extra_intermittent"], atten_tau_h=0.0, extra_conc_gL=0.0)
    out = []
    for r in range(R_):
        seed = np.random.SeedSequence([base, mc.CFG_ID[config], k + 1, r])
        rec = ev.trajectory_record(config, th, seed, sp_use, "M0")
        rec.update(config=config, k=k, r=r)
        out.append(rec)
    return out


def _key(stride: int) -> str:
    h = hashlib.sha256()
    h.update(mc.code_fingerprint().encode()); h.update(json.dumps([stride, K, R, BASE, ev.TAUS_H, ev.WIN_H]).encode())
    h.update((Path(ev.__file__)).read_bytes())
    return h.hexdigest()[:20]


def _traj_file(config: str) -> Path:
    return RAW / f"extval_traj_{config}.parquet"


def save_traj(config: str, df: pd.DataFrame, B: np.ndarray, key: str):
    cols = {f"B_w{w}_t{t}_{s}": B[:, w, t, i] for w in range(B.shape[1]) for t in range(B.shape[2]) for i, s in enumerate(ev.B_STATS)}
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(cols)], axis=1)
    out["_key"] = key
    out.to_parquet(_traj_file(config), compression="zstd", index=False)


def load_traj(config: str) -> dict:
    d = pd.read_parquet(_traj_file(config))
    bc = [c for c in d.columns if c.startswith("B_w")]
    nw = 1 + max(int(c.split("_")[1][1:]) for c in bc); nt = 1 + max(int(c.split("_")[2][1:]) for c in bc)
    B = np.stack([d[f"B_w{w}_t{t}_{s}"].to_numpy(np.float32) for w in range(nw) for t in range(nt) for s in ev.B_STATS], axis=1)
    return dict(key=d["_key"].iloc[0], df=d.drop(columns=bc + ["_key"]), B=B.reshape(len(d), nw, nt, len(ev.B_STATS)))


def generate(stride: int, processes: int):
    RAW.mkdir(parents=True, exist_ok=True)
    key = _key(stride)
    for config in CONFIGS:
        f = _traj_file(config)
        if f.exists():
            d = load_traj(config)
            if d["key"] == key:
                print(f"[{config}] trajectories up to date (key {key})", flush=True)
                continue
        thetas, _ = mc.outer_draws(config, K, BASE)
        sps = mc.structural_draws(config, K, BASE)
        tasks = [(config, k, R, thetas[k], sps[k], BASE) for k in range(0, K, stride)]
        t0 = time.perf_counter()
        mc._single_thread_env()
        with mc.mp_context().Pool(processes, initializer=mc._init_worker) as pool:
            res = pool.map(_task, tasks, chunksize=1)
        recs = [r for part in res for r in part]
        B = np.stack([r.pop("_B") for r in recs]).astype(np.float32)
        df = pd.DataFrame(recs)
        save_traj(config, df, B, key)
        print(f"[{config}] {len(df)} trajectories in {time.perf_counter() - t0:.1f} s", flush=True)


def reproduction_check(tol=1e-9) -> pd.DataFrame:
    rows = []
    cols = ["FWCOD", "mean_Q_m3h", "mean_L_kgh", "weekend_weekday_Q", "diurnal_Q_peak_mean"]
    for config in CONFIGS:
        mine = load_traj(config)["df"]
        st = pd.read_csv(RAW / f"mc_main_{config}_S0.csv.gz", usecols=["k", "r"] + cols)
        m = mine.merge(st, on=["k", "r"], suffixes=("", "_stored"))
        for c in cols:
            rel = np.abs(m[c] - m[c + "_stored"]) / np.maximum(np.abs(m[c + "_stored"]), 1e-300)
            rows.append(dict(config=config, quantity=c, n_compared=len(m), max_rel_diff=float(rel.max()), n_exact=int((rel == 0).sum())))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "reproduction_check.csv", index=False)
    if (out.max_rel_diff > tol).any():
        raise SystemExit("Reproduction check FAILED (protocol: stop):\n" + out.to_string())
    print("Reproduction check passed:\n", out.to_string(), flush=True)
    return out


def _row(level, config, stream, metric, v: dict, extra=None):
    r = dict(level=level, config=config, stream=stream, metric=metric)
    r.update(v)
    if extra:
        r.update(extra)
    return r


def evaluate_A(trajs: dict, obs: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, prof_rows, verd = [], [], []
    for config in CONFIGS:
        df = trajs[config]["df"]
        for stream in ("wash", "all"):
            c = lambda k: df[f"A_{stream}_{k}"].to_numpy(float)
            rows.append(_row("A", config, stream, "A1_WKR (non-independent)", ev.verdict_scalar(obs["WKR"], c("WKR"))))
            v2 = ev.verdict_scalar(obs["CV_wd"], c("CV_wd")); rows.append(_row("A", config, stream, "A2_CV_among_weekdays", v2))
            v3a = ev.verdict_scalar(obs["peak_mean"], c("peak_mean")); rows.append(_row("A", config, stream, "A3_peak_over_mean", v3a))
            v3b = ev.verdict_scalar(obs["trough_mean"], c("trough_mean")); rows.append(_row("A", config, stream, "A3_trough_over_mean", v3b))
            shifted = ((c("circ_hour") - obs["circ_hour"] + 12.0) % 24.0) - 12.0
            v4 = ev.verdict_scalar(0.0, shifted); v4["observed"] = obs["circ_hour"]
            v4.update({k: (obs["circ_hour"] + v4[k]) % 24.0 for k in ("model_P2_5", "model_P50", "model_P97_5") if k in v4})
            rows.append(_row("A", config, stream, "A4_circular_mean_hour", v4))
            P = df[[f"A_{stream}_prof{i:02d}" for i in range(24)]].to_numpy(float)
            lo, med, hi = np.percentile(P, [2.5, 50, 97.5], axis=0)
            inside = (obs["prof"] >= lo) & (obs["prof"] <= hi)
            cov = float(inside.mean())
            v5 = dict(observed=cov, consistent=bool(cov >= 0.75), status="consistent" if cov >= 0.75 else "discordant", n_model=len(df))
            rows.append(_row("A", config, stream, "A5_hourly_band_coverage", v5))
            rho = float(pd.Series(obs["prof"]).corr(pd.Series(med), method="spearman"))
            rows.append(_row("A", config, stream, "A5_spearman_obs_vs_model_median_profile (descriptive)", dict(observed=rho, status="descriptive")))
            v6 = ev.verdict_scalar(obs["CV_h_between_days"], c("CV_h_between_days"))
            rows.append(_row("A", config, stream, "A6_day_to_day_CV_of_hourly_flow (supplementary; error bars read as SD)", v6))
            n_ok = sum(bool(v["consistent"]) for v in (v2, v3a, v3b, v4, v5))
            verd.append(dict(level="A", config=config, stream=stream, n_consistent=n_ok, n_tested=5, verdict=ev.level_a_verdict(n_ok)))
            for h in range(24):
                prof_rows.append(dict(config=config, stream=stream, hour=h, observed=obs["prof"][h], model_P2_5=lo[h], model_P50=med[h],
                                      model_P97_5=hi[h], inside=bool(inside[h])))
    return pd.DataFrame(rows), pd.DataFrame(prof_rows), pd.DataFrame(verd)


def evaluate_B(trajs: dict, xobs: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, imp, verd = [], [], []
    pt = xobs["point"]
    obs_rows = [dict(statistic=s, point=pt[i], digitisation_lo=xobs["dig_lo"][i], digitisation_hi=xobs["dig_hi"][i],
                     block_bootstrap_lo=xobs["boot_lo"][i], block_bootstrap_hi=xobs["boot_hi"][i]) for i, s in enumerate(ev.B_STATS)]
    use = {"cv": "B1", "acf1": "B2", "acf24": "B3", "p99_over_mean": "B4"}
    for config in CONFIGS:
        B = trajs[config]["B"]                                           # (n_traj, n_win, n_tau, n_stat)
        ok_tau = []
        for it, tau in enumerate(ev.TAUS_H):
            flags = {}
            for stat, bid in use.items():
                i = ev.B_STATS.index(stat)
                v = ev.verdict_scalar(pt[i], B[:, :, it, i].ravel())
                rows.append(_row("B", config, f"tau={tau:g}h" if tau else "raw S0", f"{bid}_{stat}", v))
                flags[stat] = bool(v["consistent"]) if v["consistent"] is not None else False
            for stat in ("acf6", "acf12"):
                i = ev.B_STATS.index(stat)
                rows.append(_row("B", config, f"tau={tau:g}h" if tau else "raw S0", f"info_{stat}", ev.verdict_scalar(pt[i], B[:, :, it, i].ravel())))
            ok = flags["cv"] and flags["acf1"] and flags["acf24"]
            imp.append(dict(config=config, tau_h=tau, cv_ok=flags["cv"], acf1_ok=flags["acf1"], acf24_ok=flags["acf24"],
                            p99_ok=flags["p99_over_mean"], all_three=ok))
            if ok:
                ok_tau.append(tau)
        # B5: mean level of the raw stream (all 2000 x 20 stored trajectories)
        st = pd.read_csv(RAW / f"mc_main_{config}_S0.csv.gz", usecols=["FWCOD"])
        rows.append(_row("B", config, "raw S0 (stored, 40 000 trajectories)", "B5_mean_COD_mgL (secondary)", ev.verdict_scalar(pt[ev.B_STATS.index("mean_mgL")], st.FWCOD.to_numpy())))
        if ok_tau and min(ok_tau) <= 120.0:
            v = "supported"
        elif ok_tau:
            v = "inconclusive"
        else:
            v = "not supported"
        verd.append(dict(level="B", config=config, consistent_tau_h=";".join(f"{t:g}" for t in ok_tau) or "none", verdict_config=v))
    vc = [x["verdict_config"] for x in verd]
    head = "supported" if all(x == "supported" for x in vc) else ("not supported" if all(x == "not supported" for x in vc) else "inconclusive")
    verd.append(dict(level="B", config="headline (Addendum 1)", consistent_tau_h="", verdict_config=head))
    return pd.DataFrame(rows), pd.DataFrame(obs_rows), pd.DataFrame(verd), pd.DataFrame(imp)


def evaluate_D(trajs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, verd = [], []
    hq = ev.hubert_mixture_quantiles()
    for config in CONFIGS:
        st = pd.read_csv(RAW / f"mc_main_{config}_S0.csv.gz", usecols=["FWCOD"] + [f"{p}_share_{a}" for a in ev.MODEL_AREA.values() for p in ("COD", "V")])
        flags, med_model, obs_means = [], [], []
        for dep, area in ev.MODEL_AREA.items():
            vs = st[f"V_share_{area}"].to_numpy(float); cs = st[f"COD_share_{area}"].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                conc = st.FWCOD.to_numpy(float) * np.where(vs > 0, cs / vs, np.nan)
            v = ev.verdict_scalar(ev.MIELCAREK_T1[dep][0], conc)
            v["obs_SD"] = ev.MIELCAREK_T1[dep][1]; v["obs_min"] = ev.MIELCAREK_T1[dep][2]; v["obs_max"] = ev.MIELCAREK_T1[dep][3]
            rows.append(_row("D", config, f"{dep} -> {area}", "D1_area_flow_weighted_COD_mgL", v))
            flags.append(bool(v["consistent"])); med_model.append(v["model_P50"]); obs_means.append(ev.MIELCAREK_T1[dep][0])
        from scipy.stats import kendalltau
        tau_k = kendalltau(obs_means, med_model).statistic
        rows.append(_row("D", config, "4 departments", "D2_Kendall_tau_rank (descriptive)", dict(observed=float(tau_k), status="descriptive")))
        df = trajs[config]["df"]
        for q, name in zip(hq, ("P5", "P50", "P95")):
            v = ev.verdict_scalar(float(q), df[f"pack_{name}"].to_numpy(float))
            rows.append(_row("D", config, "bottling line (Hubert mixture) vs packaging events", f"D3_{name}_COD_mgL", v))
            flags.append(bool(v["consistent"]))
        n_ok = int(sum(flags)); share = n_ok / len(flags)
        verd.append(dict(level="D", config=config, n_consistent=n_ok, n_tested=len(flags), verdict=ev.level_verdict(n_ok, len(flags))))
    return pd.DataFrame(rows), pd.DataFrame(verd)


def descriptive_distances(xu: np.ndarray, taus=(24.0, 120.0, 240.0), stride=100, processes=DEFAULT_PROCESSES) -> pd.DataFrame:
    """Addendum 1, item 4: KS and 1-Wasserstein distance between the standardised hourly COD of the observed series and of the
    model windows (z-scores per 300-h window), for a subset of the draws. Description only; no verdict uses it."""
    rows = []
    zo = (xu - xu.mean()) / xu.std(ddof=1)
    for config in CONFIGS:
        thetas, _ = mc.outer_draws(config, K, BASE); sps = mc.structural_draws(config, K, BASE)
        for tau in taus:
            args = [(config, k, thetas[k], sps[k], tau) for k in range(0, K, stride)]
            with mc.mp_context().Pool(processes, initializer=mc._init_worker) as pool:
                zs = pool.map(_zwin, args, chunksize=1)
            z = np.concatenate([w for part in zs for w in part])
            ks, p, w1 = ev.ks_wasserstein(zo, z, standardise=False)
            rows.append(dict(config=config, tau_h=tau, n_windows=sum(len(p_) for p_ in zs), n_model_hours=len(z),
                             KS=ks, Wasserstein1_z=w1))
    return pd.DataFrame(rows)


def _zwin(a):
    config, k, th, sp, tau = a
    sp_use = dict(extra_cod_factor=0.0, extra_intermittent=sp["extra_intermittent"], atten_tau_h=0.0, extra_conc_gL=0.0)
    out = []
    for r in range(R):
        c = ev.hourly_concentration(config, th, np.random.SeedSequence([BASE, mc.CFG_ID[config], k + 1, r]), sp_use, tau)
        for w in range(len(c) // ev.WIN_H):
            x = c[w * ev.WIN_H:(w + 1) * ev.WIN_H]; x = x[np.isfinite(x)]
            if len(x) > 30 and x.std(ddof=1) > 0:
                out.append((x - x.mean()) / x.std(ddof=1))
    return out


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    trajs = {c: load_traj(c) for c in CONFIGS}
    obs = ev.read_wusiman(DATA)
    xu = ev.read_xu(DATA)
    xobs = ev.xu_observed_stats(xu)
    rA, pA, vA = evaluate_A(trajs, obs)
    rB, oB, vB, iB = evaluate_B(trajs, xobs)
    rD, vD = evaluate_D(trajs)
    pd.concat([rA, rB, rD], ignore_index=True).to_csv(OUT / "external_validation_metrics.csv", index=False)
    descriptive_distances(xu).to_csv(OUT / "level_B_descriptive_distances.csv", index=False)
    pA.to_csv(OUT / "level_A_hourly_profile_band.csv", index=False)
    oB.to_csv(OUT / "level_B_observed_statistics.csv", index=False)
    iB.to_csv(OUT / "level_B_implied_residence_time.csv", index=False)
    # headline verdicts (Addendum 1)
    a = vA[(vA.stream == "wash") & (vA.config.isin(["B1", "B2"]))]
    order = ["not supported", "mixed", "supported"]
    a_head = min(a.verdict, key=order.index)
    d3 = vD[vD.config == "B3"].verdict.iloc[0]
    head = pd.DataFrame([
        dict(level="A (hydraulic)", cls="partial", verdict=a_head, basis="less favourable of B1 and B2, stream W_wash"),
        dict(level="B (COD dynamics)", cls="partial", verdict=vB.iloc[-1].verdict_config, basis="all three configurations (Addendum 1)"),
        dict(level="C (organic load, same plant)", cls="impossible", verdict="not testable", basis="no synchronised flow and COD series from one plant"),
        dict(level="D (departmental COD concentrations)", cls="partial", verdict=d3, basis="B3 primary"),
        dict(level="E (indicators)", cls="impossible", verdict="not testable", basis="no sub-daily load series with design threshold; P99/mean proxy in B")])
    head.to_csv(OUT / "external_validation_verdicts.csv", index=False)
    vA.to_csv(OUT / "level_A_verdicts_by_config.csv", index=False)
    vB.to_csv(OUT / "level_B_verdicts_by_config.csv", index=False)
    vD.to_csv(OUT / "level_D_verdicts_by_config.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(head.to_string()); print(vA.to_string()); print(vB.to_string()); print(vD.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=DEFAULT_PROCESSES)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--stage", default="all", choices=["all", "generate", "evaluate"])
    a = ap.parse_args()
    if a.stage in ("all", "generate"):
        generate(a.stride, a.processes)
        reproduction_check()
    if a.stage in ("all", "evaluate"):
        evaluate()
