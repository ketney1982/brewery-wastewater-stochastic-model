# Author: Ketney Otto
"""Post-hoc analyses of the industrial temporal validation: observation operators and structures M1-M4.

Written AFTER the protocol freeze and after the frozen verdicts were known. None of these analyses replaces a frozen verdict. They address
four questions about the comparability of the observed and the simulated quantities:

1. B5 (mean COD at the treatment inlet). The observed value is the arithmetic mean of 300 hourly concentrations, but the
   frozen comparison used the flow-weighted COD (FWCOD, over the 90-day simulation window) of the stored trajectories. Here the model statistic is the
   arithmetic mean of the hourly concentration of the same 300-h windows (raw stream and mixed tanks), for every structure.
2. Structures M1-M4. Levels A and B were evaluated for the reference structure M0 only. They are repeated for M1 (unrepresented
   COD), M2 (collection attenuation), M3 (crew and CIP limits) and M4 (all three), with the structural draws of the main run.
3. Level D, department delimitation and weighting. Mielcarek et al. (2013) describe what each department comprises and took the
   samples in 24-h cycles at times that depend on the work timetable (not flow-weighted); the frozen comparison used the
   flow-weighted COD of the model areas. Alternative assignments of the model event types to the departments (for example without
   the yeast slurry, which is not listed among the discharges of that department) and the arithmetic mean of the
   hourly concentration of the department stream over the hours with discharge (regular sampling in time, as in the hourly samples of
   the whole plant of that study) is compared with the flow-weighted COD of the frozen comparison.
4. Level D, filtered COD. Mielcarek et al. determined COD on filtered samples, the model gives total COD. Filtered COD cannot exceed
   total COD, so the observed value is a lower bound of the observed total COD. The filtered fraction f that would be needed for
   consistency is reported for every department, and the number of consistent comparisons is recomputed for fixed fractions.

5. Sampling protocol. The frozen comparison treats every observed hour as the flow-weighted mean concentration of that hour (a composite).
   The hourly COD of the plant of Xu et al. may instead be a grab sample (represented here by the concentration of the first 15-min interval of each hour, which is not a strictly instantaneous sample), and the benchmark composites of other
   plants depend on the clock time of the first sample. For every structure the level-B statistics and the mean COD are recomputed for
   hourly grab-sampling proxies, for grabs restricted to 06-18 h, 18-06 h, weekdays and the weekend, and for four grabs per day; and the
   mean and the coefficient of variation of the composites of the benchmarking (daily composites of four grabs 6 h apart, 8-h
   composites, 24-h composites) are recomputed for every clock time of the first sample (six clock times for four grabs, eight for the 8-h
   composites and four selected start times, 0, 6, 12 and 18 h, for the 24-h composites, not all 24 clock hours).

Usage:  python model/run_external_validation_observation.py [--processes P] [--stride 10] [--stage all|levelD|structures]
Output: results/ExternalValidation/observation_*.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
sys.path.insert(0, str(ROOT / "model"))
from sbrew import extval as ev  # noqa: E402
from sbrew import monte_carlo as mc  # noqa: E402
from sbrew import scenarios, simulate  # noqa: E402
from sbrew.events import T  # noqa: E402
from sbrew.profiles import window_fraction  # noqa: E402
import run_external_validation as rv  # noqa: E402
import run_benchmark as rb  # noqa: E402

DATA, OUT = rv.DATA, rv.OUT
K, R, BASE, CONFIGS = rv.K, rv.R, rv.BASE, rv.CONFIGS
STRUCTURES = ["M0", "M1", "M2", "M3", "M4"]

# model event types that make up each department (the frozen assignment is F1 / R1)
BREW = ["wort_loss", "bh_rinse"]
FERM = {"F1 frozen (yeast slurry, transfer, fermenter CIP)": ["yeast1", "yeast2", "transfer", "cip_ferm"],
        "F2 without yeast slurry (transfer, fermenter CIP, filtration)": ["transfer", "cip_ferm", "filt"],
        "F3 washing only (fermenter CIP, filtration)": ["cip_ferm", "filt"]}
RACK = {"R1 frozen (filtration, bright-beer tank CIP)": ["filt", "cip_bbt"],
        "R2 packaging": ["packaging"],
        "R3 bright-beer tank CIP and packaging": ["cip_bbt", "packaging"]}
BOTT = ["packaging"]
FILTERED_FRACTIONS = (1.0, 0.8, 0.6, 0.4, 0.2)
GROUPS = {"BREW": BREW, "BOTT": BOTT}
GROUPS.update({k.split()[0]: v for k, v in FERM.items()})
GROUPS.update({k.split()[0]: v for k, v in RACK.items()})


def _sp_use(structure: str, sp: dict) -> dict:
    st = simulate.STRUCTURES[structure]
    return dict(extra_cod_factor=sp["extra_cod_factor"] if st.get("extra") else 0.0, extra_intermittent=sp["extra_intermittent"],
                atten_tau_h=sp["atten_tau_h"] if st.get("atten") else 0.0, extra_conc_gL=0.0)


def _task_struct(a):
    config, k, R_, th, sp, base, structure = a
    out = []
    for r in range(R_):
        seed = np.random.SeedSequence([base, mc.CFG_ID[config], k + 1, r])                 # a new SeedSequence for every call
        rec = ev.trajectory_record(config, th, seed, _sp_use(structure, sp), structure, sampling=True)
        rec.update(config=config, k=k, r=r)
        out.append(rec)
    return out


def type_record(config: str, th: dict, seed, sp_use: dict) -> dict:
    """Volume, COD mass, event count and sum of event concentrations by event type in the analysis window (S0, M0)."""
    sim = simulate._PAR["simulation"]
    horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"]); t_lo = 24.0 * sim["warmup_d"]
    e = simulate.build_events(config, th, seed, "M0", sp_use, horizon_h)
    d = scenarios.apply(e, simulate._SC["S0"], dict(simulate._SC["options"]))
    w_v = window_fraction(d.t0, d.dur, t_lo, horizon_h, "rect")
    w_m = window_fraction(d.t0, d.dur, t_lo, horizon_h, "rect")
    rec = {}
    for name, code in T.items():
        m = d.typ == code
        mm = m & (d.t0 >= t_lo) & (d.V > 0)
        rec[f"V_{name}"] = float((d.V[m] * w_v[m]).sum())
        rec[f"M_{name}"] = float((d.M[m] * w_m[m]).sum())
    # time-sampled operator: arithmetic mean of the hourly concentration of the department stream over the hours with discharge
    dt = sim["dt_min"] / 60.0; n_bins = int(round(horizon_h / dt)); w0 = int(round(t_lo / dt))
    for key, types in GROUPS.items():
        mask = np.isin(d.typ, [T[n] for n in types])
        Q, L = simulate.series(d, n_bins, dt, "rect", mask)
        qh = ev._hourly(Q[w0:], dt); lh = ev._hourly(L[w0:], dt)
        ok = qh > 1e-9
        rec[f"ts_{key}"] = float(np.mean(1000.0 * lh[ok] / qh[ok])) if ok.any() else np.nan
    pk = (d.typ == T["packaging"]) & (d.t0 >= t_lo) & (d.V > 0)
    cc = 1000.0 * d.M[pk] / d.V[pk]
    rec.update(pack_P5=float(np.percentile(cc, 5)), pack_P50=float(np.percentile(cc, 50)), pack_P95=float(np.percentile(cc, 95)))
    return rec


def _task_types(a):
    config, k, R_, th, sp, base = a
    out = []
    for r in range(R_):
        seed = np.random.SeedSequence([base, mc.CFG_ID[config], k + 1, r])
        rec = type_record(config, th, seed, _sp_use("M0", sp)); rec.update(config=config, k=k, r=r)
        out.append(rec)
    return out


def _run(task, tasks, processes):
    mc._single_thread_env()
    with mc.mp_context().Pool(processes, initializer=mc._init_worker) as pool:
        res = pool.map(task, tasks, chunksize=1)
    return [r for part in res for r in part]


# ------------------------------------------------------------------------------------------------ structures, B5
def circ_band(hours, obs_hour: float, probs=(2.5, 97.5)) -> dict:
    """95% band of a circular statistic (clock hour) around the circular mean of the model values.

    The frozen runner shifts the model values relative to the observed hour and takes linear percentiles; when the model mean lies
    about 12 h from the observed hour, the shifted values straddle the cut of the circle and the band covers almost the whole circle,
    so that any observation is 'consistent' (M3 and M4 in B3). Here the deviations are measured from the circular mean of the model.
    """
    a = np.asarray(hours, float) * (2.0 * np.pi / 24.0)
    mu = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    dev = (a - mu + np.pi) % (2.0 * np.pi) - np.pi
    lo, med, hi = np.percentile(dev, [probs[0], 50.0, probs[1]])
    o = (obs_hour * (2.0 * np.pi / 24.0) - mu + np.pi) % (2.0 * np.pi) - np.pi
    to_h = lambda x: float((mu + x) * 24.0 / (2.0 * np.pi) % 24.0)
    return dict(consistent=bool(lo <= o <= hi), P2_5=to_h(lo), P50=to_h(med), P97_5=to_h(hi))


BENCH_SAMPLED = {"mean_grab4": "S_grab4_mean", "CV_grab4": "S_grab4_cv", "mean_comp8h": "S_comp8_mean", "CV_comp8h": "S_comp8_cv",
                 "mean_comp24h": "S_comp24_mean"}
BENCH_OFFSETS = {"S_grab4": ev.GRAB4_OFFSETS_H, "S_comp8": ev.COMP8_OFFSETS_H, "S_comp24": ev.COMP24_OFFSETS_H}


def sampling_tables(structure: str, trajs: dict, xobs: dict) -> dict:
    """Level B and mean COD under the sampling schemes, and the benchmark composites for every clock time of the first sample."""
    pt = xobs["point"]; i_mean = ev.B_STATS.index("mean_mgL")
    mB, mS, mC, vB = [], [], [], []
    # level B for the two protocols
    for label, key in (("hourly composite (frozen)", "B"), ("hourly grab", "Bg")):
        sub = {c: dict(df=trajs[c]["df"], B=trajs[c][key]) for c in CONFIGS}
        rB, _, vb, iB = rv.evaluate_B(sub, xobs)
        for _, r in vb.iterrows():
            if str(r.config).startswith("headline"):
                continue
            vB.append(dict(structure=structure, protocol=label, config=str(r.config).split(" (")[0], consistent_tau_h=r.consistent_tau_h, verdict=r.verdict_config))
        sel = rB[rB.metric.str.contains("B1_cv|B2_acf1|B3_acf24|B4_p99")]
        for _, r in sel.iterrows():
            mB.append(dict(structure=structure, protocol=label, config=r.config, residence=r.stream, metric=r.metric, observed=r.observed,
                           model_P2_5=r.model_P2_5, model_P50=r.model_P50, model_P97_5=r.model_P97_5, status=r.status))
    for config in CONFIGS:
        Sm = trajs[config]["Sm"]
        for it, tau in enumerate(ev.TAUS_H):
            for j, scheme in enumerate(ev.SAMPLING_SCHEMES):
                v = ev.verdict_scalar(pt[i_mean], Sm[:, :, it, j].ravel())
                mS.append(dict(structure=structure, config=config, tau_h=tau, scheme=scheme,
                               **{k_: v.get(k_) for k_ in ("observed", "model_P2_5", "model_P50", "model_P97_5", "status", "n_model")}))
        df = trajs[config]["df"]
        for bid, st_, src, rec, cfg, col, obs_v, note in rb.POINT:
            if cfg != config or col not in BENCH_SAMPLED:
                continue
            stem = BENCH_SAMPLED[col]; pre = stem.rsplit("_", 1)[0]
            for o in BENCH_OFFSETS[pre]:
                v = ev.verdict_scalar(float(obs_v), df[f"{stem}_o{o}"].to_numpy(float))
                mC.append(dict(structure=structure, benchmark_id=bid, config=config, statistic=col, first_sample_hour=o,
                               **{k_: v.get(k_) for k_ in ("observed", "model_P2_5", "model_P50", "model_P97_5", "status", "n_model")}))
    return dict(level_B=pd.DataFrame(vB), level_B_metrics=pd.DataFrame(mB), mean=pd.DataFrame(mS), composites=pd.DataFrame(mC))


def structures_and_b5(stride: int, processes: int, obs: dict, xobs: dict):
    rowsA, rowsB, rowsB5, metA, rowsI, metB = [], [], [], [], [], []
    samp = {k_: [] for k_ in ("level_B", "level_B_metrics", "mean", "composites")}
    pt = xobs["point"]; i_mean = ev.B_STATS.index("mean_mgL")
    for structure in STRUCTURES:
        trajs = {}
        for config in CONFIGS:
            thetas, _ = mc.outer_draws(config, K, BASE); sps = mc.structural_draws(config, K, BASE)
            t0 = time.perf_counter()
            recs = _run(_task_struct, [(config, k, R, thetas[k], sps[k], BASE, structure) for k in range(0, K, stride)], processes)
            B = np.stack([r.pop("_B") for r in recs]).astype(np.float32)
            Bg = np.stack([r.pop("_Bg") for r in recs]).astype(np.float32)
            Sm = np.stack([r.pop("_Sm") for r in recs]).astype(np.float32)
            trajs[config] = dict(df=pd.DataFrame(recs), B=B, Bg=Bg, Sm=Sm)
            print(f"[{structure} {config}] {len(recs)} trajectories in {time.perf_counter() - t0:.1f} s", flush=True)
            for it, tau in enumerate(ev.TAUS_H):                       # B5 with the arithmetic window mean
                v = ev.verdict_scalar(pt[i_mean], B[:, :, it, i_mean].ravel())
                rowsB5.append(dict(structure=structure, config=config, quantity="arithmetic mean of the hourly concentration, 300-h windows",
                                   tau_h=tau, **{k_: v.get(k_) for k_ in ("observed", "model_P2_5", "model_P50", "model_P97_5", "status", "n_model")}))
        rA, _, vA = rv.evaluate_A(trajs, obs)
        rB, _, vB, iB = rv.evaluate_B(trajs, xobs)
        rA, vA = _circular_a4(rA, vA, trajs, obs)
        for _, r in vA.iterrows():
            rowsA.append(dict(structure=structure, config=r.config, stream=r.stream, n_consistent=r.n_consistent, n_tested=r.n_tested, verdict=r.verdict))
        sel = rA[rA.stream == "wash"]
        for _, r in sel.iterrows():
            metA.append(dict(structure=structure, config=r.config, metric=r.metric, observed=r.observed, model_P2_5=r.model_P2_5, model_P50=r.model_P50,
                             model_P97_5=r.model_P97_5, status=r.status))
        for _, r in vB.iterrows():
            rowsB.append(dict(structure=structure, config=str(r.config).split(" (")[0], consistent_tau_h=r.consistent_tau_h, verdict=r.verdict_config))
        rowsI.append(iB.assign(structure=structure))
        for k_, v_ in sampling_tables(structure, trajs, xobs).items():
            samp[k_].append(v_)
        metB.append(rB[rB.metric.str.contains("cv|acf1|acf24|p99")].assign(structure=structure))
    return (pd.DataFrame(rowsA), pd.DataFrame(metA), pd.DataFrame(rowsB), pd.DataFrame(rowsB5), pd.concat(rowsI, ignore_index=True),
            pd.concat(metB, ignore_index=True), {k_: pd.concat(v_, ignore_index=True) for k_, v_ in samp.items()})


def _circular_a4(rA: pd.DataFrame, vA: pd.DataFrame, trajs: dict, obs: dict):
    """Replace the A4 statistic (circular mean hour) of the frozen evaluation by the circular band and recompute the counts."""
    rA, vA = rA.copy(), vA.copy()
    for stream in ("wash", "all"):
        for config in CONFIGS:
            b = circ_band(trajs[config]["df"][f"A_{stream}_circ_hour"].to_numpy(float), obs["circ_hour"])
            m = (rA.config == config) & (rA.stream == stream) & (rA.metric == "A4_circular_mean_hour")
            assert m.sum() == 1
            was = rA.loc[m, "status"].iloc[0] == "consistent"
            rA.loc[m, ["model_P2_5", "model_P50", "model_P97_5"]] = [b["P2_5"], b["P50"], b["P97_5"]]
            rA.loc[m, "status"] = "consistent" if b["consistent"] else "discordant"
            k = (vA.config == config) & (vA.stream == stream)
            vA.loc[k, "n_consistent"] = int(vA.loc[k, "n_consistent"].iloc[0]) - int(was) + int(b["consistent"])
            vA.loc[k, "verdict"] = ev.level_a_verdict(int(vA.loc[k, "n_consistent"].iloc[0]))
    return rA, vA


# ------------------------------------------------------------------------------------------------ Level D operators
def dept_conc(df: pd.DataFrame, key: str, types: list[str], weighting: str) -> np.ndarray:
    """Concentration of a department in every trajectory: flow-weighted (1000 * sum of COD / sum of volume of the events, the frozen
    comparison) or time-sampled (arithmetic mean of the hourly concentration of the department stream over the hours with discharge)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if weighting == "flow-weighted":
            M = sum(df[f"M_{t}"] for t in types); V = sum(df[f"V_{t}"] for t in types)
            return np.where(V > 0, 1000.0 * M / V, np.nan)
        return df[f"ts_{key}"].to_numpy(float)


def level_d_operators(stride: int, processes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    hq = ev.hubert_mixture_quantiles()
    rows, rows_f = [], []
    for config in CONFIGS:
        thetas, _ = mc.outer_draws(config, K, BASE); sps = mc.structural_draws(config, K, BASE)
        t0 = time.perf_counter()
        df = pd.DataFrame(_run(_task_types, [(config, k, R, thetas[k], sps[k], BASE) for k in range(0, K, stride)], processes))
        print(f"[types {config}] {len(df)} trajectories in {time.perf_counter() - t0:.1f} s", flush=True)
        hub = [ev.verdict_scalar(float(q), df[f"pack_{n}"].to_numpy(float))["consistent"] for q, n in zip(hq, ("P5", "P50", "P95"))]
        for weighting in ("flow-weighted", "time-sampled"):
            for fk, ft in FERM.items():
                for rk, rt in RACK.items():
                    groups = {"brewhouse": ("BREW", BREW), "fermentation_house": (fk.split()[0], ft), "racking_kegging": (rk.split()[0], rt), "bottling": ("BOTT", BOTT)}
                    flags, dets = [], []
                    for dep, (gkey, types) in groups.items():
                        conc = dept_conc(df, gkey, types, weighting)
                        obs = ev.MIELCAREK_T1[dep][0]
                        v = ev.verdict_scalar(obs, conc)
                        flags.append(bool(v["consistent"]))
                        lo, hi = v["model_P2_5"], v["model_P97_5"]
                        # filtered fraction f = filtered/total COD in (0, 1]: the observed total COD is obs / f
                        f_lo, f_hi = obs / hi, obs / lo
                        f_range = "none (observed filtered COD already above the model band)" if f_lo > 1.0 else f"{max(f_lo, 0.0):.2f}-{min(f_hi, 1.0):.2f}"
                        dets.append(f"{dep}: obs {obs:.0f} vs {lo:.0f}-{hi:.0f} ({'ok' if flags[-1] else 'x'}); f needed {f_range}")
                        rows_f.append(dict(config=config, weighting=weighting, fermentation_house=fk, racking_kegging=rk, department=dep, observed_filtered_mgL=obs,
                                           model_P2_5=lo, model_P50=v["model_P50"], model_P97_5=hi, consistent_as_is=bool(v["consistent"]),
                                           filtered_fraction_needed=f_range,
                                           **{f"consistent_if_f={f:g}": bool(lo <= obs / f <= hi) for f in FILTERED_FRACTIONS}))
                    n_all = flags + hub
                    n_f = {f: sum(bool(lo_ <= o_ / f <= hi_) for (lo_, hi_, o_) in
                                  ((r["model_P2_5"], r["model_P97_5"], r["observed_filtered_mgL"]) for r in rows_f[-4:])) + sum(hub) for f in FILTERED_FRACTIONS}
                    rows.append(dict(config=config, weighting=weighting, fermentation_house=fk, racking_kegging=rk, n_consistent_of_7=int(sum(n_all)),
                                     verdict=ev.level_verdict(int(sum(n_all)), 7), departments_consistent=int(sum(flags)),
                                     **{f"n_consistent_of_7_if_f={f:g}": n_f[f] for f in FILTERED_FRACTIONS},
                                     **{f"verdict_if_f={f:g}": ev.level_verdict(n_f[f], 7) for f in FILTERED_FRACTIONS}, detail=" | ".join(dets)))
    return pd.DataFrame(rows), pd.DataFrame(rows_f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=rv.DEFAULT_PROCESSES)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--stage", choices=["all", "levelD", "structures"], default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    obs = ev.read_wusiman(DATA); xobs = ev.xu_observed_stats(ev.read_xu(DATA))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
    if a.stage in ("all", "levelD"):
        dD, dF = level_d_operators(a.stride, a.processes)
        dD.to_csv(OUT / "observation_level_D_operators.csv", index=False)
        dF.to_csv(OUT / "observation_level_D_filtered_fraction.csv", index=False)
        print(dD[["config", "weighting", "fermentation_house", "racking_kegging", "n_consistent_of_7", "verdict", "departments_consistent"]].to_string())
    if a.stage in ("all", "structures"):
        vA, mA, vB, b5, iB, mB, samp = structures_and_b5(a.stride, a.processes, obs, xobs)
        vA.to_csv(OUT / "observation_structures_level_A.csv", index=False)
        mA.to_csv(OUT / "observation_structures_level_A_metrics.csv", index=False)
        vB.to_csv(OUT / "observation_structures_level_B.csv", index=False)
        iB.to_csv(OUT / "observation_structures_level_B_implied.csv", index=False)
        mB[["structure", "config", "stream", "metric", "observed", "model_P2_5", "model_P50", "model_P97_5", "status"]].to_csv(
            OUT / "observation_structures_level_B_metrics.csv", index=False)
        b5.to_csv(OUT / "observation_B5_window_mean.csv", index=False)
        samp["level_B"].to_csv(OUT / "observation_sampling_level_B.csv", index=False)
        samp["level_B_metrics"].to_csv(OUT / "observation_sampling_level_B_metrics.csv", index=False)
        samp["mean"].to_csv(OUT / "observation_sampling_B5_mean.csv", index=False)
        samp["composites"].to_csv(OUT / "observation_sampling_composites.csv", index=False)
        print(vA.to_string()); print(vB.to_string()); print(b5.to_string())


if __name__ == "__main__":
    main()
