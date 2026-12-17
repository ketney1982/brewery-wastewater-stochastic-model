# Author: Ketney Otto
"""Aggregated benchmarking of the baseline (S0) against reserved plant-level data (main set) and against
data obtained after the first simulations (supplementary set, decision D48), for the reference model
M0 (main run) and for the structural alternatives M1-M4 (paired runs, K = 200, R = 10).

Only statistics that correspond to what each source reports are compared:
  specific water use / wastewater ratio reported for a year or half-year -> SFWC, SWWG of the 90-day window (periods differ)
  daily composites of 4 grabs 6 h apart (WUSI2021) -> mean_grab4, CV_grab4
  three 8-h composites per day (SHUM2024)       -> mean_comp8h, CV_comp8h
  daily composite samples (KHUM2022)            -> mean_comp24h (flow-weighted daily mean); the
                                                   published SD (20.30 mg/L with a range of
                                                   3447-11813 mg/L) is not used because it cannot
                                                   describe the reported range (audit C10)
  weekday/weekend daily flow (WUSI2021)         -> weekend_weekday_Q
  influent held ~1.5 d in holding tanks, twice-weekly samples (CHEN2022) -> FWCOD (the mean is
                                                   not changed by mixing) and CV_daily_held36h (daily
                                                   concentration after a 36-h mixed tank) (audit C11)
  peak flow 2.5-3.5 x average (BREF2019)        -> Qmaxh_over_mean (range: consistent = overlap)
  departmental specific wastewater (BREF2019 Table 4.2) -> V_share_area x generated volume / beer
The model is NOT recalibrated on these data.
Output: results/Benchmarking/benchmark_results.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "Raw_Simulation"
OUT = ROOT / "results" / "Benchmarking"

WK = (12.09 + 9.23) / 2 / ((45.46 + 51.49 + 48.04 + 44.51 + 39.33) / 5)
POINT = [  # id, set, source, record, config, column, observed, note
    ("BM01", "main", "PETE2022", "R001", "B1", "SFWC", 12.8, "specific freshwater use, microbrewery (first half of 2018)"),
    ("BM02", "main", "PETE2022", "R002", "B1", "SWWG", 10.8, "specific wastewater discharge, microbrewery (first half of 2018)"),
    ("BM03", "main", "NYDR2025", "R029", "B3", "SFWC", 5.59, "annual specific water use, 1.37 Mhl/yr brewery"),
    ("BM04", "main", "WUSI2021", "R031", "B1", "mean_grab4", 3647.0, "mean of daily 4-grab composites, craft brewery"),
    ("BM05", "main", "WUSI2021", "R031", "B2", "mean_grab4", 3647.0, "same observation against B2"),
    ("BM06", "main", "WUSI2021", "R031", "B1", "CV_grab4", 2031.0 / 3647.0, "CV of daily 4-grab composites"),
    ("BM07", "main", "WUSI2021", "R031", "B2", "CV_grab4", 2031.0 / 3647.0, "same observation against B2"),
    ("BM08", "main", "WUSI2021", "R032", "B1", "weekend_weekday_Q", WK, "weekend/weekday mean daily flow"),
    ("BM09", "main", "WUSI2021", "R032", "B2", "weekend_weekday_Q", WK, "same observation against B2"),
    ("BM10", "main", "SHUM2024", "R034", "B3", "mean_comp8h", 4928.1, "mean raw-wastewater COD, 3 composites per 24 h"),
    ("BM11", "main", "SHUM2024", "R034", "B3", "CV_comp8h", 1112.2 / 4928.1, "CV of raw-wastewater COD composites"),
    ("BM12", "main", "KHUM2022", "R036", "B2", "mean_comp24h", 7687.0, "mean of daily composites (TCOD), about 14 days"),
    ("BM13", "main", "KHUM2022", "R036", "B3", "mean_comp24h", 7687.0, "same observation against B3"),
    ("BM14", "supplementary", "DIRO2024", "R040", "B3", "SFWC", 5.59, "annual specific water use 2019"),
    ("BM15", "supplementary", "DIRO2024", "R041", "B3", "SFWC", 3.07, "annual specific water use 2023, after efficiency measures"),
    ("BM16", "supplementary", "CHEN2022", "R042", "B1", "FWCOD", 6761.0, "mean COD of held influent; ~30,000 hL/yr craft brewery"),
    ("BM17", "supplementary", "CHEN2022", "R042", "B1", "CV_daily_held36h", 2966.0 / 6761.0, "CV of held-influent samples"),
]
RANGE = [  # id, set, source, record, config, column, low, high, note
    ("BM18", "supplementary", "BREF2019", "R043", "B1", "Qmaxh_over_mean", 2.5, 3.5, "peak / average flow"),
    ("BM19", "supplementary", "BREF2019", "R043", "B2", "Qmaxh_over_mean", 2.5, 3.5, "peak / average flow"),
    ("BM20", "supplementary", "BREF2019", "R043", "B3", "Qmaxh_over_mean", 2.5, 3.5, "peak / average flow"),
    ("BM21", "supplementary", "BREF2019", "R044", "B2", "V_brewhouse", 0.01, 0.11, "Table 4.2 literature range (m3/hL)"),
    ("BM22", "supplementary", "BREF2019", "R044", "B2", "V_brewhouse", 0.03, 0.06, "Table 4.2 plant measurements (m3/hL)"),
    ("BM23", "supplementary", "BREF2019", "R044", "B2", "V_fermentation", 0.0, 0.07, "Table 4.2 literature range (m3/hL)"),
    ("BM24", "supplementary", "BREF2019", "R044", "B2", "V_fermentation", 0.01, 0.02, "Table 4.2 plant measurements (m3/hL)"),
    ("BM25", "supplementary", "BREF2019", "R044", "B2", "V_cellar", 0.01, 0.18, "Table 4.2 literature range, storage + filtering (m3/hL)"),
    ("BM26", "supplementary", "BREF2019", "R044", "B2", "V_cellar", 0.03, 0.07, "Table 4.2 plant measurements, storage + filtering (m3/hL)"),
]


def prep(df):
    for a in ["brewhouse", "fermentation", "cellar"]:
        df[f"V_{a}"] = df[f"V_share_{a}"] * df["gen_V_m3"] / df["beer_hL"]
    return df


def compare(data, structure):
    rows = []
    for bid, st, src, rec, cfg, col, obs, note in POINT:
        x = data[cfg][col].to_numpy(float); x = x[np.isfinite(x)]
        lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
        rows.append(dict(structure=structure, benchmark_id=bid, set=st, source=src, record=rec, config=cfg, statistic=col,
                         observed=obs, obs_low=np.nan, obs_high=np.nan, model_median=med, model_P2_5=lo, model_P97_5=hi,
                         consistent=bool(lo <= obs <= hi), percentile_of_observed=float((x < obs).mean() * 100),
                         ratio_obs_to_median=obs / med, n_trajectories=len(x), note=note))
    for bid, st, src, rec, cfg, col, a, b, note in RANGE:
        x = data[cfg][col].to_numpy(float); x = x[np.isfinite(x)]
        lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
        rows.append(dict(structure=structure, benchmark_id=bid, set=st, source=src, record=rec, config=cfg, statistic=col,
                         observed=np.nan, obs_low=a, obs_high=b, model_median=med, model_P2_5=lo, model_P97_5=hi,
                         consistent=bool(hi >= a and lo <= b), percentile_of_observed=float(((x >= a) & (x <= b)).mean() * 100),
                         ratio_obs_to_median=np.nan, n_trajectories=len(x), note=note))
    for c, d in data.items():     # normative: BAT indicative specific discharge 1.5-5.0 hL/hL
        x = d["SWWG"].to_numpy()
        rows.append(dict(structure=structure, benchmark_id=f"BM_BAT_{c}", set="normative", source="EU2019", record="R028",
                         config=c, statistic="SWWG", observed=np.nan, obs_low=1.5, obs_high=5.0, model_median=np.median(x),
                         model_P2_5=np.percentile(x, 2.5), model_P97_5=np.percentile(x, 97.5), consistent=np.nan,
                         percentile_of_observed=float(((x >= 1.5) & (x <= 5.0)).mean() * 100), ratio_obs_to_median=np.nan,
                         n_trajectories=len(x), note="share (%) of trajectories within the BAT indicative range"))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    sets = [("M0_main", "main")] + [(m, f"struct_{m}") for m in ["M0", "M1", "M2", "M3", "M4"]]
    for label, tag in sets:
        if not (RAW / f"mc_{tag}_B1.parquet").exists():
            continue
        data = {c: prep(pd.read_parquet(RAW / f"mc_{tag}_{c}.parquet").query("scenario == 'S0'")) for c in ["B1", "B2", "B3"]}
        rows += compare(data, label)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "benchmark_results.csv", index=False)
    pt = res[~res.benchmark_id.str.startswith("BM_BAT")].pivot_table(index="benchmark_id", columns="structure",
                                                                         values="consistent", aggfunc="first")
    print(pt.to_string())
    print(res[~res.benchmark_id.str.startswith("BM_BAT")].groupby(["structure", "set"]).consistent.agg(["sum", "count"]))
