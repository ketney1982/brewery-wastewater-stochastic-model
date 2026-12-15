"""Independent aggregated benchmarking of the baseline (S0) against reserved plant-level data.

Only statistics that correspond to what each source reports are compared (annual specific water
use, mean concentration of composite samples, coefficient of variation of composites, weekday /
weekend flow ratio). Observed values come from data/Extracted/extracted_data.csv. No value of
these sources was used to set model parameters (except PETE2022 grain water, declared).
The model is NOT recalibrated on these data.

Output: results/Benchmarking/benchmark_results.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "Raw_Simulation"

BENCH = [
    # id, source, record, config, model_column, observed, note
    ("BM01", "PETE2022", "R001", "B1", "SFWC", 12.8, "annual specific freshwater use, microbrewery"),
    ("BM02", "PETE2022", "R002", "B1", "SWWG", 10.8, "annual specific wastewater discharge, microbrewery"),
    ("BM03", "NYDR2025", "R029", "B3", "SFWC", 5.59, "annual specific water use, 1.37 Mhl/yr brewery"),
    ("BM04", "WUSI2021", "R031", "B1", "mean_grab4", 3647.0, "mean of daily 4-grab composites, craft brewery"),
    ("BM05", "WUSI2021", "R031", "B2", "mean_grab4", 3647.0, "same observation against B2"),
    ("BM06", "WUSI2021", "R031", "B1", "CV_grab4", 2031.0 / 3647.0, "CV of daily 4-grab composites"),
    ("BM07", "WUSI2021", "R031", "B2", "CV_grab4", 2031.0 / 3647.0, "same observation against B2"),
    ("BM08", "WUSI2021", "R032", "B1", "weekend_weekday_Q", (12.09 + 9.23) / 2 / ((45.46 + 51.49 + 48.04 + 44.51 + 39.33) / 5), "weekend/weekday mean daily flow"),
    ("BM09", "WUSI2021", "R032", "B2", "weekend_weekday_Q", (12.09 + 9.23) / 2 / ((45.46 + 51.49 + 48.04 + 44.51 + 39.33) / 5), "same observation against B2"),
    ("BM10", "SHUM2024", "R034", "B3", "mean_comp8h", 4928.1, "mean raw-wastewater COD, 3 composites per 24 h"),
    ("BM11", "SHUM2024", "R034", "B3", "CV_comp8h", 1112.2 / 4928.1, "CV of raw-wastewater COD composites"),
    ("BM12", "KHUM2022", "R036", "B2", "mean_grab4", 7687.0, "mean of daily composites (TCOD); n about 14"),
    ("BM13", "KHUM2022", "R036", "B3", "mean_grab4", 7687.0, "same observation against B3"),
]

if __name__ == "__main__":
    out = ROOT / "results" / "Benchmarking"
    out.mkdir(parents=True, exist_ok=True)
    data = {c: pd.read_parquet(RAW / f"mc_main_{c}.parquet").query("scenario == 'S0'") for c in ["B1", "B2", "B3"]}
    rows = []
    for bid, src, rec, cfg, col, obs, note in BENCH:
        x = data[cfg][col].to_numpy()
        x = x[np.isfinite(x)]
        lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
        rows.append(dict(benchmark_id=bid, source=src, record=rec, config=cfg, statistic=col, observed=obs,
                         model_median=med, model_P2_5=lo, model_P97_5=hi, within_95PI=bool(lo <= obs <= hi),
                         percentile_of_observed=float((x < obs).mean() * 100), ratio_median_to_obs=med / obs,
                         n_trajectories=len(x), note=note))
    # normative benchmark: BAT indicative specific discharge 0.15-0.50 m3/hL = 1.5-5.0 hL/hL
    for c, d in data.items():
        x = d["SWWG"].to_numpy()
        rows.append(dict(benchmark_id=f"BM_BAT_{c}", source="EU2019", record="R028", config=c, statistic="SWWG",
                         observed=np.nan, model_median=np.median(x), model_P2_5=np.percentile(x, 2.5),
                         model_P97_5=np.percentile(x, 97.5), within_95PI=np.nan,
                         percentile_of_observed=float(((x >= 1.5) & (x <= 5.0)).mean() * 100),
                         ratio_median_to_obs=np.nan, n_trajectories=len(x),
                         note="share (%) of trajectories within BAT indicative range 1.5-5.0 hL/hL"))
    pd.DataFrame(rows).to_csv(out / "benchmark_results.csv", index=False)
    print(pd.DataFrame(rows)[["benchmark_id", "config", "statistic", "observed", "model_median", "model_P2_5",
                              "model_P97_5", "within_95PI", "percentile_of_observed"]].to_string())
