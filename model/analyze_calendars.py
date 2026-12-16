# Author: Ketney Otto
"""Alternative operating calendars (model/config/calendars.yaml): robustness of the scenario effects, of the ranking of the
scenarios and of the integrated scenarios S10 and S11 to the timing of production, cellar work and packaging.

Each calendar was run under the reference structure M0 and under the structure M4 (K = 200, R = 10), with the parameter draws,
structural draws and seeds of the structural experiment (tags struct_M0 and struct_M4, the reference calendar); only the
calendar changes. Scenario effects are paired within a calendar (scenario against S0 of the same trajectory).

Outputs (results/Statistical):
  calendar_levels.csv                  baseline (S0) levels by calendar, structure and configuration, with the ratio to the reference calendar
  calendar_effects.csv                 paired scenario effects by calendar, structure and configuration
  calendar_decisions.csv               share of trajectories in which S10 and S11 improve water, load and excess load together
                                       (criterion of the decision-robustness analysis: reduction of SFWC, SCL and EOL_C by more than 1 %)
                                       and the best scenario for each indicator
  calendar_integrated_failure_modes.csv  same format as integrated_failure_modes.csv (failure modes of S10 and S11), by calendar and structure
"""
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_integrated as ai

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "Raw_Simulation"
OUT = ROOT / "results" / "Statistical"
CALENDARS = ["weekend_cellar", "compressed_week", "short_shifts"]
STRUCTURES = ["M0", "M4"]
CONFIGS = ["B1", "B2", "B3"]
TOL = 0.01
LEVELS = ["beer_hL", "SFWC", "SCL", "FWCOD", "TPAF15", "TPAF60", "TCEP_day_k2.0", "C_TCEP_day_k2.0", "TRMI_k2.0",
          "Qmaxh_over_mean", "postponed_brews"]
EFFECTS = [("S3", "FWCOD", "rel"), ("S3", "SCL", "rel"), ("S6", "SCL", "rel"), ("S7", "SCL", "rel"), ("S8", "TPAF15", "rel"),
           ("S9", "TPAF15", "rel"), ("S9", "C_EOL_k2.0", "rel"), ("S9", "C_TCEP_day_k2.0", "diff"), ("S10", "SFWC", "rel"),
           ("S10", "SCL", "rel"), ("S10", "C_EOL_k2.0", "rel"), ("S11", "SFWC", "rel"), ("S11", "SCL", "rel"),
           ("S11", "C_EOL_k2.0", "rel"), ("S6", "TRMI_k2.0", "diff")]
RANK_IND = ["SFWC", "SCL", "FWCOD", "TPAF15", "C_TCEP_day_k2.0", "C_EOL_k2.0"]


def read_raw(tag: str, config: str, columns=None) -> pd.DataFrame:
    """Parquet of the run if it is present, otherwise the gzip-compressed CSV written by the export of run_all.py."""
    p = RAW / f"mc_{tag}_{config}.parquet"
    if p.exists():
        return pd.read_parquet(p, columns=columns)
    return pd.read_csv(RAW / f"mc_{tag}_{config}.csv.gz", usecols=columns)


def tag_of(calendar: str, structure: str) -> str:
    return f"struct_{structure}" if calendar == "base" else f"cal_{calendar}_{structure}"


def load(calendar: str, structure: str) -> pd.DataFrame:
    return pd.concat([read_raw(tag_of(calendar, structure), c) for c in CONFIGS], ignore_index=True)


def main():
    lv, ef, dec, fm = [], [], [], []
    ref_med = {}
    for structure in STRUCTURES:
        for cal in ["base"] + CALENDARS:
            df = load(cal, structure)
            base = df[df.scenario == "S0"].set_index(["config", "k", "r"])
            for c in CONFIGS:
                b0 = base.loc[c]
                for col in LEVELS:
                    if col not in b0:
                        continue
                    x = b0[col].to_numpy(float); x = x[np.isfinite(x)]
                    med = float(np.median(x))
                    if cal == "base":
                        ref_med[(structure, c, col)] = med
                    lv.append(dict(calendar=cal, structure=structure, config=c, indicator=col, median=med, mean=float(np.mean(x)),
                                   P2_5=float(np.percentile(x, 2.5)), P97_5=float(np.percentile(x, 97.5)),
                                   ratio_to_reference_calendar=med / ref_med[(structure, c, col)] if ref_med.get((structure, c, col)) else np.nan))
                for s, col, kind in EFFECTS:
                    cur = df[df.scenario == s].set_index(["config", "k", "r"]).loc[c][col]
                    x = (cur / b0[col] - 1.0) if kind == "rel" else (cur - b0[col])
                    x = x.to_numpy(float); x = x[np.isfinite(x)]
                    ef.append(dict(calendar=cal, structure=structure, config=c, scenario=s, indicator=col, kind=kind, median=float(np.median(x)),
                                   P2_5=float(np.percentile(x, 2.5)), P97_5=float(np.percentile(x, 97.5)), P_decrease=float(np.mean(x < 0))))
                med_s = df[df.config == c].groupby("scenario")[RANK_IND].median()
                for s in ("S10", "S11"):
                    cur = df[(df.config == c) & (df.scenario == s)].set_index(["k", "r"])
                    rel = {q: (cur[q] - b0[q]) / b0[q].where(b0[q].abs() > 1e-12) for q in ["SFWC", "SCL", "C_EOL_k2.0"]}
                    allimp = (rel["SFWC"] < -TOL) & (rel["SCL"] < -TOL) & (rel["C_EOL_k2.0"].fillna(0) < -TOL)
                    dec.append(dict(calendar=cal, structure=structure, config=c, scenario=s, P_all_three=float(allimp.mean())))
                for q in RANK_IND:
                    dec.append(dict(calendar=cal, structure=structure, config=c, scenario="best", indicator=q,
                                    best_scenario=med_s[q].drop("S0").idxmin()))
            fm += [dict(calendar=cal, **r) for r in ai.rows_for(df[ai.COLS].copy(), f"{cal} ({structure})")]
    pd.DataFrame(lv).to_csv(OUT / "calendar_levels.csv", index=False)
    pd.DataFrame(ef).to_csv(OUT / "calendar_effects.csv", index=False)
    pd.DataFrame(dec).to_csv(OUT / "calendar_decisions.csv", index=False)
    pd.DataFrame(fm).to_csv(OUT / "calendar_integrated_failure_modes.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    d = pd.DataFrame(dec)
    print(d[d.scenario.isin(["S10", "S11"])].pivot_table(index=["structure", "calendar"], columns=["scenario", "config"], values="P_all_three").round(3).to_string())
    b = d[d.scenario == "best"].pivot_table(index=["structure", "calendar", "indicator"], columns="config", values="best_scenario", aggfunc="first")
    print(b.to_string())
    e = pd.DataFrame(ef)
    print(e[(e.indicator.isin(["SFWC", "SCL", "FWCOD", "C_EOL_k2.0"])) & e.scenario.isin(["S3", "S9", "S10", "S11"])]
          .pivot_table(index=["scenario", "indicator", "structure", "calendar"], columns="config", values="median").round(3).to_string())
    print(pd.DataFrame(lv).query("indicator in ['beer_hL','TPAF15','TCEP_day_k2.0','postponed_brews']")
          .pivot_table(index=["indicator", "structure", "calendar"], columns="config", values="median").round(3).to_string())


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
