# Author: Ketney Otto
"""Structural robustness: compare key effects between the reference run (ref100: K = 100, R = 10)
and runs that change one assumption (same parameter draws and random streams).
Output: results/Statistical/robustness.csv"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "Raw_Simulation"
TAGS = {"ref100": "Reference (15 min, base mechanism)", "dt5": "Time step 5 min", "dt30": "Time step 30 min",
        "dt60": "Time step 60 min", "durprop": "Durations proportional to volume", "beta05": "CIP COD co-reduction 50 %",
        "firstflush": "First-flush mass profile", "triangular": "Triangular priors", "comonotonic": "Comonotonic losses",
        "eq025": "Equalisation 0.25 d", "eq100": "Equalisation 1.0 d"}
EFFECTS = [("S2", "FWCOD", "rel"), ("S2", "TPAF60", "rel"), ("S2", "POLR", "rel"), ("S2", "SCL", "rel"), ("S6", "SCL", "rel"),
           ("S7", "SCL", "rel"), ("S9", "TPAF60", "rel"), ("S9", "EOL_k2.0", "rel"), ("S9", "TCEP_day_k2.0", "diff"),
           ("S9", "C_TCEP_day_k2.0", "diff"), ("S0", "TPAF60", "level"), ("S0", "TCEP_day_k2.0", "level"),
           ("S0", "C_TCEP_day_k2.0", "level"), ("S0", "TRMI_k2.0", "level"), ("S0", "FWCOD", "level"), ("S0", "SCL", "level"),
           ("S0", "TPAF_native", "level"), ("S0", "TPAF_day", "level"),
           ("S11", "EOL_k2.0", "rel")]
# TPAF60 (peaking factor of hourly loads) is used because it is defined for every time step tested (audit C16)


def eff(df, sc, ind, kind):
    b = df[df.scenario == "S0"].set_index(["k", "r"])[ind]
    if kind == "level":
        x = df[df.scenario == sc][ind].to_numpy()
    else:
        if sc not in set(df.scenario):
            return np.nan, np.nan, np.nan
        a = df[df.scenario == sc].set_index(["k", "r"])[ind]
        x = ((a / b - 1.0) if kind == "rel" else (a - b)).to_numpy()
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [50, 2.5, 97.5]))


if __name__ == "__main__":
    rows = []
    for tag, lab in TAGS.items():
        for c in ["B1", "B2", "B3"]:
            p = RAW / f"mc_{tag}_{c}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            for sc, ind, kind in EFFECTS:
                if sc not in set(df.scenario):
                    continue
                m, lo, hi = eff(df, sc, ind, kind)
                rows.append(dict(tag=tag, label=lab, config=c, scenario=sc, indicator=ind, kind=kind, median=m, P2_5=lo, P97_5=hi))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "Statistical" / "robustness.csv", index=False)
    print(out.pivot_table(index=["scenario", "indicator", "kind"], columns=["tag"], values="median",
                          aggfunc="median").round(3).to_string())
