# Author: Ketney Otto
"""Regenerate the representative trajectories and the figures of the study from the code and the results.

Usage: python model/make_figures.py [--out DIR] [--only fig2 fig3 fig4 fig5 fig6 fig7 figS2 figS3 figS4 figS5 figS6]
       python model/make_figures.py --representative      # re-run the representative trajectories first

* `representative()` re-runs the representative trajectory of every configuration (nominal parameters, seed
  SeedSequence([20261215, configuration, 0, 0]), reference structure M0) and writes
  results/Aggregated/representative_{events,cycles,series}_<config>.csv (used by Figure 3 and Figure S2).
* The figure functions (model/figures/*.py) read results/Statistical, results/Benchmarking, results/Sensitivity and
  results/Aggregated. Figures 1 (conceptual schematic) and S1 (data landscape) are not drawn from simulation results.
Figures are written as 600-dpi PNG files. Font: Fira Sans (SIL OFL), looked up in the directory given by the
environment variable SBREW_FONT_DIR, otherwise DejaVu Sans is used.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

from sbrew import params, simulate           # noqa: E402
from sbrew.events import AREA, TYPES         # noqa: E402

RES = ROOT / "results"
REP_SCENARIOS = ["S0", "S2", "S3", "S6", "S8", "S9", "S11"]
CFG_ID = {"B1": 1, "B2": 2, "B3": 3}


def representative(configs=("B1", "B2", "B3")):
    """Representative trajectories: nominal parameters, seed index 0, reference structure."""
    out_dir = RES / "Aggregated"; out_dir.mkdir(parents=True, exist_ok=True)
    th = params.nominal()
    for c in configs:
        o = simulate.run(c, th, np.random.SeedSequence([20261215, CFG_ID[c], 0, 0]), scenarios=REP_SCENARIOS, keep_series=True)
        e = o["S0"]["_events"]
        names = np.array(TYPES)[e["typ"].astype(int)]
        pd.DataFrame(dict(t0=e["t0"], dur=e["dur"], V=e["V"], M=e["M"], typ=e["typ"], type=names,
                          area=[AREA[n] for n in names], Mu=e["Mu"])).to_csv(out_dir / f"representative_events_{c}.csv", index=False)
        cyc = pd.DataFrame(o["_meta"]["cycles"], columns=["tank", "t_first_cast", "t_full", "t_yeast1", "t_yeast2", "t_transfer", "t_cip", "t_free"])
        cyc.to_csv(out_dir / f"representative_cycles_{c}.csv", index=False)
        dt = o["S0"]["_dt"]
        ser = {"t_h": np.arange(len(o["S0"]["_Q"])) * dt}
        for s in REP_SCENARIOS:
            ser[f"Q_{s}_m3"] = o[s]["_Q"]; ser[f"L_{s}_kg"] = o[s]["_L"]
        pd.DataFrame(ser).to_csv(out_dir / f"representative_series_{c}.csv", index=False)


FIGURES = {
    "fig2": ("fig_benchmark_decoupling", "fig2", "Figure2_verification_benchmarking.png"),
    "fig3": ("fig_dynamics", "fig3", "Figure3_temporal_dynamics.png"),
    "fig4": ("fig_benchmark_decoupling", "fig4", "Figure4_decoupling.png"),
    "fig5": ("fig_exceedance_structure", "fig5", "Figure5_exceedance_masking.png"),
    "fig6": ("fig_exceedance_structure", "fig6", "Figure6_structural_uncertainty.png"),
    "fig7": ("fig_external_validation", "fig7", "Figure7_industrial_temporal_validation.png"),
    "figS6": ("fig_external_validation", "figS6", "FigureS6_observed_series.png"),
    "figS2": ("fig_dynamics", "figS2", "FigureS2_discrete_events.png"),
    "figS3": ("fig_supplementary", "figS3", "FigureS3_scenario_performance.png"),
    "figS4": ("fig_supplementary", "figS4", "FigureS4_sensitivity.png"),
    "figS5": ("fig_supplementary", "figS5", "FigureS5_robustness.png"),
}


def render(out_dir, only=None):
    import importlib
    sys.path.insert(0, str(ROOT / "model" / "figures"))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for key in (only or FIGURES):
        mod, fn, name = FIGURES[key]
        getattr(importlib.import_module(mod), fn)(str(ROOT), str(out_dir / name))
        print("written", out_dir / name)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "figures_out"))
    ap.add_argument("--only", nargs="*", default=None, choices=list(FIGURES))
    ap.add_argument("--representative", action="store_true", help="re-run the representative trajectories first")
    a = ap.parse_args()
    if a.representative:
        representative()
    render(a.out, a.only)
