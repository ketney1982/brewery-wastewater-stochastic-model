# Author: Ketney Otto
"""Baseline flow peaking and departmental volumes for comparison with the BREF (Section 4.3.4, Table 4.2).
Design: K = 100 x R = 10 (same draws as ref100), S0 only.
Output: results/Benchmarking/flow_peaks.parquet"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

from sbrew import monte_carlo, params   # noqa: E402
from sbrew.events import AREA, T, TYPES, generate   # noqa: E402
from sbrew.profiles import bin_rect     # noqa: E402

PAR = params.load_yaml("parameters.yaml"); BR = params.load_yaml("breweries.yaml")


def one(a):
    cfg, k, r, th, base = a
    seed = np.random.SeedSequence([base, monte_carlo.CFG_ID[cfg], k + 1, r])
    sim = PAR["simulation"]; dt = sim["dt_min"] / 60.0
    H = 24.0 * (sim["warmup_d"] + sim["horizon_d"]); n = int(round(H / dt)); w0 = int(round(24 * sim["warmup_d"] / dt))
    ev = generate(BR[cfg], th, seed, PAR, H)
    V = (ev.Vw + ev.Vp) * 0.1
    Q = bin_rect(ev.t0, ev.dur, V, n, dt)[w0:]
    Qh = Q[: len(Q) // 4 * 4].reshape(-1, 4).sum(1)
    inwin = (ev.t0 >= 24 * sim["warmup_d"])
    tr = ev.transfers; beer = tr[tr[:, 0] >= 24 * sim["warmup_d"], 1].sum()
    out = dict(config=cfg, k=k, r=r, Qmax15_over_mean=Q.max() / Q.mean(), Qmaxh_over_mean=Qh.max() / Qh.mean(),
               Qp99h_over_mean=np.percentile(Qh, 99) / Qh.mean())
    for area in ["brewhouse", "fermentation", "cellar", "packaging", "utilities"]:
        m = np.isin(ev.typ, [T[t] for t in TYPES if AREA[t] == area]) & inwin
        out[f"V_{area}_m3_per_hL"] = V[m].sum() / beer
    return out


if __name__ == "__main__":
    base = 20261215; K, R = 100, 10; rows = []
    for c in ["B1", "B2", "B3"]:
        th, _ = monte_carlo.outer_draws(c, K, base)
        with monte_carlo.mp_context().Pool(monte_carlo.n_processes()) as pool:
            rows += pool.map(one, [(c, k, r, th[k], base) for k in range(K) for r in range(R)], chunksize=20)
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / "results" / "Benchmarking" / "flow_peaks.parquet", index=False)
    print(df.groupby("config").quantile([0.025, 0.5, 0.975]).round(3).T.to_string())
