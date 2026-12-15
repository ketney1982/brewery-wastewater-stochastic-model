"""Attribution of short-term load peaks to source areas (H2), baseline S0.

For each trajectory: share of fermentation-cellar COD in (i) all load, (ii) intervals above the
trajectory's 95th load percentile, (iii) intervals exceeding 2 x mean load; and the same shares of
flow. Design: K = 100 outer draws (same Latin hypercube as the robustness reference run) x R = 10.
Output: results/Statistical/peak_attribution.parquet
"""
import multiprocessing as mp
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
    out = dict(config=cfg, k=k, r=r)
    L = {}; Q = {}
    for area in ["fermentation", "brewhouse", "cellar", "packaging", "utilities"]:
        m = np.isin(ev.typ, [T[t] for t in TYPES if AREA[t] == area])
        L[area] = bin_rect(ev.t0[m], ev.dur[m], ev.M[m], n, dt)[w0:]
        Q[area] = bin_rect(ev.t0[m], ev.dur[m], V[m], n, dt)[w0:]
    Lt = sum(L.values()); Qt = sum(Q.values())
    p95 = Lt > np.percentile(Lt, 95); exc = Lt > 2.0 * Lt.mean()
    for area in L:
        out[f"Lshare_all_{area}"] = L[area].sum() / Lt.sum()
        out[f"Lshare_p95_{area}"] = L[area][p95].sum() / Lt[p95].sum()
        out[f"Lshare_exc2_{area}"] = L[area][exc].sum() / Lt[exc].sum() if exc.any() else np.nan
        out[f"Qshare_all_{area}"] = Q[area].sum() / Qt.sum()
        out[f"Qshare_p95_{area}"] = Q[area][p95].sum() / Qt[p95].sum()
    # share of P95 intervals in which a fermentation event is discharging at all
    out["frac_p95_with_ferm"] = float((L["fermentation"][p95] > 0).mean())
    return out


if __name__ == "__main__":
    base = 20261215; K, R = 100, 10
    rows = []
    for c in ["B1", "B2", "B3"]:
        th, _ = monte_carlo.outer_draws(c, K, base)
        with mp.get_context("fork").Pool(2) as pool:
            rows += pool.map(one, [(c, k, r, th[k], base) for k in range(K) for r in range(R)], chunksize=20)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "Statistical"; out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "peak_attribution.parquet", index=False)
    print(df.groupby("config")[[c for c in df.columns if "fermentation" in c] + ["frac_p95_with_ferm"]].median().round(3).to_string())
