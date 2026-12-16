# Author: Ketney Otto
"""Attribution of short-term load peaks to source areas (H2), baseline S0, under the reference model and
the structural alternatives M1-M4 (audit J.5).

The unrepresented COD of M1/M4 is attributed to the area "unrepresented" by its recorded origin, not to the area of
the event that releases it. Attribution is made at the point of discharge from the production areas (before end-of-pipe
equalisation). Under M2 each area's load is routed through the same linear collection reservoir,
which is linear, so the area loads act as conserved numerical tracers and the shares refer to the
inlet of the treatment plant. For each trajectory: share of each area in (i) all load, (ii) intervals
above the trajectory's 95th load percentile, (iii) intervals exceeding 2 x mean load.
Design: K = 100 outer draws x R = 10 per structure.
Output: results/Statistical/peak_attribution.parquet
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

from sbrew import monte_carlo, params, simulate   # noqa: E402
from sbrew.equalization import linear_reservoir   # noqa: E402
from sbrew.events import AREA, T, TYPES           # noqa: E402
from sbrew.profiles import bin_rect               # noqa: E402

PAR = params.load_yaml("parameters.yaml")
AREAS = ["fermentation", "brewhouse", "cellar", "packaging", "utilities", "unrepresented"]


def one(a):
    cfg, k, r, th, sp, structure, base = a
    st = simulate.STRUCTURES[structure]
    sp = dict(extra_cod_factor=sp["extra_cod_factor"] if st.get("extra") else 0.0,
              extra_intermittent=sp["extra_intermittent"], atten_tau_h=sp["atten_tau_h"] if st.get("atten") else 0.0)
    seed = np.random.SeedSequence([base, monte_carlo.CFG_ID[cfg], k + 1, r])
    sim = PAR["simulation"]; dt = sim["dt_min"] / 60.0
    H = 24.0 * (sim["warmup_d"] + sim["horizon_d"]); n = int(round(H / dt)); w0 = int(round(24 * sim["warmup_d"] / dt))
    ev = simulate.build_events(cfg, th, seed, structure, sp, H)
    V = (ev.Vw + ev.Vp) * 0.1
    out = dict(config=cfg, k=k, r=r, structure=structure)
    L = {}; Q = {}
    for area in AREAS:
        m = np.isin(ev.typ, [T[t] for t in TYPES if AREA[t] == area])
        # the origin of the COD decides the area: represented COD by the type of the releasing event, unrepresented
        # COD (structure M1) by its recorded origin, even when it is released together with a cleaning event (audit R01)
        if area == "unrepresented":
            l = bin_rect(ev.t0, ev.dur, ev.Mu, n, dt)
        else:
            l = bin_rect(ev.t0[m], ev.dur[m], ev.Mrep[m], n, dt)
        q = bin_rect(ev.t0[m], ev.dur[m], V[m], n, dt)
        if sp["atten_tau_h"] > 0:
            l = linear_reservoir(l, sp["atten_tau_h"], dt); q = linear_reservoir(q, sp["atten_tau_h"], dt)
        L[area] = l[w0:]; Q[area] = q[w0:]
    Lt = sum(L.values()); Qt = sum(Q.values())
    p95 = Lt > np.percentile(Lt, 95); exc = Lt > 2.0 * Lt.mean()
    for area in AREAS:
        out[f"Lshare_all_{area}"] = L[area].sum() / Lt.sum()
        out[f"Lshare_p95_{area}"] = L[area][p95].sum() / Lt[p95].sum()
        out[f"Lshare_exc2_{area}"] = L[area][exc].sum() / Lt[exc].sum() if exc.any() else np.nan
        out[f"Qshare_all_{area}"] = Q[area].sum() / Qt.sum()
        out[f"Qshare_p95_{area}"] = Q[area][p95].sum() / Qt[p95].sum()
    out["frac_p95_with_ferm"] = float((L["fermentation"][p95] > 0).mean())
    return out


if __name__ == "__main__":
    base = 20261215; K, R = 100, 10
    rows = []
    for c in ["B1", "B2", "B3"]:
        th, _ = monte_carlo.outer_draws(c, K, base)
        sps = monte_carlo.structural_draws(c, K, base)
        for structure in ["M0", "M1", "M2", "M3", "M4"]:
            with monte_carlo.mp_context().Pool(monte_carlo.n_processes()) as pool:
                rows += pool.map(one, [(c, k, r, th[k], sps[k], structure, base) for k in range(K) for r in range(R)], chunksize=20)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "Statistical"; out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "peak_attribution.parquet", index=False)
    print(df.groupby(["config", "structure"])[["Lshare_all_fermentation", "Lshare_p95_fermentation"]].median().round(3).to_string())
