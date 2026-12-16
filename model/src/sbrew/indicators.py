# Author: Ketney Otto
"""Environmental performance and pollution-risk indicators.

All quantities refer to the analysis window (after warm-up). Q in m3 per interval, L in kg COD
per interval, dt in h. Concentration is defined only for Q > 0 (never replaced by zero).
"""
from __future__ import annotations

import numpy as np


def conc_mgL(L: np.ndarray, Q: np.ndarray) -> np.ndarray:
    out = np.full_like(L, np.nan, dtype=float)
    m = Q > 0
    out[m] = 1000.0 * L[m] / Q[m]          # kg/m3 -> mg/L
    return out


def aggregate(x: np.ndarray, k: int) -> np.ndarray:
    n = len(x) // k
    return x[: n * k].reshape(n, k).sum(axis=1)


def tpaf(L: np.ndarray, k: int = 1) -> float:
    a = aggregate(L, k) if k > 1 else L
    m = a.mean()
    return float(np.percentile(a, 95) / m) if m > 0 else np.nan


def exceedance(L: np.ndarray, dt: float, Lcap_rate: float, per_day: int) -> dict:
    """TCEP, EOL and TRMI for an organic capacity Lcap_rate (kg COD/h)."""
    cap = Lcap_rate * dt
    exc = L > cap
    nd = len(L) // per_day
    E = exc[: nd * per_day].reshape(nd, per_day)
    daymean = L[: nd * per_day].reshape(nd, per_day).sum(axis=1) / (per_day * dt)
    A = daymean <= Lcap_rate                    # day appears compliant on its daily mean
    B = E.any(axis=1)                           # at least one sub-daily exceedance that day
    return dict(TCEP_int=float(exc.mean()), TCEP_day=float(B.mean()), TCEP_traj=float(exc.any()),
                exc_hours=float(exc.sum() * dt), EOL=float(np.maximum(0.0, L - cap).sum()),
                TRMI=float((A & B).mean()), P_B_given_A=float((A & B).sum() / A.sum()) if A.sum() else np.nan,
                daymean_exc=float((~A).mean()))
