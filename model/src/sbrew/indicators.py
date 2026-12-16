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


def exceedance_many(L: np.ndarray, dt: float, rates, per_day: int) -> list:
    """`[exceedance(L, dt, r, per_day) for r in rates]` with the work that does not depend on the capacity
    (daily means, reshaping) done once and the comparisons done for all capacities in one array operation.
    Counts of boolean arrays are exact integers, so every returned value is bit-identical to the one returned
    by `exceedance` (tests/test_performance.py); the key order of the dictionaries is the same."""
    rates = np.asarray(list(rates), dtype=float)
    nr = len(rates)
    caps = rates * dt
    nd = len(L) // per_day
    m = nd * per_day
    exc = L[None, :] > caps[:, None]                           # (nr, n)
    B = exc[:, :m].reshape(nr, nd, per_day).any(axis=2)        # (nr, nd) at least one sub-daily exceedance
    daymean = L[:m].reshape(nd, per_day).sum(axis=1) / (per_day * dt)
    A = daymean[None, :] <= rates[:, None]                     # day appears compliant on its daily mean
    n_exc = np.count_nonzero(exc, axis=1)
    n_B = np.count_nonzero(B, axis=1)
    AB = A & B
    n_AB = np.count_nonzero(AB, axis=1)
    n_A = np.count_nonzero(A, axis=1)
    n = exc.shape[1]
    eol_all = np.maximum(0.0, L[None, :] - caps[:, None]).sum(axis=1)   # row sums: same pairwise order as the 1-D sum (tested)
    out = []
    for i in range(nr):
        eol = float(eol_all[i])
        out.append(dict(TCEP_int=float(n_exc[i] / n), TCEP_day=float(n_B[i] / nd), TCEP_traj=float(n_exc[i] > 0),
                        exc_hours=float(float(n_exc[i]) * dt), EOL=eol, TRMI=float(n_AB[i] / nd),
                        P_B_given_A=float(n_AB[i] / n_A[i]) if n_A[i] else np.nan,
                        daymean_exc=float((nd - n_A[i]) / nd)))
    return out
