# Author: Ketney Otto
"""Perfectly mixed storage tank without reaction (equalisation basin or high-strength holding tank).

Discrete-time mass balances over each interval dt (h), with inflow volume v_in[k] (m3) and COD
mass m_in[k] (kg) already integrated over the interval:

    V' = V + v_in;  M' = M + m_in;  C' = M'/V'           (mixing of the interval's inflow)
    out = min(V', q_set*dt)                              (controlled outflow at mixed concentration)
    V'' = V' - out; overflow = max(0, V'' - V_max)       (overflow leaves at mixed concentration)

This scheme conserves volume and COD mass exactly (checked in tests/test_equalization.py) and
never produces negative volumes. COD is not degraded (no reaction term).

Implementation note (performance, no change of the model): the recurrence is sequential and cannot be
vectorised, so the loop is available in two forms that execute the same double-precision operations in the
same order: `_mixed_tank_py` (reference, pure Python) and `_mixed_tank_jit` (Numba, no fast-math). The JIT
form is used when Numba is installed and the environment variable SBREW_NUMBA is not "0"; the two forms
return bit-identical arrays (tests/test_performance.py).
"""
from __future__ import annotations

import os

import numpy as np

try:                                            # optional dependency
    if os.environ.get("SBREW_NUMBA", "1") == "0":
        raise ImportError("disabled by SBREW_NUMBA=0")
    from numba import njit
    HAVE_NUMBA = True
except Exception:                               # pragma: no cover - exercised by SBREW_NUMBA=0
    njit = None
    HAVE_NUMBA = False


def _mixed_tank_py(v_in, m_in, q_set, v_max, dt, v0, c0, rec):
    """Reference loop. `rec` is the interval index at which the state is recorded (-1: none)."""
    n = len(v_in)
    v_out = np.empty(n); m_out = np.empty(n); v_ovf = np.empty(n); m_ovf = np.empty(n)
    V = float(v0); M = float(v0) * float(c0)
    qdt = q_set * dt
    Vs = V; Ms = M
    for i in range(n):
        if i == rec:
            Vs = V; Ms = M
        V += v_in[i]; M += m_in[i]
        C = M / V if V > 0 else 0.0
        o = qdt if V > qdt else V
        V -= o
        ov = V - v_max if V > v_max else 0.0
        V -= ov
        v_out[i] = o; v_ovf[i] = ov
        m_out[i] = o * C; m_ovf[i] = ov * C
        M = V * C
    return v_out, m_out, v_ovf, m_ovf, V, M, Vs, Ms


_mixed_tank_jit = njit(cache=True, fastmath=False)(_mixed_tank_py) if HAVE_NUMBA else None


def mixed_tank(v_in: np.ndarray, m_in: np.ndarray, q_set: float, v_max: float, dt: float,
               v0: float = 0.0, c0: float = 0.0, record_at: int | None = None, jit: bool | None = None):
    use_jit = HAVE_NUMBA if jit is None else (jit and HAVE_NUMBA)
    rec = -1 if record_at is None else int(record_at)
    out = None
    if use_jit:
        try:
            out = _mixed_tank_jit(np.ascontiguousarray(v_in, dtype=np.float64), np.ascontiguousarray(m_in, dtype=np.float64),
                                  float(q_set), float(v_max), float(dt), float(v0), float(c0), rec)
        except Exception as exc:                # e.g. unreadable JIT cache: the reference loop gives identical results
            import warnings
            warnings.warn(f"Numba kernel unavailable ({type(exc).__name__}); using the pure-Python loop", RuntimeWarning)
            out = None
    if out is None:
        out = _mixed_tank_py(v_in, m_in, q_set, v_max, dt, v0, c0, rec)
    v_out, m_out, v_ovf, m_ovf, V, M, Vs, Ms = out
    V, M, Vs, Ms = np.float64(V), np.float64(M), np.float64(Vs), np.float64(Ms)     # same scalar types as the pure-Python loop
    if record_at is None:
        return v_out, m_out, v_ovf, m_ovf, V, M
    return v_out, m_out, v_ovf, m_ovf, V, M, (Vs, Ms)


def linear_reservoir(x: np.ndarray, tau_h: float, dt: float) -> np.ndarray:
    """Collection-system attenuation (structure M2): a single linear reservoir with time constant
    tau_h applied to an interval series (volume or mass per interval). out_k = a * U_k with
    U_k = (1 - a) U_{k-1} + x_k and a = 1 - exp(-dt / tau_h). Mass is conserved except for the
    content still stored at the end of the series (returned value excludes it)."""
    from scipy.signal import lfilter
    if tau_h <= 0:
        return x.copy()
    a = 1.0 - np.exp(-dt / tau_h)
    return a * lfilter([1.0], [1.0, -(1.0 - a)], x)
