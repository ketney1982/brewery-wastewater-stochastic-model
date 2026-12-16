# Author: Ketney Otto
"""Perfectly mixed storage tank without reaction (equalisation basin or high-strength holding tank).

Discrete-time mass balances over each interval dt (h), with inflow volume v_in[k] (m3) and COD
mass m_in[k] (kg) already integrated over the interval:

    V' = V + v_in;  M' = M + m_in;  C' = M'/V'           (mixing of the interval's inflow)
    out = min(V', q_set*dt)                              (controlled outflow at mixed concentration)
    V'' = V' - out; overflow = max(0, V'' - V_max)       (overflow leaves at mixed concentration)

This scheme conserves volume and COD mass exactly (checked in tests/test_equalization.py) and
never produces negative volumes. COD is not degraded (no reaction term).
"""
from __future__ import annotations

import numpy as np


def mixed_tank(v_in: np.ndarray, m_in: np.ndarray, q_set: float, v_max: float, dt: float,
               v0: float = 0.0, c0: float = 0.0, record_at: int | None = None):
    n = len(v_in)
    v_out = np.empty(n); m_out = np.empty(n); v_ovf = np.empty(n); m_ovf = np.empty(n)
    V = float(v0); M = float(v0) * float(c0)
    qdt = q_set * dt
    state_at = (V, M)
    for i in range(n):
        if record_at is not None and i == record_at:
            state_at = (V, M)
        V += v_in[i]; M += m_in[i]
        C = M / V if V > 0 else 0.0
        o = qdt if V > qdt else V
        V -= o
        ov = V - v_max if V > v_max else 0.0
        V -= ov
        v_out[i] = o; v_ovf[i] = ov
        m_out[i] = o * C; m_ovf[i] = ov * C
        M = V * C
    if record_at is None:
        return v_out, m_out, v_ovf, m_ovf, V, M
    return v_out, m_out, v_ovf, m_ovf, V, M, state_at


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
