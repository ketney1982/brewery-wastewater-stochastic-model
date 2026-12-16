# Author: Ketney Otto
"""Exact integration of event discharge profiles onto a regular time grid.

Each event releases a total quantity Q_j (volume or COD mass) with a normalised temporal profile
g_j (integral 1). Profiles are piecewise constant, so the amount falling in each grid interval is
computed exactly (no discretisation error): for a rate step of size r starting at time t inside
bin k, bin k receives r*(edge_{k+1}-t) and every later bin receives r*dt.
"""
from __future__ import annotations

import numpy as np


def _steps_to_bins(t: np.ndarray, r: np.ndarray, n_bins: int, dt: float) -> np.ndarray:
    """Integrate a sum of rate steps (rate r switched on at time t, persisting) over bins."""
    t = np.clip(t, 0.0, n_bins * dt)
    k = np.minimum((t // dt).astype(np.int64), n_bins)  # bin index (n_bins = beyond horizon)
    partial = r * ((k + 1) * dt - t)
    out_partial = np.bincount(k, weights=partial, minlength=n_bins + 1)[:n_bins]
    starts = np.bincount(np.minimum(k + 1, n_bins), weights=r, minlength=n_bins + 1)[:n_bins]
    full = np.cumsum(starts) * dt
    return out_partial + full


def bin_rect(t0: np.ndarray, dur: np.ndarray, total: np.ndarray, n_bins: int, dt: float) -> np.ndarray:
    """Amount per bin of rectangular pulses (uniform release of `total` over [t0, t0+dur))."""
    dur = np.maximum(dur, 1e-9)
    rate = total / dur
    t = np.concatenate([t0, t0 + dur])
    r = np.concatenate([rate, -rate])
    return _steps_to_bins(t, r, n_bins, dt)


FF_TIME = 0.25     # first-flush profile: share FF_SHARE of the quantity in the first FF_TIME of the duration
FF_SHARE = 0.6


def window_fraction(t0, dur, lo, hi, profile: str = "rect"):
    """Share of the quantity of each event released inside [lo, hi) for the chosen profile, with exactly the
    integration used by `bin_profile` (volume: rect; mass: rect or first flush). Because the first-flush profile
    does not release mass in proportion to time, volume and mass need different weights (audit R07)."""
    def ov(a, d):
        d = np.maximum(d, 1e-9)
        return np.clip((np.minimum(a + d, hi) - np.maximum(a, lo)) / d, 0.0, 1.0)
    if profile == "rect":
        return ov(t0, dur)
    if profile == "firstflush":
        d1 = dur * FF_TIME
        return FF_SHARE * ov(t0, d1) + (1.0 - FF_SHARE) * ov(t0 + d1, dur - d1)
    raise ValueError(profile)


def bin_profile(t0, dur, total, n_bins, dt, profile: str = "rect", ff_time=FF_TIME, ff_share=FF_SHARE):
    """Amount per bin for the chosen profile.

    rect      : uniform release over the event duration (base model)
    firstflush: ff_share of the quantity released in the first ff_time fraction of the duration
                (used for COD mass in the robustness analysis).
    """
    if profile == "rect":
        return bin_rect(t0, dur, total, n_bins, dt)
    if profile == "firstflush":
        d1 = dur * ff_time
        a = bin_rect(t0, d1, total * ff_share, n_bins, dt)
        b = bin_rect(t0 + d1, dur - d1, total * (1.0 - ff_share), n_bins, dt)
        return a + b
    raise ValueError(profile)
