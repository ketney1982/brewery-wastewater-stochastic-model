"""Application of predefined management scenarios to an event table (no optimisation)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .events import CIP_TYPES, ELIGIBLE_WATER, HS_TYPES, T, EventTable


@dataclass
class Discharge:
    t0: np.ndarray
    dur: np.ndarray
    V: np.ndarray            # m3 to sewer per event
    M: np.ndarray            # kg COD to sewer per event
    typ: np.ndarray
    fresh_events_m3: float   # fresh water used by events (horizon)
    recovered_m3: float      # reused CIP water (horizon)
    segregated_kg: np.ndarray  # kg COD segregated at source per event
    Vw_m3: np.ndarray        # water component per event (m3)
    beer_gain_hL: np.ndarray  # additional packaged beer per event from prevented losses (constant wort)


def apply(ev: EventTable, sc: dict, opt: dict) -> Discharge:
    typ = ev.typ
    Vw = ev.Vw.copy(); Vp = ev.Vp.copy(); M = ev.M.copy(); dur = ev.dur.copy()
    vol0 = Vw + Vp
    elig = np.isin(typ, ELIGIBLE_WATER)
    cip = np.isin(typ, CIP_TYPES)
    yeast = np.isin(typ, [T["yeast1"], T["yeast2"]])
    lossy = np.isin(typ, [T["transfer"], T["packaging"]])
    gain = np.zeros_like(M)

    r = float(sc.get("water_red", 0.0))
    if r > 0:
        Vw[elig] *= (1.0 - r)
        beta = float(opt.get("cod_coreduction", 0.0))
        if beta > 0:
            M[cip] *= (1.0 - beta * r)
            Vp[cip] *= (1.0 - beta * r)
    rho = float(sc.get("cip_reuse", 0.0))
    recovered = 0.0
    if rho > 0:
        # The final rinse (share rho of CIP water) is diverted to storage; a share eta is reused as the
        # pre-rinse of the next CIP of the same kind (replacing fresh water), the rest is purged. The COD
        # carried by the stored rinse (reuse_return_COD_mgL) leaves the plant with the next CIP instead of
        # the current one (audit C18).
        eta = float(opt.get("reuse_recovery_eff", 0.8))
        c_ret = float(opt.get("reuse_return_COD_mgL", 100.0)) / 1e6 * 100.0   # kg COD per hL
        for code in CIP_TYPES:
            idx = np.where(typ == code)[0]
            idx = idx[np.argsort(ev.t0[idx])]
            if len(idx) == 0:
                continue
            saved = Vw[idx] * rho * eta
            recovered += saved.sum()
            Vw[idx] -= saved
            m_shift = saved * c_ret
            M[idx] -= np.minimum(m_shift, M[idx])
            M[idx[1:]] += m_shift[:-1]          # carried into the next CIP of the same kind
    seg = np.zeros_like(M)
    s = float(sc.get("yeast_seg", 0.0))
    if s > 0:
        seg[yeast] = ev.yeast_seg_pool[yeast] * s
        M[yeast] -= seg[yeast]
        Vp[yeast] -= ev.slurry_drained_hL[yeast] * s
    b = float(sc.get("beer_loss_red", 0.0))
    if b > 0:
        # constant wort: beer no longer lost is packaged (transfer losses still pass the filler)
        pl = float(ev.meta.get("pack_loss", 0.0))
        saved_v = Vp[lossy] * b
        gain[lossy] = np.where(typ[lossy] == T["transfer"], saved_v * (1.0 - pl), saved_v)
        M[lossy] *= (1.0 - b)
        Vp[lossy] *= (1.0 - b)
    if opt.get("duration_mode", "fixed") == "proportional":
        vol1 = Vw + Vp
        ratio = np.where(vol0 > 0, vol1 / np.maximum(vol0, 1e-12), 1.0)
        changed = elig & (typ != T["packaging"])   # continuous packaging blocks keep their shift length
        dur[changed] = np.maximum(dur[changed] * ratio[changed], 1.0 / 60.0)
    hl2m3 = 0.1
    return Discharge(ev.t0, dur, (Vw + Vp) * hl2m3, M, typ, float(Vw.sum() * hl2m3), float(recovered * hl2m3),
                     seg, Vw * hl2m3, gain)


def hs_mask(typ: np.ndarray) -> np.ndarray:
    return np.isin(typ, HS_TYPES)
