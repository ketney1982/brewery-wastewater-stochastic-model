"""Application of predefined management scenarios to an event table (no optimisation).

Bookkeeping rules (audit R01-R03):
* COD of unrepresented origin (structure M1, `EventTable.Mu`) is never modified by a scenario and keeps
  its origin in every attribution; scenarios act on the represented COD only.
* Beer that is no longer lost (S7) is propagated through the chain of the same batch: transfer ->
  bright-beer tank (extra residual film at the tank cleaning) -> packaging (usual packaging loss as
  extra volume and COD to the sewer, extra packaging water) -> packaged production.
* CIP water reuse works on an explicit inventory per kind of cleaning: the final rinse of a cleaning
  is stored, the next cleaning of the same kind draws its pre-rinse from the stock (never more than
  the stock or than its own water), and only the COD that was actually removed from the discharge of
  the storing cleaning is released with the next one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .events import CIP_TYPES, ELIGIBLE_WATER, HS_TYPES, T, EventTable


@dataclass
class Discharge:
    t0: np.ndarray
    dur: np.ndarray
    V: np.ndarray            # m3 to sewer per event
    M: np.ndarray            # kg COD to sewer per event (represented + unrepresented)
    typ: np.ndarray
    fresh_events_m3: float   # fresh water used by events (horizon)
    recovered_m3: float      # reused CIP water (horizon)
    segregated_kg: np.ndarray  # kg COD segregated at source per event
    Vw_m3: np.ndarray        # water component to the sewer per event (m3)
    beer_gain_hL: np.ndarray  # additional packaged beer per packaged batch (rows of EventTable.transfers)
    Mu: np.ndarray           # kg COD of unrepresented origin contained in M, per event
    Vf_m3: np.ndarray        # fresh water per event (m3); differs from Vw_m3 only under CIP reuse
    recovered_ev_m3: np.ndarray  # reused CIP water per event (m3)
    cip_inventory: tuple     # (m3, kg COD) still stored in the CIP rinse inventory at the end of the horizon


def apply(ev: EventTable, sc: dict, opt: dict) -> Discharge:
    typ = ev.typ
    n = len(typ)
    Vw = ev.Vw.copy(); Vp = ev.Vp.copy(); M = ev.Mrep.copy(); dur = ev.dur.copy()
    vol0 = Vw + Vp
    elig = np.isin(typ, ELIGIBLE_WATER)
    cip = np.isin(typ, CIP_TYPES)
    yeast = np.isin(typ, [T["yeast1"], T["yeast2"]])
    lossy = np.isin(typ, [T["transfer"], T["packaging"]])

    r = float(sc.get("water_red", 0.0))
    beta = float(opt.get("cod_coreduction", 0.0))
    if r > 0:
        Vw[elig] *= (1.0 - r)
        if beta > 0:
            M[cip] *= (1.0 - beta * r)
            Vp[cip] *= (1.0 - beta * r)
    Vf = Vw.copy()                       # fresh water per event (reuse below lowers it at a different event than the drain)
    rho = float(sc.get("cip_reuse", 0.0))
    recovered_ev = np.zeros(n)
    inv_end = (0.0, 0.0)
    if rho > 0:
        eta = float(opt.get("reuse_recovery_eff", 0.8))
        c_ret = float(opt.get("reuse_return_COD_mgL", 100.0)) / 1e6 * 100.0   # kg COD per hL of stored rinse
        inv_v = inv_m = 0.0
        for code in CIP_TYPES:
            idx = np.where(typ == code)[0]
            idx = idx[np.argsort(ev.t0[idx], kind="stable")]
            s_v = s_m = 0.0                                          # inventory of this kind of cleaning
            for i in idx:
                # (1) pre-rinse from the stock of earlier cleanings of the same kind: replaces fresh water; the
                #     COD held by the stock is released with this cleaning
                u = min(s_v, Vw[i])
                if u > 0.0:
                    back = s_m * (u / s_v)
                    s_v -= u; s_m -= back
                    Vf[i] -= u
                    M[i] += back
                    recovered_ev[i] = u
                # (2) final rinse (share rho of the water) diverted to storage; the share eta that is reusable stays
                #     in the stock, the rest is purged to drain with this cleaning
                st_v = Vw[i] * rho * eta
                st_m = min(st_v * c_ret, M[i])                       # only COD that the cleaning actually discharges
                Vw[i] -= st_v
                M[i] -= st_m
                s_v += st_v; s_m += st_m
            inv_v += s_v; inv_m += s_m
        inv_end = (inv_v * 0.1, inv_m)
    seg = np.zeros(n)
    s = float(sc.get("yeast_seg", 0.0))
    if s > 0:
        seg[yeast] = ev.yeast_seg_pool[yeast] * s
        M[yeast] -= seg[yeast]
        Vp[yeast] -= ev.slurry_drained_hL[yeast] * s
    b = float(sc.get("beer_loss_red", 0.0))
    tr = ev.transfers if ev.transfers is not None else np.zeros((0, 9))
    gain = np.zeros(len(tr))
    if b > 0:
        # constant wort: the beer that is no longer lost is packaged. Losses at transfer and packaging are cut by b ...
        Vp[lossy] *= (1.0 - b)
        M[lossy] *= (1.0 - b)
    if opt.get("duration_mode", "fixed") == "proportional":
        vol1 = Vw + Vp
        ratio = np.where(vol0 > 0, vol1 / np.maximum(vol0, 1e-12), 1.0)
        changed = elig & (typ != T["packaging"])   # continuous packaging blocks keep their shift length
        dur[changed] = np.maximum(dur[changed] * ratio[changed], 1.0 / 60.0)
    if b > 0 and len(tr):
        # ... and the saved beer is followed through the same batch: it enters the bright-beer tank (extra residual film
        # removed at the tank cleaning), reaches the filler with the usual packaging loss (extra volume and COD to the
        # sewer) and needs packaging water; the packaged remainder is the production gain of the batch.
        pl = float(ev.meta["pack_loss"]); cf = float(ev.meta["cip_film"]); pw = float(ev.meta["pack_water"])
        c_beer_kg_hL = float(ev.meta["C_beer"]) * 0.1                 # kg COD per hL of beer
        itr = tr[:, 4].astype(int); ipk = tr[:, 5].astype(int); ibb = tr[:, 6].astype(int)
        saved_tr = b * ev.Vp[itr]                                      # hL returned to the bright-beer tank
        e = saved_tr / tr[:, 2]
        cipfac = (1.0 - beta * r) if (beta > 0 and r > 0) else 1.0
        np.add.at(Vp, ibb, ev.Vp[ibb] * e * cipfac)
        np.add.at(M, ibb, ev.Mrep[ibb] * e * cipfac)
        extra_line = saved_tr * (1.0 - cf)
        extra_loss = pl * extra_line
        saved_pk = b * tr[:, 8]                                        # share b of the batch's own packaging loss
        gain = extra_line - extra_loss + saved_pk
        np.add.at(Vp, ipk, extra_loss)
        np.add.at(M, ipk, extra_loss * c_beer_kg_hL)
        extra_w = pw * (1.0 - r) * gain
        np.add.at(Vw, ipk, extra_w)
        np.add.at(Vf, ipk, extra_w)
    hl2m3 = 0.1
    return Discharge(ev.t0, dur, (Vw + Vp) * hl2m3, M + ev.Mu, typ, float(Vf.sum() * hl2m3),
                     float(recovered_ev.sum() * hl2m3), seg, Vw * hl2m3, gain, ev.Mu, Vf * hl2m3,
                     recovered_ev * hl2m3, inv_end)


def hs_mask(typ: np.ndarray) -> np.ndarray:
    return np.isin(typ, HS_TYPES)
