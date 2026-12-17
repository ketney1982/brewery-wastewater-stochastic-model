# Author: Ketney Otto
"""One model realisation: event generation -> scenarios -> time series -> indicators.

Model structures (audit J.1): M0 reference; M1 + unrepresented COD; M2 + collection-system
attenuation; M3 + limited cellar crews and CIP stations; M4 = M1 + M2 + M3.
Capacity thresholds (audit C03): family A = kappa x S0 mean load of the same trajectory;
family B = kappa x S0 mean load of the same epistemic draw (computed in monte_carlo);
family C = kappa x nominal S0 mean load of the configuration and structure (fixed, independent of
the evaluated trajectories). Holding and equalisation tanks are sized from the nominal design
flows before simulation (audit C04).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable

import numpy as np

from . import indicators as ind
from .equalization import linear_reservoir, mixed_tank
from .events import AREA, FERM_TYPES, T, TYPES, add_unrepresented, generate
from .params import load_yaml, nominal
from .profiles import bin_profile, window_fraction
from .scenarios import apply, bbt_recovered_beer, cip_stock_at, hs_mask

_PAR = load_yaml("parameters.yaml")
_SC = load_yaml("scenarios.yaml")
_BR = load_yaml("breweries.yaml")
_CAL = load_yaml("calendars.yaml")
STRUCTURES = {"M0": dict(), "M1": dict(extra=True), "M2": dict(atten=True), "M3": dict(resources=True),
              "M4": dict(extra=True, atten=True, resources=True)}
AREAS = ["brewhouse", "fermentation", "cellar", "packaging", "utilities", "unrepresented"]
SURF_DT_H = [0.5, 1.0, 2.0, 4.0, 8.0, 24.0]
SURF_SCEN = ("S0", "S8", "S9", "S11")


def series(d, n_bins, dt, mass_profile="rect", mask=None):
    sel = slice(None) if mask is None else mask
    Q = bin_profile(d.t0[sel], d.dur[sel], d.V[sel], n_bins, dt, "rect")
    L = bin_profile(d.t0[sel], d.dur[sel], d.M[sel], n_bins, dt, mass_profile)
    return Q, L


def struct_mid(structure: str) -> dict:
    sp = _PAR["structural"]
    st = STRUCTURES[structure]
    return dict(extra_cod_factor=0.5 * (sp["extra_cod_factor"]["low"] + sp["extra_cod_factor"]["high"]) if st.get("extra") else 0.0,
                extra_intermittent=0.5 * (sp["extra_intermittent"]["low"] + sp["extra_intermittent"]["high"]),
                atten_tau_h=0.5 * (sp["atten_tau_h"]["low"] + sp["atten_tau_h"]["high"]) if st.get("atten") else 0.0)


def brewery_config(config: str, calendar: str | None = None) -> dict:
    """Configuration of a virtual brewery under an operating calendar. `None` (or 'base') is the reference configuration of
    breweries.yaml; the alternatives of calendars.yaml replace the keys they list (brew days and start times, staffed windows)."""
    cfg = _BR[config]
    if calendar in (None, "base"):
        return cfg
    if calendar not in _CAL or calendar == "label":
        raise KeyError(f"unknown calendar {calendar!r}; available: base, " + ", ".join(calendar_names()))
    return {**cfg, **_CAL[calendar].get(config, {})}


def calendar_names() -> list[str]:
    return [k for k, v in _CAL.items() if isinstance(v, dict)]


def build_events(config, th, seed, structure, sp, horizon_h, calendar=None):
    cfg = brewery_config(config, calendar)
    st = STRUCTURES[structure]
    ev = generate(cfg, th, seed, _PAR, horizon_h, resources=bool(st.get("resources")))
    if st.get("extra"):
        ev = add_unrepresented(ev, sp["extra_cod_factor"], sp["extra_intermittent"], cfg,
                               conc_gL=float(sp.get("extra_conc_gL", 0.0)))
    return ev


@lru_cache(maxsize=None)
def nominal_design(config: str, structure: str = "M0", dt_min: float = 15.0, n_real: int = 5,
                   extra_conc_gL: float = 0.0, calendar: str | None = None) -> dict:
    """Design values fixed before simulation (audit C03, C04): nominal parameters, mid-range structural
    parameters, n_real realisations with dedicated seeds; S0 only."""
    sim = _PAR["simulation"]
    dt = dt_min / 60.0
    horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"])
    n_bins = int(round(horizon_h / dt)); w0 = int(round(24.0 * sim["warmup_d"] / dt))
    th = nominal(_PAR); sp = struct_mid(structure); sp["extra_conc_gL"] = float(extra_conc_gL)
    q, qh, lrate = [], [], []
    for r in range(n_real):
        ev = build_events(config, th, np.random.SeedSequence([20261215, 99, {"B1": 1, "B2": 2, "B3": 3}[config], r]),
                          structure, sp, horizon_h, calendar)
        d = apply(ev, _SC["S0"], dict(_SC["options"]))
        Q, L = series(d, n_bins, dt)
        Qh, _ = series(d, n_bins, dt, mask=hs_mask(d.typ))
        if sp["atten_tau_h"] > 0:
            Q = linear_reservoir(Q, sp["atten_tau_h"], dt); L = linear_reservoir(L, sp["atten_tau_h"], dt)
        q.append(Q[w0:].sum() / (sim["horizon_d"] * 24.0)); qh.append(Qh[w0:].sum() / (sim["horizon_d"] * 24.0))
        lrate.append(L[w0:].sum() / (sim["horizon_d"] * 24.0))
    return dict(Q_m3h=float(np.mean(q)), Qhs_m3h=float(np.mean(qh)), L_kgh=float(np.mean(lrate)))


def overlap_fraction(t0, dur, lo, hi):
    """Share of a rectangular event lying in [lo, hi) - same integration as the discharge series (C09). In `run`
    the weights are recomputed after each scenario (durations may change) and separately for volume and mass
    (`profiles.window_fraction`, audit R07)."""
    dur = np.maximum(dur, 1e-9)
    return np.clip((np.minimum(t0 + dur, hi) - np.maximum(t0, lo)) / dur, 0.0, 1.0)


def held_daily_concentration(L, Q, dt, w0, per_day, tau_h=36.0):
    """Daily flow-weighted COD concentration (mg/L) at the outlet of a mixed holding tank of residence time tau_h.
    The same linear reservoir acts on the volume and on the COD mass, so the concentration is the ratio of the
    two outflows (audit R04); for a stream of constant concentration it returns that concentration."""
    Lh = linear_reservoir(L, tau_h, dt)[w0:]
    Qh = linear_reservoir(Q, tau_h, dt)[w0:]
    nd = len(Lh) // per_day
    return (1000.0 * Lh[: nd * per_day].reshape(nd, per_day).sum(1) / Qh[: nd * per_day].reshape(nd, per_day).sum(1))


def masking_surface(L, dt, rate, kappas, per_day):
    """Share of days with an exceedance at the reference resolution dt that is not detected when the same
    series is aggregated to coarser monitoring intervals (audit J.3). The aggregation to each interval is done
    once (not once per capacity); the result and the order of its keys are those of the original definition."""
    out = {}
    nd = len(L) // per_day
    Ld = L[: nd * per_day].reshape(nd, per_day)
    ks = np.asarray(list(kappas), dtype=float)
    ref = (Ld[None, :, :] > (ks * rate * dt)[:, None, None]).any(axis=2)          # (n_kappa, nd)
    seen = {}
    for h in SURF_DT_H:
        m = int(round(h / dt))
        if m < 1 or per_day % m:
            continue
        agg = Ld.reshape(nd, per_day // m, m).sum(axis=2)                       # aggregated once per interval
        seen[h] = (agg[None, :, :] > (ks * rate * h)[:, None, None]).any(axis=2)
    for i, k in enumerate(kappas):
        for h in SURF_DT_H:
            if h in seen:
                out[(k, h)] = float(np.count_nonzero(ref[i] & ~seen[h][i]) / nd)
    return out


def run(config: str, th: Dict[str, float], seed, scenarios: Iterable[str] | None = None,
        dt_min: float | None = None, opt_over: dict | None = None, mass_profile: str = "rect",
        keep_series: bool = False, kappas=None, structure: str = "M0", sp: dict | None = None,
        return_L: bool = False, calendar: str | None = None, thr_structure: str | None = None) -> Dict[str, dict]:
    """One trajectory of all scenarios. `thr_structure` (default None): structure whose nominal design load defines the
    fixed threshold of family C; by default the threshold of the evaluated structure is used. With a value that differs
    from `structure`, the same absolute threshold (kg COD/h) can be applied to several structures; tank volumes and
    set-points are still those of the evaluated structure."""
    cfg = brewery_config(config, calendar)
    sim = _PAR["simulation"]
    opt = dict(_SC["options"]); opt.update(opt_over or {})
    kappas = kappas or opt["kappa"]
    kbc = opt.get("kappa_bc", [2.0])
    dtm = dt_min or sim["dt_min"]
    dt = dtm / 60.0
    horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"])
    n_bins = int(round(horizon_h / dt))
    w0 = int(round(24.0 * sim["warmup_d"] / dt))
    per_day = int(round(24.0 / dt))
    sp = sp or struct_mid(structure)
    ev = build_events(config, th, seed, structure, sp, horizon_h, calendar)
    design = nominal_design(config, structure, dtm, extra_conc_gL=float(sp.get("extra_conc_gL", 0.0)), calendar=calendar)
    if thr_structure in (None, structure):
        design_thr = design
    else:
        design_thr = nominal_design(config, thr_structure, dtm, calendar=calendar,
                                    extra_conc_gL=float(sp.get("extra_conc_gL", 0.0)) if STRUCTURES[thr_structure].get("extra") else 0.0)
    t_lo, t_hi = 24.0 * sim["warmup_d"], horizon_h
    tr = ev.transfers
    inb = (tr[:, 0] >= t_lo) & (tr[:, 0] < t_hi) if len(tr) else np.zeros(0, bool)   # batches packaged inside the window
    beer0 = float(tr[inb, 1].sum()) if len(tr) else np.nan
    inwin_start = (ev.t0 >= t_lo) & (ev.t0 < t_hi)
    n_brews_win = int(((ev.typ == T["wort_loss"]) & inwin_start).sum())
    Vb = float(cfg["brew_volume_hL"])
    wort_loss_win = float(ev.Vp[np.isin(ev.typ, [T["wort_loss"], T["bh_rinse"]]) & inwin_start].sum())   # wort lost before cast-out
    brew_liquor_hL = n_brews_win * Vb * (1.0 + th["evap_frac"] + th["grain_water"]) + wort_loss_win

    scen = list(scenarios or _SC.keys())
    scen = [s for s in scen if s != "options"]
    if "S0" not in scen:
        scen = ["S0"] + scen
    out = {}
    refA = None
    for s in scen:
        sc = _SC[s]
        d = apply(ev, sc, opt)
        # window weights after the scenario and per profile: volume (rectangular) and mass (rect or first flush)
        w_v = window_fraction(d.t0, d.dur, t_lo, t_hi, "rect")
        w_m = window_fraction(d.t0, d.dur, t_lo, t_hi, mass_profile)
        beer = beer0 + float(d.beer_gain_hL[inb].sum())
        Q, L = series(d, n_bins, dt, mass_profile)
        stored_V = stored_M = 0.0
        res_ovf = (0.0, 0.0)
        if sc.get("schedule"):
            hs = hs_mask(d.typ)
            Qh, Lh = series(d, n_bins, dt, mass_profile, hs)
            q_set = design["Qhs_m3h"]
            v_max = q_set * float(opt["holding_tank_hours"])
            vo, mo, vv, mv, Vend, Mend, (Vs, Ms) = mixed_tank(Qh, Lh, q_set, v_max, dt, record_at=w0)
            Q = Q - Qh + vo + vv
            L = L - Lh + mo + mv
            stored_V += Vend - Vs; stored_M += Mend - Ms
        if sp["atten_tau_h"] > 0:
            Q = linear_reservoir(Q, sp["atten_tau_h"], dt); L = linear_reservoir(L, sp["atten_tau_h"], dt)
        if sc.get("equalization"):
            q_set = design["Q_m3h"]
            v_max = float(opt["eq_residence_d"]) * q_set * 24.0
            c0 = design["L_kgh"] / design["Q_m3h"]
            vo, mo, vv, mv, Vend, Mend, (Vs, Ms) = mixed_tank(Q, L, q_set, v_max, dt, v0=0.5 * v_max, c0=c0,
                                                             record_at=w0)
            stored_V += Vend - Vs; stored_M += Mend - Ms
            res_ovf = (float(vv[w0:].sum()), float(mv[w0:].sum()))
            Q, L = vo + vv, mo + mv
        Qw, Lw = Q[w0:], L[w0:]
        Vev = d.V * w_v; Mev = d.M * w_m; tev = d.typ
        Mrep_ev = (d.M - d.Mu) * w_m; Mu_ev = d.Mu * w_m       # COD of represented / unrepresented origin
        ferm = np.isin(tev, FERM_TYPES)
        fresh_m3 = float((d.Vf_m3 * w_v).sum()) + brew_liquor_hL * 0.1
        cs_lo = cip_stock_at(ev, d, t_lo); cs_hi = cip_stock_at(ev, d, t_hi)        # stores at the window edges (R03)
        bb = bbt_recovered_beer(ev, d, sc, t_lo, t_hi)                              # recovered beer at the window edges (R02)
        Cinst = ind.conc_mgL(Lw, Qw)                 # instantaneous concentration (mg/L), computed once per scenario
        tpaf_native = ind.tpaf(Lw, 1)
        res = dict(
            beer_hL=beer,
            SFWC=fresh_m3 * 10.0 / beer,
            SWWG=Qw.sum() * 10.0 / beer,
            SCL=Lw.sum() / beer,
            FWCOD=1000.0 * Lw.sum() / Qw.sum(),
            TCL=Lw.sum() / sim["horizon_d"],
            mean_Q_m3h=Qw.sum() / (len(Qw) * dt),
            mean_L_kgh=Lw.sum() / (len(Lw) * dt),
            POLR=float(Lw.max() / dt),
            PCC=float(np.nanmax(Cinst)),
            P99C=float(np.nanpercentile(Cinst, 99)),
            TPAF15=(tpaf_native if int(round(0.25 / dt)) == 1 else ind.tpaf(Lw, int(round(0.25 / dt)))) if dt <= 0.25 + 1e-9 else np.nan,
            TPAF60=ind.tpaf(Lw, int(round(1.0 / dt))) if dt <= 1.0 + 1e-9 else np.nan,
            TPAF_native=tpaf_native,
            TPAF_day=ind.tpaf(Lw, per_day),
            P999L_over_mean=float(np.percentile(Lw, 99.9) / Lw.mean()),
            FPDI=float((Mrep_ev[ferm].sum() / Mev.sum()) / (Vev[ferm].sum() / Vev.sum())),
            ferm_COD_share=float(Mrep_ev[ferm].sum() / Mev.sum()),
            ferm_V_share=float(Vev[ferm].sum() / Vev.sum()),
            ROL=float((d.segregated_kg * w_m).sum() / beer),
            recovered_hL_per_hL=float((d.recovered_ev_m3 * w_v).sum() * 10.0 / beer),
            stored_V_m3=stored_V, stored_M_kg=stored_M, eq_overflow_m3=res_ovf[0], eq_overflow_kg=res_ovf[1],
            occupancy_violations=ev.meta["occupancy_violations"], postponed_brews=ev.meta["postponed_brews"],
            ops_beyond_shift=ev.meta["ops_beyond_shift"], cip_inv_V_m3=d.cip_inventory[0], cip_inv_M_kg=d.cip_inventory[1],
            cip_stock_start_m3=cs_lo[0], cip_stock_end_m3=cs_hi[0], cip_stock_start_kg=cs_lo[1], cip_stock_end_kg=cs_hi[1],
            bbt_beer_in_hL=bb[0], bbt_beer_out_hL=bb[1],
            gen_COD_kg=float(Mev.sum()), gen_V_m3=float(Vev.sum()),
        )
        for a in AREAS:
            codes = [T[t] for t in TYPES if AREA[t] == a]
            m = np.isin(tev, codes)
            m_a = Mrep_ev[m].sum() + (Mu_ev.sum() if a == "unrepresented" else 0.0)   # origin, not releasing event
            res[f"COD_share_{a}"] = float(m_a / Mev.sum())
            res[f"V_share_{a}"] = float(Vev[m].sum() / Vev.sum())
        if s == "S0":
            refA = dict(Lrate=res["mean_L_kgh"], Qrate=res["mean_Q_m3h"])
        eA = ind.exceedance_many(Lw, dt, [k * refA["Lrate"] for k in kappas], per_day)
        for k, e in zip(kappas, eA):           # family A (per trajectory)
            for kk, v in e.items():
                res[f"{kk}_k{k}"] = v
            qe = (Qw > k * refA["Qrate"] * dt)
            res[f"HCEP_day_k{k}"] = float(qe[: (len(qe) // per_day) * per_day].reshape(-1, per_day).any(axis=1).mean())
        eC = ind.exceedance_many(Lw, dt, [k * design_thr["L_kgh"] for k in kbc], per_day)
        for k, e in zip(kbc, eC):              # family C (fixed nominal design load)
            for kk, v in e.items():
                res[f"C_{kk}_k{k}"] = v
        if design_thr is not design:
            res["C_thr_L_kgh"] = design_thr["L_kgh"]       # only when the threshold comes from another structure
        if s in SURF_SCEN:
            res["_surfA"] = masking_surface(Lw, dt, refA["Lrate"], kappas, per_day)
            res["_surfC"] = masking_surface(Lw, dt, design_thr["L_kgh"], kappas, per_day)
        if return_L:
            res["_Lw"] = Lw
        # benchmark descriptors (S0 only is used)
        C = Cinst
        nd = len(Qw) // per_day
        Qd = Qw[: nd * per_day].reshape(nd, per_day).sum(axis=1)
        Ld = Lw[: nd * per_day].reshape(nd, per_day).sum(axis=1)
        Cd = 1000.0 * Ld / Qd
        dow = ((np.arange(nd) + sim["warmup_d"]) % 7)
        wkend = np.isin(dow, [5, 6])
        res["CV_conc_inst"] = float(np.nanstd(C) / np.nanmean(C))
        res["CV_conc_daily"] = float(Cd.std() / Cd.mean())
        res["weekend_weekday_Q"] = float(Qd[wkend].mean() / Qd[~wkend].mean())
        hourly = aggregate_hour_of_day(Qw, dt)
        res["diurnal_Q_peak_mean"] = float(hourly.max() / hourly.mean())
        per_h = int(round(1.0 / dt)); nh = len(Qw) // per_h
        Qhr = Qw[: nh * per_h].reshape(nh, per_h).sum(1)
        res["Qmaxh_over_mean"] = float(Qhr.max() / Qhr.mean()); res["Qp99h_over_mean"] = float(np.percentile(Qhr, 99) / Qhr.mean())
        res["water_balance_events_m3"] = float(d.Vw_m3.sum())
        k8 = int(round(8.0 / dt)); n8 = len(Qw) // k8
        C8 = 1000.0 * Lw[: n8 * k8].reshape(n8, k8).sum(1) / Qw[: n8 * k8].reshape(n8, k8).sum(1)
        res["mean_comp8h"] = float(C8.mean()); res["CV_comp8h"] = float(C8.std() / C8.mean())
        res["mean_comp24h"] = float(Cd.mean()); res["CV_comp24h"] = float(Cd.std() / Cd.mean())
        k6 = int(round(6.0 / dt)); g = C[: nd * per_day].reshape(nd, per_day)[:, ::k6]   # 4 grabs/day, 6 h apart
        G = np.nanmean(g, axis=1)
        res["mean_grab4"] = float(np.nanmean(G)); res["CV_grab4"] = float(np.nanstd(G) / np.nanmean(G))
        res["mean_grab_inst"] = float(np.nanmean(C))
        if s == "S0":   # stream held ~1.5 d in a mixed holding tank before sampling (CHEN2022); the same linear
            # reservoir (tau = 36 h) acts on volume and COD mass, so the concentration is that of the tank outflow (audit R04)
            Ch = held_daily_concentration(L, Q, dt, w0, per_day, 36.0)
            res["CV_daily_held36h"] = float(Ch.std() / Ch.mean())
        if keep_series:
            res["_Q"] = Qw; res["_L"] = Lw; res["_dt"] = dt
            iw = (w_v > 0) | (w_m > 0)
            res["_events"] = dict(t0=d.t0[iw] - t_lo, dur=d.dur[iw], V=d.V[iw], M=d.M[iw], Mu=d.Mu[iw], typ=d.typ[iw])
        out[s] = res
    for s in out:   # WPDI relative to the paired baseline (same epistemic draw, same random streams)
        Rw = 1.0 - out[s]["SFWC"] / out["S0"]["SFWC"]
        Rc = 1.0 - out[s]["SCL"] / out["S0"]["SCL"]
        out[s]["R_water"], out[s]["R_COD"], out[s]["WPDI"] = Rw, Rc, Rw - Rc
    out["_meta"] = dict(ev.meta, beer_hL=beer0, design=design)
    return out


def aggregate_hour_of_day(Q: np.ndarray, dt: float) -> np.ndarray:
    per_h = int(round(1.0 / dt))
    nh = len(Q) // per_h
    h = Q[: nh * per_h].reshape(nh, per_h).sum(axis=1)
    nd = nh // 24
    return h[: nd * 24].reshape(nd, 24).mean(axis=0)
