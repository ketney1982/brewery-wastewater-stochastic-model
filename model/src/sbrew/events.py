"""Discrete-event generation for a virtual brewery.

Events are produced from a physically consistent production calendar: brews -> fermenter fills
(earliest-available tank) -> yeast cropping (end of primary fermentation) -> second cropping
(end of maturation) -> transfer/filtration -> fermenter CIP -> bright-beer-tank CIP after
packaging. Cellar operations falling outside the staffed window are deferred to the next window
start (precedence is preserved because each step is scheduled from the realised time of the
previous one). Every event E_j = (s_j, t_j, d_j, V_j, M_j) is stored with its water and product
components so that scenarios can act on the correct base.

Random numbers come from independent generators per entity class (common random numbers):
a scenario change never shifts the random stream of another component.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .params import Derived, derive, load_yaml

# event type codes
TYPES = ["wort_loss", "bh_rinse", "yeast1", "yeast2", "transfer", "cip_ferm", "filt", "cip_bbt",
         "packaging", "utility"]
T = {n: i for i, n in enumerate(TYPES)}
AREA = {"wort_loss": "brewhouse", "bh_rinse": "brewhouse", "yeast1": "fermentation", "yeast2": "fermentation",
        "transfer": "fermentation", "cip_ferm": "fermentation", "filt": "cellar", "cip_bbt": "cellar",
        "packaging": "packaging", "utility": "utilities"}
FERM_TYPES = [T["yeast1"], T["yeast2"], T["transfer"], T["cip_ferm"]]
HS_TYPES = [T["yeast1"], T["yeast2"], T["transfer"]]          # high-strength streams (scenario S8)
CIP_TYPES = [T["cip_ferm"], T["cip_bbt"]]
ELIGIBLE_WATER = [T["bh_rinse"], T["yeast1"], T["yeast2"], T["transfer"], T["cip_ferm"], T["filt"],
                  T["cip_bbt"], T["packaging"]]

SLURRY_DENSITY = 1.05  # kg/L, assumption D


def defer(t: float, win: dict) -> float:
    """Earliest time >= t lying in a staffed window {days, start_h, end_h} (hours since Monday 00:00)."""
    days, s, e = set(win["days"]), float(win["start_h"]), float(win["end_h"])
    if s <= 0.0 and e >= 24.0 and len(days) == 7:
        return t
    for k in range(0, 15):
        day_index = int(np.floor(t / 24.0)) + k
        if (day_index % 7) not in days:
            continue
        lo, hi = day_index * 24.0 + s, day_index * 24.0 + e
        if t < hi:
            return max(t, lo)
    raise RuntimeError("no staffed window found within two weeks")


def in_window_hours(win: dict) -> float:
    return len(win["days"]) * (float(win["end_h"]) - float(win["start_h"]))


@dataclass
class EventTable:
    typ: np.ndarray
    t0: np.ndarray        # h
    dur: np.ndarray       # h
    Vw: np.ndarray        # hL water component (cleaning/rinse/process water)
    Vp: np.ndarray        # hL product-derived liquid (beer, wort, slurry) reaching the sewer
    M: np.ndarray         # kg COD reaching the sewer
    yeast_seg_pool: np.ndarray  # kg COD in drained slurry (base for segregation), zero elsewhere
    slurry_drained_hL: np.ndarray
    meta: Dict[str, float] = field(default_factory=dict)
    transfers: np.ndarray | None = None     # (t_transfer, packaged_hL)

    def __len__(self):
        return len(self.typ)


def _lognorm(rng: np.random.Generator, cv: float, size=None):
    s2 = np.log(1.0 + cv * cv)
    return rng.lognormal(-0.5 * s2, np.sqrt(s2), size)


def generate(cfg: dict, th: Dict[str, float], seed: int | np.random.SeedSequence, par: dict | None = None,
             horizon_h: float | None = None) -> EventTable:
    par = par or load_yaml("parameters.yaml")
    al = par["aleatory"]
    sim = par["simulation"]
    if horizon_h is None:
        horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"])
    der: Derived = derive(th)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    r_brew, r_ferm, r_vol, r_mass, r_dur, r_util = [np.random.default_rng(s) for s in ss.spawn(6)]
    dmin = al["durations_min"]

    def dur(rng, key):
        lo, hi = dmin[key]
        return rng.uniform(lo, hi) / 60.0

    ev = {k: [] for k in ["typ", "t0", "dur", "Vw", "Vp", "M", "ypool", "sl"]}

    def add(tp, t0, d, Vw, Vp, M, ypool=0.0, sl=0.0):
        ev["typ"].append(T[tp]); ev["t0"].append(t0); ev["dur"].append(d)
        ev["Vw"].append(Vw); ev["Vp"].append(Vp); ev["M"].append(M); ev["ypool"].append(ypool); ev["sl"].append(sl)

    Vb = float(cfg["brew_volume_hL"])
    cw, pw = cfg["cellar_window"], cfg["packaging_window"]
    n_weeks = int(np.ceil(horizon_h / 168.0))

    # ---- brews ---------------------------------------------------------------------------
    casts = []
    for w in range(n_weeks):
        for d in cfg["brew_days"]:
            for s in cfg["brew_starts_h"]:
                t_start = (7 * w + d) * 24.0 + s + r_brew.exponential(al["brew_delay_h"]["mean"])
                t_cast = t_start + float(cfg["brewhouse_cycle_h"])
                if t_cast >= horizon_h:
                    continue
                casts.append(t_cast)
                # wort / hot-trub loss at whirlpool (about 1 h before cast-out)
                vloss = th["wort_loss"] * Vb * _lognorm(r_vol, al["cv_event_volume"])
                add("wort_loss", t_cast - 1.0, dur(r_dur, "wort_loss"), 0.0, vloss,
                    vloss * 100.0 * der.C_wort / 1000.0 * _lognorm(r_mass, 0.05))
                # brewhouse rinse/CIP water + residual wort film
                add("bh_rinse", t_cast - 0.5, dur(r_dur, "bh_rinse"),
                    th["bh_water"] * Vb * _lognorm(r_vol, al["cv_event_volume"]), th["cip_film"] * Vb,
                    th["cip_film"] * Vb * 100.0 * der.C_wort / 1000.0 * _lognorm(r_mass, al["cv_event_mass"]))
    casts = np.sort(np.array(casts))
    wort_cast_total = Vb * len(casts)

    # ---- fermenters -----------------------------------------------------------------------
    k = int(cfg["brews_per_tank"])
    n_tanks = int(cfg["n_tanks"])
    free_at = np.zeros(n_tanks)
    occupancy_violations = 0
    transfers = []
    beer_in_tanks_end = 0.0
    slurry_total_hL = 0.0
    split = al["yeast_crop_split"]
    lb = dict(tank_in=0.0, tank_out=0.0, bbt_in=0.0, bbt_out=0.0)
    cycles = []
    groups = [casts[i:i + k] for i in range(0, len(casts) - len(casts) % k, k)]
    for g in groups:
        tank = int(np.argmin(free_at))
        if free_at[tank] > g[0]:
            occupancy_violations += 1
        Vt = Vb * len(g)
        t_full = g[-1]
        slurry_kg = th["slurry_kg_per_hL"] * Vt * _lognorm(r_ferm, al["cv_slurry"])
        p1 = max(al["primary_ferm_d"]["min"], r_ferm.normal(al["primary_ferm_d"]["mean"], al["primary_ferm_d"]["sd"]))
        p2 = max(al["maturation_d"]["min"], r_ferm.normal(al["maturation_d"]["mean"], al["maturation_d"]["sd"]))
        tdel = r_ferm.uniform(al["transfer_delay_h"]["low"], al["transfer_delay_h"]["high"])
        noise = _lognorm(r_vol, al["cv_event_volume"], 6)
        mnoise = _lognorm(r_mass, al["cv_event_mass"], 3)
        d_y1, d_y2, d_tr, d_cf, d_fi, d_cb = (dur(r_dur, "yeast"), dur(r_dur, "yeast"), dur(r_dur, "transfer"),
                                              dur(r_dur, "cip_ferm"), dur(r_dur, "filt"), dur(r_dur, "cip_bbt"))
        t_y1 = defer(t_full + 24.0 * p1, cw)
        t_y2 = defer(t_y1 + d_y1 + 24.0 * p2, cw)
        t_tr = defer(t_y2 + d_y2 + tdel, cw)
        t_cf = defer(t_tr + d_tr, cw)
        free_at[tank] = t_cf + d_cf
        cycles.append((tank, float(g[0]), float(t_full), t_y1, t_y2, t_tr, t_cf, t_cf + d_cf))
        slurry_hL = slurry_kg / SLURRY_DENSITY / 100.0
        slurry_total_hL += slurry_hL if t_tr < horizon_h else 0.0
        for tp, t0, d, frac in (("yeast1", t_y1, d_y1, split), ("yeast2", t_y2, d_y2, 1.0 - split)):
            crop = slurry_kg * frac
            drained = th["f_drain"] * crop
            add(tp, t0, d, al["flush_per_kg_slurry_L"] * crop / 100.0 * noise[0 if tp == "yeast1" else 1],
                drained / SLURRY_DENSITY / 100.0, drained * der.slurry_COD_per_kg,
                ypool=drained * der.slurry_COD_per_kg, sl=drained / SLURRY_DENSITY / 100.0)
        vloss = th["transfer_loss"] * Vt * noise[2]
        add("transfer", t_tr, d_tr, al["push_water_frac"] * Vt * noise[3], vloss,
            vloss * 100.0 * der.C_beer / 1000.0)
        add("filt", t_tr, d_fi, th["filt_water"] * Vt * noise[4], 0.0, 0.0)
        film = th["cip_film"] * Vt
        add("cip_ferm", t_cf, d_cf, th["cip_water_ratio"] * Vt * noise[5], film,
            film * 100.0 * der.C_beer / 1000.0 * mnoise[0])
        transferred = Vt - slurry_hL - vloss - film
        # BBT emptied by the packaging run following transfer (>= 24 h later), then cleaned
        t_bb = defer(defer(t_tr + 24.0, pw) + 8.0, cw)
        film_b = th["cip_film"] * transferred
        add("cip_bbt", t_bb, d_cb, th["cip_water_ratio"] * transferred * _lognorm(r_vol, al["cv_event_volume"]),
            film_b, film_b * 100.0 * der.C_beer / 1000.0 * mnoise[1])
        packaged = (transferred - film_b) * (1.0 - th["pack_loss"])
        lb['tank_in'] += Vt; lb['tank_out'] += slurry_hL + vloss + film + transferred
        lb['bbt_in'] += transferred; lb['bbt_out'] += film_b + packaged + (transferred - film_b) * th['pack_loss']
        if t_tr < horizon_h:
            transfers.append((t_tr, packaged, transferred))
        else:
            beer_in_tanks_end += Vt
    transfers = np.array(transfers) if transfers else np.zeros((0, 3))

    # ---- packaging (continuous during packaging windows) and utilities (24/7) --------------
    weeks_brews = len(cfg["brew_days"]) * len(cfg["brew_starts_h"])
    exp_week_pack = weeks_brews * Vb * (1.0 - th["slurry_kg_per_hL"] / SLURRY_DENSITY / 100.0
                                        - th["transfer_loss"] - 2 * th["cip_film"]) * (1.0 - th["pack_loss"])
    pack_hours = in_window_hours(pw)
    blk = float(pw["end_h"]) - float(pw["start_h"])
    for w in range(n_weeks):
        for d in pw["days"]:
            t0 = (7 * w + d) * 24.0 + float(pw["start_h"])
            if t0 >= horizon_h:
                continue
            share = blk / pack_hours * _lognorm(r_util, 0.10)
            vp = th["pack_loss"] * exp_week_pack * share
            add("packaging", t0, blk, th["pack_water"] * exp_week_pack * share, vp,
                vp * 100.0 * der.C_beer / 1000.0)
    n_days = int(np.ceil(horizon_h / 24.0))
    for dday in range(n_days):
        v = th["util_water"] * exp_week_pack / 7.0 * _lognorm(r_util, al["cv_daily_utility"])
        add("utility", dday * 24.0, 24.0, v, 0.0, v * 100.0 * th["util_COD_mgL"] / 1e6)

    arr = {k2: np.asarray(v, dtype=float) for k2, v in ev.items()}
    meta = dict(wort_cast_total=wort_cast_total, n_brews=len(casts), n_fills=len(groups),
                occupancy_violations=occupancy_violations, exp_week_pack=exp_week_pack,
                beer_in_tanks_end=beer_in_tanks_end, slurry_total_hL=slurry_total_hL,
                C_beer=der.C_beer, C_wort=der.C_wort, slurry_COD_per_kg=der.slurry_COD_per_kg,
                horizon_h=horizon_h, liquid_residual_tank=lb['tank_in'] - lb['tank_out'],
                liquid_residual_bbt=lb['bbt_in'] - lb['bbt_out'], tank_in_hL=lb['tank_in'], cycles=cycles)
    return EventTable(arr["typ"].astype(int), arr["t0"], arr["dur"], arr["Vw"], arr["Vp"], arr["M"],
                      arr["ypool"], arr["sl"], meta, transfers)
