# Author: Ketney Otto
"""Discrete-event generation for a virtual brewery.

Events are produced from a physically consistent production calendar: brews -> fermenter fills
(earliest-available tank) -> yeast cropping (end of primary fermentation) -> second cropping
(end of maturation) -> transfer/filtration -> fermenter CIP; the transferred beer is held in a
bright-beer tank (BBT) and packaged in the first packaging block that STARTS at least 24 h after
transfer (so no packaging water or loss is generated before the beer is available, audit R06),
after which the BBT is cleaned. Cellar operations falling outside the staffed window are deferred
to the next window start (precedence is preserved because each step is scheduled from the
realised time of the previous one). A cellar operation must START inside a staffed window; once
started it is completed even if it ends after the end of the shift (automatic CIP, completion of
a transfer), and the booking calendar of structure M3 keeps the crew or CIP station occupied until
the operation ends. The share of operations that end after the shift is reported (audit R05).

Fermenter capacity is a hard constraint: a brew slot that would start a new fermenter fill while
no fermenter is free is not brewed (the brew is postponed to the next slot at which a tank is
free); the number of postponed slots is reported (audit C02). With `resources=True` (structure
M3) cellar operations (yeast cropping, transfer) and CIP runs additionally compete for a limited
number of cellar crews and CIP stations.

Every event E_j = (s_j, t_j, d_j, V_j, M_j) is stored with its water and product components so
that scenarios can act on the correct base. Random numbers come from independent generators per
entity class (common random numbers): a scenario change never shifts the random stream of
another component.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .params import Derived, derive, load_yaml

# event type codes
TYPES = ["wort_loss", "bh_rinse", "yeast1", "yeast2", "transfer", "cip_ferm", "filt", "cip_bbt",
         "packaging", "utility", "extra"]
T = {n: i for i, n in enumerate(TYPES)}
AREA = {"wort_loss": "brewhouse", "bh_rinse": "brewhouse", "yeast1": "fermentation", "yeast2": "fermentation",
        "transfer": "fermentation", "cip_ferm": "fermentation", "filt": "cellar", "cip_bbt": "cellar",
        "packaging": "packaging", "utility": "utilities", "extra": "unrepresented"}
FERM_TYPES = [T["yeast1"], T["yeast2"], T["transfer"], T["cip_ferm"]]
HS_TYPES = [T["yeast1"], T["yeast2"], T["transfer"]]          # high-strength streams (scenario S8)
CIP_TYPES = [T["cip_ferm"], T["cip_bbt"]]
CLEANING_TYPES = [T["bh_rinse"], T["cip_ferm"], T["cip_bbt"], T["filt"]]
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


def window_end(t: float, win: dict) -> float:
    """End (h since Monday 00:00) of the staffed window that contains t; inf for a continuous 7-day, 24-h window."""
    days, s0, e0 = set(win["days"]), float(win["start_h"]), float(win["end_h"])
    if s0 <= 0.0 and e0 >= 24.0 and len(days) == 7:
        return float("inf")
    day_index = int(np.floor(t / 24.0))
    return day_index * 24.0 + e0


def in_window_hours(win: dict) -> float:
    return len(win["days"]) * (float(win["end_h"]) - float(win["start_h"]))


class Resource:
    """Booking calendar of a resource with `n` identical units (structure M3)."""

    def __init__(self, n: int):
        self.n = max(1, int(n))
        self.s = [np.zeros(0) for _ in range(self.n)]
        self.e = [np.zeros(0) for _ in range(self.n)]

    def book(self, t: float, d: float, win: dict) -> float:
        best = None
        for u in range(self.n):
            tt = defer(t, win)
            for _ in range(10000):
                ov = (self.s[u] < tt + d) & (self.e[u] > tt)
                if not ov.any():
                    break
                tt = defer(float(self.e[u][ov].max()), win)
            if best is None or tt < best[0]:
                best = (tt, u)
        tt, u = best
        self.s[u] = np.append(self.s[u], tt)
        self.e[u] = np.append(self.e[u], tt + d)
        return tt


@dataclass
class EventTable:
    typ: np.ndarray
    t0: np.ndarray        # h
    dur: np.ndarray       # h
    Vw: np.ndarray        # hL water component (cleaning/rinse/process water)
    Vp: np.ndarray        # hL product-derived liquid (beer, wort, slurry) reaching the sewer
    M: np.ndarray         # kg COD reaching the sewer (represented + unrepresented origin)
    yeast_seg_pool: np.ndarray  # kg COD in drained slurry (base for segregation), zero elsewhere
    slurry_drained_hL: np.ndarray
    meta: Dict[str, float] = field(default_factory=dict)
    # one row per batch packaged within the horizon:
    # (t_packaged, packaged_hL, transferred_hL, t_transfer, i_transfer, i_packaging, i_bbt_cip, to_line_hL, pack_loss_hL)
    # i_* are indices into this table, so that scenarios can propagate recovered beer through the
    # transfer -> bright-beer tank -> packaging chain of the same batch (audit R02)
    transfers: np.ndarray | None = None
    # kg COD of unrepresented origin (structure M1) contained in M; zero for the represented COD. The origin
    # of a load is kept separately from the event type that releases it (audit R01).
    Mu: np.ndarray | None = None
    # hL of water released together with the unrepresented COD (variant of M1 in which the omitted sources carry their own
    # water, `extra_conc_gL` > 0); zero in M0-M4. Like Mu it is never modified by a scenario.
    Vu: np.ndarray | None = None

    def __post_init__(self):
        if self.Mu is None:
            self.Mu = np.zeros_like(self.M)
        if self.Vu is None:
            self.Vu = np.zeros_like(self.M)

    @property
    def Mrep(self) -> np.ndarray:
        """COD generated by the represented process events (kg)."""
        return self.M - self.Mu

    def __len__(self):
        return len(self.typ)


_LOGN_CACHE: dict = {}


def _lognorm(rng: np.random.Generator, cv: float, size=None):
    """Mean-1 lognormal multiplier with coefficient of variation cv. The two parameters depend on cv only and are
    computed once per cv with the same NumPy expressions as before (bit-identical draws)."""
    p = _LOGN_CACHE.get(cv)
    if p is None:
        s2 = np.log(1.0 + cv * cv)
        p = _LOGN_CACHE[cv] = (-0.5 * s2, np.sqrt(s2))
    return rng.lognormal(p[0], p[1], size)


def _truncnorm(rng: np.random.Generator, mean: float, sd: float, lo: float) -> float:
    """Normal(mean, sd) truncated below at lo (rejection sampling; audit C20)."""
    for _ in range(1000):
        x = rng.normal(mean, sd)
        if x >= lo:
            return float(x)
    return float(lo)


def generate(cfg: dict, th: Dict[str, float], seed: int | np.random.SeedSequence, par: dict | None = None,
             horizon_h: float | None = None, resources: bool = False) -> EventTable:
    par = par or load_yaml("parameters.yaml")
    al = par["aleatory"]
    sim = par["simulation"]
    if horizon_h is None:
        horizon_h = 24.0 * (sim["warmup_d"] + sim["horizon_d"])
    der: Derived = derive(th)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    r_brew, r_ferm, r_vol, r_mass, r_dur, r_util = [np.random.default_rng(s) for s in ss.spawn(6)]
    dmin = al["durations_min"]
    dscale = float(th.get("dur_scale", 1.0))

    # Duration draws: Generator.uniform(lo, hi) = lo + (hi - lo) * next_double, so blocks of doubles taken from the
    # same private stream (`r_dur` is used for durations only) give exactly the same values with far less call
    # overhead (verified bit-identical on 8e5 draws and on the full trajectory output, tests/test_performance.py).
    _blk = [[], 0]

    def dur(rng, key):
        lo, hi = dmin[key]
        if _blk[1] >= len(_blk[0]):
            _blk[0] = rng.random(1024).tolist(); _blk[1] = 0
        u = _blk[0][_blk[1]]; _blk[1] += 1
        return (lo + (hi - lo) * u) / 60.0 * dscale

    rows = []                                  # one tuple per event: (typ, t0, dur, Vw, Vp, M, ypool, sl)
    add_row = rows.append

    def add(tp, t0, d, Vw, Vp, M, ypool=0.0, sl=0.0):
        add_row((T[tp], t0, d, Vw, Vp, M, ypool, sl))

    Vb = float(cfg["brew_volume_hL"])
    cw, pw = cfg["cellar_window"], cfg["packaging_window"]
    n_weeks = int(np.ceil(horizon_h / 168.0))
    k = int(cfg["brews_per_tank"])
    n_tanks = int(cfg["n_tanks"])
    split = al["yeast_crop_split"]
    st = par.get("structural", {})
    crew = Resource(st.get("cellar_crews", 1)) if resources else None
    cipset = Resource(st.get("cip_sets", 1)) if resources else None

    # packaging blocks (one per packaging day); beer is assigned to blocks as it becomes available
    blk = float(pw["end_h"]) - float(pw["start_h"])
    blocks = [(7 * w + d) * 24.0 + float(pw["start_h"]) for w in range(n_weeks) for d in pw["days"]]
    blocks = np.array([b for b in blocks if b < horizon_h])
    block_beer = np.zeros(len(blocks)); block_loss = np.zeros(len(blocks))

    # ---- brews and fermenter cycles (fermenter capacity is a hard constraint) ------------
    slots = sorted((7 * w + d) * 24.0 + s for w in range(n_weeks) for d in cfg["brew_days"]
                   for s in cfg["brew_starts_h"])
    free_at = np.zeros(n_tanks)
    occupancy_violations = 0
    postponed = 0
    n_brews = 0
    group, tank_cur = [], None
    transfers = []
    beer_in_ferm_end = beer_in_bbt_end = 0.0
    slurry_total_hL = 0.0
    lb = dict(tank_in=0.0, tank_out=0.0, bbt_in=0.0, bbt_out=0.0, slurry_retained=0.0)
    cycles = []

    def run_cycle(g, tank):
        nonlocal slurry_total_hL, beer_in_ferm_end, beer_in_bbt_end
        Vt = Vb * len(g)
        t_full = g[-1]
        slurry_kg = th["slurry_kg_per_hL"] * Vt * _lognorm(r_ferm, al["cv_slurry"])
        p1 = _truncnorm(r_ferm, al["primary_ferm_d"]["mean"], al["primary_ferm_d"]["sd"], al["primary_ferm_d"]["min"])
        p2 = _truncnorm(r_ferm, al["maturation_d"]["mean"], al["maturation_d"]["sd"], al["maturation_d"]["min"])
        tdel = r_ferm.uniform(al["transfer_delay_h"]["low"], al["transfer_delay_h"]["high"])
        noise = _lognorm(r_vol, al["cv_event_volume"], 6)
        mnoise = _lognorm(r_mass, al["cv_event_mass"], 3)
        d_y1, d_y2, d_tr, d_cf, d_fi, d_cb = (dur(r_dur, "yeast"), dur(r_dur, "yeast"), dur(r_dur, "transfer"),
                                              dur(r_dur, "cip_ferm"), dur(r_dur, "filt"), dur(r_dur, "cip_bbt"))
        if resources:
            t_y1 = crew.book(t_full + 24.0 * p1, d_y1, cw)
            t_y2 = crew.book(t_y1 + d_y1 + 24.0 * p2, d_y2, cw)
            t_tr = crew.book(t_y2 + d_y2 + tdel, max(d_tr, d_fi), cw)
            t_cf = cipset.book(t_tr + max(d_tr, d_fi), d_cf, cw)
        else:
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
        i_transfer = len(rows)
        add("transfer", t_tr, d_tr, al["push_water_frac"] * Vt * noise[3], vloss, vloss * 100.0 * der.C_beer / 1000.0)
        add("filt", t_tr, d_fi, th["filt_water"] * Vt * noise[4], 0.0, 0.0)
        film = th["cip_film"] * Vt
        add("cip_ferm", t_cf, d_cf, th["cip_water_ratio"] * Vt * noise[5], film,
            film * 100.0 * der.C_beer / 1000.0 * mnoise[0])
        transferred = Vt - slurry_hL - vloss - film
        lb["tank_in"] += Vt
        lb["tank_out"] += slurry_hL + vloss + film + transferred
        lb["slurry_retained"] += slurry_hL * (1.0 - th["f_drain"])
        w_bbt = _lognorm(r_vol, al["cv_event_volume"])     # drawn for every cycle (stable random streams)
        if t_tr >= horizon_h:
            beer_in_ferm_end += transferred     # losses of this cycle are already emitted as events
            return
        # packaging: first packaging block that starts at or after transfer + 24 h (conditioning in the BBT);
        # the block's discharge therefore never precedes the availability of its beer (audit R06)
        t_ready = t_tr + 24.0
        ib = int(np.searchsorted(blocks, t_ready - 1e-9, side="left"))
        if ib >= len(blocks):
            beer_in_bbt_end += transferred
            return
        t_pack = float(blocks[ib])
        film_b = th["cip_film"] * transferred
        to_line = transferred - film_b
        loss_p = th["pack_loss"] * to_line
        packaged = to_line - loss_p
        block_beer[ib] += to_line; block_loss[ib] += loss_p
        t_bb = defer(blocks[ib] + blk, cw) if not resources else cipset.book(blocks[ib] + blk, d_cb, cw)
        i_bbt = len(rows)
        add("cip_bbt", t_bb, d_cb, th["cip_water_ratio"] * transferred * w_bbt,
            film_b, film_b * 100.0 * der.C_beer / 1000.0 * mnoise[1])
        lb["bbt_in"] += transferred
        lb["bbt_out"] += film_b + packaged + loss_p
        transfers.append([t_pack, packaged, transferred, t_tr, i_transfer, ib, i_bbt, to_line, loss_p])

    for s in slots:
        t_start = s + r_brew.exponential(al["brew_delay_h"]["mean"])
        t_cast = t_start + float(cfg["brewhouse_cycle_h"])
        if t_cast >= horizon_h:
            continue
        if not group:                         # this brew would start a new fermenter fill
            tank = int(np.argmin(free_at))
            if free_at[tank] > t_cast:        # no fermenter free: postpone (slot not brewed)
                postponed += 1
                continue
            tank_cur = tank
            free_at[tank] = np.inf            # tank reserved from the first fill
        n_brews += 1
        vloss = th["wort_loss"] * Vb * _lognorm(r_vol, al["cv_event_volume"])
        add("wort_loss", t_cast - 1.0, dur(r_dur, "wort_loss"), 0.0, vloss,
            vloss * 100.0 * der.C_wort / 1000.0 * _lognorm(r_mass, 0.05))
        add("bh_rinse", t_cast - 0.5, dur(r_dur, "bh_rinse"),
            th["bh_water"] * Vb * _lognorm(r_vol, al["cv_event_volume"]), th["cip_film"] * Vb,
            th["cip_film"] * Vb * 100.0 * der.C_wort / 1000.0 * _lognorm(r_mass, al["cv_event_mass"]))
        group.append(t_cast)
        if len(group) == k:
            run_cycle(group, tank_cur)
            group = []
    beer_in_ferm_end += Vb * len(group)       # incomplete fill at the end of the horizon
    cyc = np.array([(c[0], c[1], c[7]) for c in cycles]) if cycles else np.zeros((0, 3))
    for tnk in np.unique(cyc[:, 0]) if len(cyc) else []:
        cc = cyc[cyc[:, 0] == tnk]
        cc = cc[np.argsort(cc[:, 1])]
        occupancy_violations += int((cc[1:, 1] < cc[:-1, 2] - 1e-9).sum())
    transfers = np.array(transfers, dtype=float) if transfers else np.zeros((0, 9))

    # ---- packaging blocks (volume follows the beer actually packaged) and utilities --------
    pack_event = {}
    for ib, t0 in enumerate(blocks):
        if block_beer[ib] <= 0:
            continue
        vp = block_loss[ib]
        pack_event[ib] = len(rows)
        add("packaging", t0, blk, th["pack_water"] * (block_beer[ib] - vp), vp, vp * 100.0 * der.C_beer / 1000.0)
    if len(transfers):
        transfers[:, 5] = [pack_event[int(b)] for b in transfers[:, 5]]
    weeks_brews = len(cfg["brew_days"]) * len(cfg["brew_starts_h"])
    exp_week_pack = weeks_brews * Vb * (1.0 - th["slurry_kg_per_hL"] / SLURRY_DENSITY / 100.0
                                        - th["transfer_loss"] - 2 * th["cip_film"]) * (1.0 - th["pack_loss"])
    n_days = int(np.ceil(horizon_h / 24.0))
    for dday in range(n_days):
        v = th["util_water"] * exp_week_pack / 7.0 * _lognorm(r_util, al["cv_daily_utility"])
        add("utility", dday * 24.0, 24.0, v, 0.0, v * 100.0 * th["util_COD_mgL"] / 1e6)

    tab = np.asarray(rows, dtype=float).reshape(-1, 8)
    arr = {k2: np.ascontiguousarray(tab[:, j]) for j, k2 in enumerate(["typ", "t0", "dur", "Vw", "Vp", "M", "ypool", "sl"])}
    # share of cellar operations that end after the end of the staffed window in which they started (audit R05)
    ops = np.isin(arr["typ"].astype(int), [T["yeast1"], T["yeast2"], T["transfer"], T["cip_ferm"], T["cip_bbt"]])
    beyond = [t0 + d > window_end(t0, cw) + 1e-9 for t0, d in zip(arr["t0"][ops], arr["dur"][ops])]
    ops_beyond = float(np.mean(beyond)) if len(beyond) else 0.0
    meta = dict(pack_loss=th["pack_loss"], cip_film=th["cip_film"], pack_water=th["pack_water"], ops_beyond_shift=ops_beyond, wort_cast_total=Vb * n_brews, n_brews=n_brews, n_slots=len(slots), postponed_brews=postponed,
                n_fills=len(cycles), occupancy_violations=occupancy_violations, exp_week_pack=exp_week_pack,
                beer_in_ferm_end=beer_in_ferm_end, beer_in_bbt_end=beer_in_bbt_end, slurry_total_hL=slurry_total_hL,
                C_beer=der.C_beer, C_wort=der.C_wort, slurry_COD_per_kg=der.slurry_COD_per_kg,
                horizon_h=horizon_h, liquid_residual_tank=lb["tank_in"] - lb["tank_out"],
                liquid_residual_bbt=lb["bbt_in"] - lb["bbt_out"], tank_in_hL=lb["tank_in"], slurry_retained_hL=lb["slurry_retained"], cycles=cycles)
    return EventTable(arr["typ"].astype(int), arr["t0"], arr["dur"], arr["Vw"], arr["Vp"], arr["M"],
                      arr["ypool"], arr["sl"], meta, transfers)


def add_unrepresented(ev: EventTable, factor: float, intermittent: float, cfg: dict, conc_gL: float = 0.0) -> EventTable:
    """Structure M1: COD load not represented by the reference model (detergents, spent-grain and
    trub liquors, kieselguhr runs, bottle washing, lubricants). Its mass is `factor` times the COD
    generated by the represented events; a share `intermittent` is released with the cleaning
    events (in proportion to their water volume, so it shares their timing) and the rest as a
    continuous load during the production (cellar) window. No volume is added. The load is not
    affected by any scenario. Its ORIGIN is recorded in `Mu` and stays 'unrepresented' in every
    balance and attribution, whatever event releases it (audit R01); `M` is the total discharged.
    With `conc_gL` > 0 (sensitivity variant of M1) the omitted sources also carry water: each kg of
    unrepresented COD is released with 1/conc_gL m3 of water (a stream of concentration `conc_gL` in g/L),
    with the same timing as its mass; this water is additional fresh water (it enters SFWC and SWWG) and is
    recorded in `Vu`, which no scenario modifies."""
    if factor <= 0:
        return ev
    rep = float(ev.Mrep.sum())
    extra = factor * rep
    m_int = intermittent * extra
    m_con = extra - m_int
    clean = np.isin(ev.typ, CLEANING_TYPES)
    w = ev.Vw * clean
    add_M = np.where(clean, m_int * w / max(w.sum(), 1e-12), 0.0)
    cw = cfg["cellar_window"]
    horizon = float(ev.meta["horizon_h"])
    days = [d for d in range(int(np.ceil(horizon / 24.0))) if (d % 7) in set(cw["days"])]
    s, e = float(cw["start_h"]), float(cw["end_h"])
    t_c = np.array([d * 24.0 + s for d in days if d * 24.0 + s < horizon])
    d_c = np.full(len(t_c), e - s)
    m_c = np.full(len(t_c), m_con / max(len(t_c), 1))
    n = len(t_c)
    meta = dict(ev.meta, extra_COD_kg=extra)
    k_v = 10.0 / conc_gL if conc_gL > 0 else 0.0           # hL of water per kg COD (1 kg / (conc_gL kg m-3) = 1/conc_gL m3)
    add_V = add_M * k_v
    v_c = m_c * k_v
    if conc_gL > 0:
        meta["extra_water_hL"] = float(k_v * extra)
    return EventTable(np.concatenate([ev.typ, np.full(n, T["extra"])]), np.concatenate([ev.t0, t_c]),
                      np.concatenate([ev.dur, d_c]), np.concatenate([ev.Vw, np.zeros(n)]),
                      np.concatenate([ev.Vp, np.zeros(n)]), np.concatenate([ev.M + add_M, m_c]),
                      np.concatenate([ev.yeast_seg_pool, np.zeros(n)]), np.concatenate([ev.slurry_drained_hL, np.zeros(n)]),
                      meta, ev.transfers, np.concatenate([ev.Mu + add_M, m_c]), np.concatenate([ev.Vu + add_V, v_c]))
