# Author: Ketney Otto
"""Additional verification tests introduced after the independent audit (K.2)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sbrew import monte_carlo, params, simulate                    # noqa: E402
from sbrew.events import T, defer, generate                        # noqa: E402
from sbrew.indicators import aggregate                             # noqa: E402
from sbrew.scenarios import apply                                  # noqa: E402

PAR = params.load_yaml("parameters.yaml")
BR = params.load_yaml("breweries.yaml")
SC = params.load_yaml("scenarios.yaml")
H = 24.0 * (PAR["simulation"]["warmup_d"] + PAR["simulation"]["horizon_d"])


def extreme_theta(hi=True):
    th = {}
    for n, sp in PAR["epistemic"].items():
        th[n] = float(sp["high"] if hi else sp["low"])
    return th


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
@pytest.mark.parametrize("resources", [False, True])
def test_no_occupancy_conflicts(cfg, resources):
    for i in range(6):
        th = extreme_theta(hi=bool(i % 2))
        th["dur_scale"] = 1.5
        ev = generate(BR[cfg], th, np.random.SeedSequence([7, i]), PAR, H, resources=resources)
        assert ev.meta["occupancy_violations"] == 0
        cyc = np.array([(c[0], c[1], c[7]) for c in ev.meta["cycles"]])
        for tank in np.unique(cyc[:, 0]):
            cc = cyc[cyc[:, 0] == tank]; cc = cc[np.argsort(cc[:, 1])]
            assert np.all(cc[1:, 1] >= cc[:-1, 2] - 1e-9)


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_full_plant_liquid_balance(cfg):
    """Independent balance over the whole horizon: wort cast = liquid leaving the cellar."""
    th = params.nominal()
    ev = generate(BR[cfg], th, np.random.SeedSequence([11]), PAR, H)
    Vb = float(BR[cfg]["brew_volume_hL"])
    cast = ev.meta["n_brews"] * Vb
    nonwort_Vp = ev.Vp[~np.isin(ev.typ, [T["wort_loss"], T["bh_rinse"]])].sum()   # brewhouse losses precede cast-out
    out = (nonwort_Vp + ev.meta["slurry_retained_hL"] + ev.transfers[:, 1].sum()
           + ev.meta["beer_in_ferm_end"] + ev.meta["beer_in_bbt_end"])
    assert abs(cast - out) / cast < 1e-9


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_packaging_inventory_conservation(cfg):
    ev = generate(BR[cfg], params.nominal(), np.random.SeedSequence([12]), PAR, H)
    tr = ev.transfers
    pack_loss = ev.Vp[ev.typ == T["packaging"]].sum()
    film_b = ev.Vp[ev.typ == T["cip_bbt"]].sum()
    assert abs(tr[:, 2].sum() - (tr[:, 1].sum() + pack_loss + film_b)) / tr[:, 2].sum() < 1e-9
    assert np.all(tr[:, 0] >= tr[:, 3] + 24.0 - 1e-9)        # packaged after >= 24 h in the BBT


def _pvol(d, ev=None):
    """Product-derived liquid to the sewer per event (hL): total volume minus the water component."""
    return d.V * 10.0 - d.Vw_m3 * 10.0


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
@pytest.mark.parametrize("scen", ["S7", "S10", "S11"])
def test_recovered_beer_conserved_along_the_batch_chain(cfg, scen):
    """R02: beer that is no longer lost must reappear as packaged product, as extra residual film in the bright-beer
    tank cleaning and as extra packaging loss, so that the product liquid of every batch is conserved."""
    th = params.nominal()
    ev = generate(BR[cfg], th, np.random.SeedSequence([21]), PAR, H)
    d0 = apply(ev, SC["S0"], SC["options"]); ds = apply(ev, SC[scen], SC["options"])
    tr = ev.transfers
    # batches that are packaged inside the horizon (the saved beer of the others stays in the tank at the end)
    chain = np.zeros(len(ev), bool)
    chain[tr[:, 4].astype(int)] = True; chain[tr[:, 5].astype(int)] = True; chain[tr[:, 6].astype(int)] = True
    tot0 = _pvol(d0)[chain].sum() + tr[:, 1].sum()
    tots = _pvol(ds)[chain].sum() + (tr[:, 1] + ds.beer_gain_hL).sum()
    assert tots == pytest.approx(tot0, rel=1e-10)
    assert ds.beer_gain_hL.min() >= 0 and ds.beer_gain_hL.sum() > 0
    # the extra loss at the filler carries the COD of beer (same strength as the baseline packaging loss)
    for ty in (T["transfer"], T["packaging"]):
        m = ev.typ == ty
        np.testing.assert_allclose(ds.M[m], _pvol(ds)[m] * ev.meta["C_beer"] * 0.1, rtol=1e-9)
    # packaging water per hL packaged is unchanged by the scenario (it follows the beer actually packaged)
    pk = ev.typ == T["packaging"]; r = float(SC[scen].get("water_red", 0.0))
    w0 = d0.Vw_m3[pk].sum() * 10.0 / tr[:, 1].sum()
    ws = ds.Vw_m3[pk].sum() * 10.0 / (tr[:, 1] + ds.beer_gain_hL).sum()
    assert ws == pytest.approx(w0 * (1.0 - r), rel=1e-9)


def test_functional_unit_counts_recovered_beer_when_packaged():
    th = params.nominal()
    out = simulate.run("B2", th, np.random.SeedSequence([13]), scenarios=["S0", "S2", "S7"])
    ev = generate(BR["B2"], th, np.random.SeedSequence([13]), PAR, H)
    d7 = apply(ev, SC["S7"], SC["options"])
    lo = 24.0 * PAR["simulation"]["warmup_d"]
    tr = ev.transfers
    inb = (tr[:, 0] >= lo) & (tr[:, 0] < H)
    assert out["S7"]["beer_hL"] - out["S0"]["beer_hL"] == pytest.approx(d7.beer_gain_hL[inb].sum(), rel=1e-12)
    assert out["S7"]["beer_hL"] > out["S0"]["beer_hL"]
    assert out["S2"]["beer_hL"] == out["S0"]["beer_hL"]
    assert np.allclose(apply(ev, SC["S0"], SC["options"]).M, ev.M)


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_packaging_never_precedes_availability_of_beer(cfg):
    """R06: the packaging discharge of a batch starts at a packaging block that begins at least 24 h after the
    transfer, so no packaging water or loss is generated before the beer exists."""
    ev = generate(BR[cfg], params.nominal(), np.random.SeedSequence([22]), PAR, H)
    tr = ev.transfers
    ipk = tr[:, 5].astype(int)
    assert np.all(ev.typ[ipk] == T["packaging"])
    np.testing.assert_allclose(ev.t0[ipk], tr[:, 0])
    assert np.all(ev.t0[ipk] >= tr[:, 3] + 24.0 - 1e-9)
    # packaging block volume equals the beer routed to it
    for i in np.unique(ipk):
        sel = ipk == i
        assert ev.Vp[i] == pytest.approx(tr[sel, 8].sum(), rel=1e-12)


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
@pytest.mark.parametrize("scen", ["S1", "S4", "S6", "S7", "S11"])
def test_unrepresented_cod_keeps_its_origin_and_is_untouched_by_scenarios(cfg, scen):
    """R01: the unrepresented COD (M1) is attributed to its origin whichever event releases it, and no scenario changes it."""
    th = params.nominal()
    sp = dict(extra_cod_factor=1.2, extra_intermittent=0.5, atten_tau_h=0.0)
    ev = simulate.build_events(cfg, th, np.random.SeedSequence([23]), "M1", sp, H)
    assert ev.Mu.sum() == pytest.approx(ev.meta["extra_COD_kg"], rel=1e-12)
    assert ev.Mu.sum() == pytest.approx(1.2 * ev.Mrep.sum(), rel=1e-12)
    assert (ev.Mu[ev.typ == T["cip_ferm"]] > 0).all() or cfg == "B1"      # released with cleaning events ...
    assert ev.Mrep.min() >= -1e-12                                        # ... but never subtracted from represented COD
    ds = apply(ev, SC[scen], SC["options"])
    assert ds.Mu.sum() == pytest.approx(ev.Mu.sum(), rel=1e-12)
    assert (ds.M - ds.Mu).min() >= -1e-9


def test_fermentation_cod_is_the_same_with_and_without_unrepresented_load():
    """R01: adding unrepresented COD must not change the absolute COD attributed to fermentation events, only its share."""
    th = params.nominal()
    sp1 = dict(extra_cod_factor=1.0, extra_intermittent=0.6, atten_tau_h=0.0)
    r0 = simulate.run("B2", th, np.random.SeedSequence([24]), scenarios=["S0"], structure="M0")["S0"]
    r1 = simulate.run("B2", th, np.random.SeedSequence([24]), scenarios=["S0"], structure="M1", sp=sp1)["S0"]
    assert r1["ferm_COD_share"] * r1["gen_COD_kg"] == pytest.approx(r0["ferm_COD_share"] * r0["gen_COD_kg"], rel=1e-9)
    shares = [r1[f"COD_share_{a}"] for a in simulate.AREAS]
    assert sum(shares) == pytest.approx(1.0, abs=1e-12)
    # factor 1 doubles the COD generated over the horizon; the analysis window sees about half of it as unrepresented
    assert r1["COD_share_unrepresented"] == pytest.approx(0.5, abs=0.05)
    assert r1["ferm_COD_share"] < r0["ferm_COD_share"]


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
@pytest.mark.parametrize("c_ret", [100.0, 1e7])
def test_cip_reuse_inventory_conserves_water_and_cod(cfg, c_ret):
    """R03: water and COD removed from the discharge of a cleaning are either released with a later cleaning or still
    in the rinse inventory at the end; a stock can never supply more than it holds, and no discharge can become negative,
    also when the carried concentration is so high that the removal is capped by the COD actually discharged."""
    th = params.nominal()
    ev = generate(BR[cfg], th, np.random.SeedSequence([25]), PAR, H)
    opt = dict(SC["options"], reuse_return_COD_mgL=c_ret)
    d0 = apply(ev, SC["S0"], opt); d4 = apply(ev, SC["S4"], opt)
    inv_v, inv_m = d4.cip_inventory
    assert (d4.Vf_m3.sum() - d4.Vw_m3.sum()) == pytest.approx(inv_v, rel=1e-9, abs=1e-9)    # water: fresh - drained = stored
    assert d4.M.sum() + inv_m == pytest.approx(d0.M.sum(), rel=1e-9)                         # COD: discharged + stored = baseline
    assert d4.M.min() >= -1e-12 and d4.Vf_m3.min() >= -1e-12 and d4.Vw_m3.min() >= -1e-12
    assert d4.Vf_m3.sum() < d0.Vf_m3.sum()                                                    # reuse saves fresh water
    assert d4.recovered_ev_m3.sum() <= d0.Vw_m3[np.isin(ev.typ, [T["cip_ferm"], T["cip_bbt"]])].sum()   # never more than the CIP water


def test_cip_reuse_draws_only_from_earlier_cleanings():
    th = params.nominal()
    ev = generate(BR["B1"], th, np.random.SeedSequence([26]), PAR, H)
    d4 = apply(ev, SC["S4"], SC["options"]); d0 = apply(ev, SC["S0"], SC["options"])
    for code in (T["cip_ferm"], T["cip_bbt"]):
        idx = np.where(ev.typ == code)[0]; idx = idx[np.argsort(ev.t0[idx])]
        assert d4.recovered_ev_m3[idx[0]] == 0.0                     # nothing stored before the first cleaning
        stored = d0.Vw_m3[idx] * 0.4 * 0.8                           # final-rinse share 0.4, recovery efficiency 0.8
        assert np.all(np.cumsum(d4.recovered_ev_m3[idx]) <= np.cumsum(stored) + 1e-12)   # cumulative use <= cumulative stock


@pytest.mark.parametrize("profile", ["rect", "firstflush"])
def test_window_weights_follow_the_scenario_and_the_profile(profile):
    """R07: with durations that change with the scenario and a mass profile that is not uniform in time, the event-based
    window sums must equal the integrated series, for volume and for mass separately."""
    from sbrew.profiles import window_fraction
    th = params.nominal()
    ev = generate(BR["B2"], th, np.random.SeedSequence([27]), PAR, H)
    opt = dict(SC["options"], duration_mode="proportional")
    d = apply(ev, SC["S3"], opt)
    assert (d.dur != ev.dur).any()
    dt = 0.25; n = int(round(H / dt)); w0 = int(round(24.0 * PAR["simulation"]["warmup_d"] / dt))
    Q, L = simulate.series(d, n, dt, profile)
    lo = w0 * dt
    wv = window_fraction(d.t0, d.dur, lo, H, "rect"); wm = window_fraction(d.t0, d.dur, lo, H, profile)
    assert Q[w0:].sum() == pytest.approx((d.V * wv).sum(), rel=1e-9)
    assert L[w0:].sum() == pytest.approx((d.M * wm).sum(), rel=1e-9)
    # an event that straddles the start of the window: 25 % of its time but 40 % of its first-flush mass lie inside
    t0, du = np.array([lo - 0.5]), np.array([2.0])
    assert window_fraction(t0, du, lo, H, "rect")[0] == pytest.approx(0.75)
    assert window_fraction(t0, du, lo, H, "firstflush")[0] == pytest.approx(0.4)
    for prof in ("rect", "firstflush"):
        b = simulate.bin_profile(t0, du, np.array([1.0]), n, dt, prof)
        assert b[w0:].sum() == pytest.approx(window_fraction(t0, du, lo, H, prof)[0], rel=1e-9)


def test_held_tank_concentration_uses_consistent_mass_and_volume():
    """R04: a stream of constant concentration keeps that concentration at the outlet of the holding tank."""
    rng = np.random.default_rng(5)
    n, dt, per_day = 96 * 60, 0.25, 96
    Q = rng.gamma(0.4, 3.0, n); L = 2.5 * Q               # 2500 mg/L at all times
    c = simulate.held_daily_concentration(L, Q, dt, 96 * 10, per_day, 36.0)
    np.testing.assert_allclose(c, 2500.0, rtol=1e-9)
    c2 = simulate.held_daily_concentration(np.where(np.arange(n) % 50 == 0, 40.0, 0.5) * 1.0, Q, dt, 96 * 10, per_day, 36.0)
    assert np.nanstd(c2) / np.nanmean(c2) > 0.0


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_cellar_operations_start_in_window_and_overrun_is_reported(cfg):
    """R05: operations start inside the staffed window (also under M3); those that end after the shift are counted."""
    from sbrew.events import window_end
    th = params.nominal(); th["dur_scale"] = 1.5
    win = BR[cfg]["cellar_window"]
    for res in (False, True):
        ev = generate(BR[cfg], th, np.random.SeedSequence([28]), PAR, H, resources=res)
        ops = np.isin(ev.typ, [T["yeast1"], T["yeast2"], T["transfer"], T["cip_ferm"], T["cip_bbt"]])
        for t in ev.t0[ops]:
            assert defer(t, win) == pytest.approx(t)
        end = np.array([window_end(t, win) for t in ev.t0[ops]])
        beyond = (ev.t0[ops] + ev.dur[ops] > end + 1e-9).mean()
        assert ev.meta["ops_beyond_shift"] == pytest.approx(beyond)
        if cfg == "B3":
            assert beyond == 0.0                                   # continuous 24 h / 7 d cellar
        else:
            assert 0.0 < beyond < 0.5


def test_resource_booking_has_no_overlaps_and_respects_windows():
    from sbrew.events import Resource
    win = {"days": [0, 1, 2, 3, 4], "start_h": 7.0, "end_h": 15.0}
    r = Resource(1)
    t = [r.book(8.0, 3.0, win) for _ in range(6)]
    s = np.array(t); e = s + 3.0
    assert np.all(s[1:] >= e[:-1] - 1e-12)                        # one unit: strictly sequential
    assert all(defer(x, win) == pytest.approx(x) for x in t)      # every start inside a staffed window
    r2 = Resource(2)
    t2 = [r2.book(8.0, 3.0, win) for _ in range(2)]
    assert t2 == [8.0, 8.0]                                       # two units can run in parallel


def test_fixed_capacity_across_realizations():
    th = params.nominal()
    a = simulate.run("B2", th, np.random.SeedSequence([1]), scenarios=["S0", "S9"])["_meta"]["design"]
    b = simulate.run("B2", th, np.random.SeedSequence([2]), scenarios=["S0", "S2", "S9"])["_meta"]["design"]
    assert a == b


def test_epistemic_threshold_invariance():
    th = monte_carlo.outer_draws("B1", 2, 5)[0]
    sps = monte_carlo.structural_draws("B1", 2, 5)
    rows, _ = monte_carlo._task(("B1", 0, 3, th[0], 5, ["S0", "S9"], {}, sps[0]))
    rates = {r["rateB_kgh"] for r in rows}
    assert len(rates) == 1
    assert rates.pop() == pytest.approx(np.mean([r["mean_L_kgh"] for r in rows if r["scenario"] == "S0"]))


def test_analysis_window_mass_closure():
    th = params.nominal()
    ev = generate(BR["B3"], th, np.random.SeedSequence([14]), PAR, H)
    d = apply(ev, SC["S0"], SC["options"])
    dt = 0.25; n = int(round(H / dt)); w0 = int(round(24.0 * PAR["simulation"]["warmup_d"] / dt))
    Q, L = simulate.series(d, n, dt)
    w = simulate.overlap_fraction(d.t0, d.dur, w0 * dt, H)
    assert L[w0:].sum() == pytest.approx((d.M * w).sum(), rel=1e-9)
    assert Q[w0:].sum() == pytest.approx((d.V * w).sum(), rel=1e-9)


def test_temporal_aggregation_consistency():
    rng = np.random.default_rng(3)
    x = rng.random(96 * 10)
    for m in (2, 4, 8, 96):
        assert aggregate(x, m).sum() == pytest.approx(x.sum())


def test_unrepresented_load_and_attenuation_conserve_mass():
    th = params.nominal()
    sp = dict(extra_cod_factor=1.0, extra_intermittent=0.5, atten_tau_h=0.0)
    ev0 = simulate.build_events("B2", th, np.random.SeedSequence([15]), "M0", sp, H)
    ev1 = simulate.build_events("B2", th, np.random.SeedSequence([15]), "M1", sp, H)
    assert ev1.M.sum() == pytest.approx(2.0 * ev0.M.sum())
    assert ev1.Vw.sum() + ev1.Vp.sum() == pytest.approx(ev0.Vw.sum() + ev0.Vp.sum())
    from sbrew.equalization import linear_reservoir
    x = np.zeros(2000); x[100:110] = 5.0
    y = linear_reservoir(x, 2.0, 0.25)
    assert y.sum() == pytest.approx(x.sum(), rel=1e-6)
    assert y.max() < x.max()


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_cip_reuse_waits_for_the_end_of_the_cleaning_that_produces_the_rinse(cfg):
    """R03 (temporal availability): in the reference structure cleanings of the same kind overlap; a pre-rinse can only use
    rinses of cleanings that have already ended, so cumulative use at the start of each cleaning never exceeds the
    cumulative final-rinse stock of cleanings that finished by then."""
    th = params.nominal()
    ev = generate(BR[cfg], th, np.random.SeedSequence([31]), PAR, H)
    d4 = apply(ev, SC["S4"], SC["options"])
    n_overlap = 0
    for code in (T["cip_ferm"], T["cip_bbt"]):
        idx = np.where(ev.typ == code)[0]; idx = idx[np.argsort(ev.t0[idx], kind="stable")]
        end = ev.t0[idx] + ev.dur[idx]
        n_overlap += int((ev.t0[idx][1:] < end[:-1] - 1e-9).sum())
        for k, j in enumerate(idx):
            produced = d4.stored_ev_m3[idx[end <= ev.t0[j] + 1e-9]].sum()          # stock of cleanings finished before this one starts
            used = d4.recovered_ev_m3[idx[: k + 1]].sum()                           # use up to and including this cleaning
            assert used <= produced + 1e-9
            produced_m = d4.stored_cod_ev_kg[idx[end <= ev.t0[j] + 1e-9]].sum()    # the same for the COD carried by the rinse
            used_m = d4.back_cod_ev_kg[idx[: k + 1]].sum()
            assert used_m <= produced_m + 1e-9
    assert n_overlap > 0            # the situation is present in the realisation, so the test is not vacuous


def test_cip_reuse_without_overlap_is_unchanged_by_the_availability_rule():
    """If cleanings never overlap, 'available at the end of the cleaning' coincides with 'available after the previous
    cleaning in the sequence': the M3/M4 structures (limited CIP stations) must give the same reused water as a chain
    in which each cleaning draws on the stock left by the previous ones (all three configurations)."""
    th = params.nominal()
    for cfg in ("B1", "B2", "B3"):
        ev = generate(BR[cfg], th, np.random.SeedSequence([32]), PAR, H, resources=True)
        d0 = apply(ev, SC["S0"], SC["options"]); d4 = apply(ev, SC["S4"], SC["options"])
        for code in (T["cip_ferm"], T["cip_bbt"]):
            idx = np.where(ev.typ == code)[0]; idx = idx[np.argsort(ev.t0[idx], kind="stable")]
            assert np.all(ev.t0[idx][1:] >= (ev.t0[idx] + ev.dur[idx])[:-1] - 1e-9)   # no overlap in the booked schedule
            s_v = 0.0
            for i in idx:                                                               # sequential reference rule
                u = min(s_v, d0.Vw_m3[i]); s_v -= u
                assert d4.recovered_ev_m3[i] == pytest.approx(u, rel=1e-9, abs=1e-12), cfg
                s_v += d4.stored_ev_m3[i]


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_window_edge_inventories_reconcile_with_the_end_of_horizon_inventory(cfg):
    """R02/R03 (inventories at the window limits): the stock at the end of the horizon equals the stock built minus
    the stock used up to that time, the stock never becomes negative at any time, and the beer recovered at a transfer and
    still in the bright-beer tank at the end is reported separately from the beer packaged in the window."""
    from sbrew.scenarios import bbt_recovered_beer, cip_stock_at
    th = params.nominal()
    ev = generate(BR[cfg], th, np.random.SeedSequence([33]), PAR, H)
    d4 = apply(ev, SC["S4"], SC["options"]); d11 = apply(ev, SC["S11"], SC["options"])
    t_lo = 24.0 * PAR["simulation"]["warmup_d"]
    for t in np.linspace(0.0, H, 60):
        v, m = cip_stock_at(ev, d4, t)
        assert v >= -1e-9 and m >= -1e-9
    v_end, m_end = cip_stock_at(ev, d4, 1e12)                                           # after every cleaning has ended
    assert v_end == pytest.approx(d4.cip_inventory[0], rel=1e-9, abs=1e-9)
    assert m_end == pytest.approx(d4.cip_inventory[1], rel=1e-9, abs=1e-9)
    v_lo, _ = cip_stock_at(ev, d4, t_lo); v_hi, _ = cip_stock_at(ev, d4, H)
    assert v_lo >= -1e-9 and v_hi >= -1e-9                   # stores at the window start and end (cleanings after H may still draw on v_hi)
    assert v_hi <= d4.stored_ev_m3.sum() + 1e-9
    g_in, g_out = bbt_recovered_beer(ev, d11, SC["S11"], t_lo, H)
    assert g_in >= 0.0 and g_out >= 0.0
    assert bbt_recovered_beer(ev, d4, SC["S4"], t_lo, H) == (0.0, 0.0)                  # S4 does not recover beer
    tr = ev.transfers
    b = float(SC["S11"]["beer_loss_red"])
    tracked = set(tr[:, 4].astype(int).tolist())
    n_transfer_win = int(((ev.typ == T["transfer"]) & (ev.t0 >= t_lo) & (ev.t0 < H)).sum())
    n_held = n_transfer_win - len([i for i in tracked if t_lo <= ev.t0[i] < H])
    assert (g_out > 0.0) == (n_held > 0)                                                # held batches <-> held recovered beer
    # magnitudes: (a) the production gain of batches transferred before the window and packaged in it, recomputed row by
    # row, never exceeds the total gain credited to the window; (b) the beer held at the end equals the beer returned to the
    # tank at all transfers of the window minus that of the batches that were followed to the filler (a different route)
    gain_win = d11.beer_gain_hL[(tr[:, 0] >= t_lo) & (tr[:, 0] < H)].sum()
    g_in_rows = sum(float(d11.beer_gain_hL[k]) for k in range(len(tr)) if tr[k, 3] < t_lo <= tr[k, 0])
    assert g_in == pytest.approx(g_in_rows, rel=1e-12, abs=1e-12) and g_in <= gain_win + 1e-9
    win_tr = np.where((ev.typ == T["transfer"]) & (ev.t0 >= t_lo) & (ev.t0 < H))[0]
    tracked_win = [i for i in win_tr if i in tracked]
    assert g_out == pytest.approx(b * (ev.Vp[win_tr].sum() - ev.Vp[tracked_win].sum()), rel=1e-9, abs=1e-9)
    assert g_out <= b * ev.Vp[win_tr].sum() + 1e-9


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
@pytest.mark.parametrize("scen", ["S0", "S3", "S4", "S6", "S10", "S11"])
@pytest.mark.parametrize("conc", [5.0, 20.0])
def test_water_of_unrepresented_sources_is_additional_fresh_water_and_untouched_by_scenarios(cfg, scen, conc):
    """Variant of M1 with associated volume: each kg of unrepresented COD is released with 1/conc m3 of water at the same
    time as its mass; the mass and timing are those of M1, the water is additional fresh water, and no scenario changes it."""
    th = params.nominal()
    sp = dict(extra_cod_factor=1.2, extra_intermittent=0.5, atten_tau_h=0.0)
    ev0 = simulate.build_events(cfg, th, np.random.SeedSequence([25]), "M1", dict(sp), H)      # a SeedSequence is stateful: one per call
    ev1 = simulate.build_events(cfg, th, np.random.SeedSequence([25]), "M1", dict(sp, extra_conc_gL=conc), H)
    assert ev0.Vu.sum() == 0.0
    assert np.array_equal(ev0.M, ev1.M) and np.array_equal(ev0.t0, ev1.t0) and np.array_equal(ev0.dur, ev1.dur)
    assert ev1.Vu.sum() * 0.1 == pytest.approx(ev1.Mu.sum() / conc, rel=1e-12)            # m3 = kg / (g/L)
    assert np.all(ev1.Vu * 0.1 == pytest.approx(ev1.Mu / conc, rel=1e-12, abs=1e-12))     # event by event
    d0 = apply(ev0, SC[scen], dict(SC["options"])); d1 = apply(ev1, SC[scen], dict(SC["options"]))
    assert np.array_equal(d0.M, d1.M) and np.array_equal(d0.dur, d1.dur)
    assert np.allclose(d1.V - d0.V, ev1.Vu * 0.1, rtol=0, atol=1e-12)                      # only the associated water is added
    assert d1.fresh_events_m3 - d0.fresh_events_m3 == pytest.approx(ev1.Vu.sum() * 0.1, rel=1e-12)
    assert np.allclose(d1.Vw_m3 - d0.Vw_m3, ev1.Vu * 0.1, rtol=0, atol=1e-12)              # water balance of the events closes


def test_associated_water_dilutes_but_does_not_change_the_unrepresented_load_in_a_run():
    """End to end: SCL is that of M1, SFWC and SWWG rise, FWCOD falls, the design values (thresholds, tanks) follow the structure."""
    th = params.nominal()
    sp = dict(extra_cod_factor=1.0, extra_intermittent=0.6, atten_tau_h=0.0)
    a = simulate.run("B2", th, np.random.SeedSequence([26]), scenarios=["S0", "S6"], structure="M1", sp=dict(sp))
    b = simulate.run("B2", th, np.random.SeedSequence([26]), scenarios=["S0", "S6"], structure="M1", sp=dict(sp, extra_conc_gL=10.0))
    for s in ("S0", "S6"):
        assert b[s]["SCL"] == pytest.approx(a[s]["SCL"], rel=1e-12)
        assert b[s]["SFWC"] > a[s]["SFWC"] and b[s]["SWWG"] > a[s]["SWWG"] and b[s]["FWCOD"] < a[s]["FWCOD"]
    da = simulate.nominal_design("B2", "M1"); db = simulate.nominal_design("B2", "M1", extra_conc_gL=10.0)
    assert db["L_kgh"] == pytest.approx(da["L_kgh"], rel=1e-12) and db["Q_m3h"] > da["Q_m3h"]
    # the water added in the analysis window is the unrepresented mass of the window divided by the concentration (m3 = kg / (g/L))
    mu_win = a["S0"]["COD_share_unrepresented"] * a["S0"]["gen_COD_kg"]
    assert b["S0"]["gen_V_m3"] - a["S0"]["gen_V_m3"] == pytest.approx(mu_win / 10.0, rel=1e-9)


def test_threshold_structure_applies_one_absolute_threshold_to_every_structure():
    """Family C with `thr_structure`: the threshold is the nominal design load of the named structure, the same for
    every evaluated structure; by default (or with the structure itself) the results are unchanged."""
    th = params.nominal()
    ref = simulate.nominal_design("B2", "M0")["L_kgh"]
    own = simulate.run("B2", th, np.random.SeedSequence([21]), scenarios=["S0", "S9"], structure="M4")
    same = simulate.run("B2", th, np.random.SeedSequence([21]), scenarios=["S0", "S9"], structure="M4", thr_structure="M4")
    other = simulate.run("B2", th, np.random.SeedSequence([21]), scenarios=["S0", "S9"], structure="M4", thr_structure="M0")
    assert own["S0"]["C_EOL_k2.0"] == same["S0"]["C_EOL_k2.0"]
    assert "C_thr_L_kgh" not in own["S0"] and "C_thr_L_kgh" not in same["S0"]
    assert other["S0"]["C_thr_L_kgh"] == pytest.approx(ref)
    assert other["S0"]["mean_L_kgh"] == own["S0"]["mean_L_kgh"]           # the load itself does not depend on the threshold
    assert other["S9"]["eq_overflow_kg"] == own["S9"]["eq_overflow_kg"]    # tanks keep the design of the evaluated structure
    assert simulate.nominal_design("B2", "M4")["L_kgh"] > ref              # unrepresented load raises the nominal design load
    assert other["S0"]["C_EOL_k2.0"] > own["S0"]["C_EOL_k2.0"]             # a lower absolute threshold gives more excess load
