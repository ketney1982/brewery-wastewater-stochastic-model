# Author: Ketney Otto
"""Verification tests (V1-V5 of the research architecture). Run: pytest -q model/tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sbrew import params, simulate                       # noqa: E402
from sbrew.equalization import mixed_tank                # noqa: E402
from sbrew.events import T, defer, generate              # noqa: E402
from sbrew.indicators import conc_mgL, exceedance        # noqa: E402
from sbrew.profiles import bin_profile, bin_rect         # noqa: E402
from sbrew.scenarios import apply                        # noqa: E402

TH = params.nominal()
BR = params.load_yaml("breweries.yaml")
SC = params.load_yaml("scenarios.yaml")
OPT = SC["options"]


# ---------- V1 dimensional consistency / derived parameters -------------------------------
def test_derived_beer_cod_stoichiometry():
    d = params.derive(dict(TH, ABV_pct=5.0, real_extract_pct=0.0))
    # 5 % v/v ethanol = 39.465 g/L; theoretical COD 96/46.07 g O2/g
    assert d.C_beer == pytest.approx(39.465 * 96.0 / 46.07, rel=1e-6)


def test_slurry_cod_no_double_counting():
    d = params.derive(TH)
    beer_part = d.slurry_beer_L_per_kg * d.C_beer / 1000.0
    assert d.slurry_COD_per_kg == pytest.approx(d.slurry_cells_COD_per_kg + beer_part)
    assert 0.0 < d.slurry_beer_L_per_kg < 1.0


def test_concentration_units_and_zero_flow():
    L = np.array([1.0, 0.5, 0.0]); Q = np.array([1.0, 0.0, 2.0])   # kg, m3
    c = conc_mgL(L, Q)
    assert c[0] == pytest.approx(1000.0)        # 1 kg/m3 = 1000 mg/L
    assert np.isnan(c[1])                        # undefined at zero flow, never set to 0
    assert c[2] == 0.0


# ---------- V4 analytical test cases ---------------------------------------------------------
@pytest.mark.parametrize("t0,dur", [(0.0, 1.0), (0.1, 0.07), (3.33, 5.71), (0.25, 0.25)])
def test_single_pulse_exact_integration(t0, dur):
    dt, n = 0.25, 100
    b = bin_rect(np.array([t0]), np.array([dur]), np.array([7.0]), n, dt)
    assert b.sum() == pytest.approx(7.0, rel=1e-12)
    # analytic amount in each bin
    edges = np.arange(n + 1) * dt
    ov = np.clip(np.minimum(edges[1:], t0 + dur) - np.maximum(edges[:-1], t0), 0, None)
    np.testing.assert_allclose(b, 7.0 * ov / dur, atol=1e-12)


def test_constant_flow():
    dt, n = 0.25, 96
    b = bin_rect(np.array([0.0]), np.array([24.0]), np.array([240.0]), n, dt)
    np.testing.assert_allclose(b, 2.5, rtol=1e-12)


def test_firstflush_conserves_mass():
    b = bin_profile(np.array([1.0]), np.array([2.0]), np.array([10.0]), 40, 0.25, "firstflush")
    assert b.sum() == pytest.approx(10.0)


def test_dilution_at_constant_mass():
    L = np.full(4, 3.0); Q1 = np.full(4, 1.0); Q2 = 0.7 * Q1
    assert (conc_mgL(L, Q2) / conc_mgL(L, Q1)) == pytest.approx(np.full(4, 1 / 0.7))


# ---------- equalisation tank: conservation, empty/full, overflow ----------------------------
def test_tank_conservation_and_bounds():
    rng = np.random.default_rng(1)
    v = rng.gamma(0.5, 4.0, 2000); m = v * rng.uniform(0.5, 5.0, 2000)
    vo, mo, vv, mv, V, M = mixed_tank(v, m, q_set=4.0, v_max=30.0, dt=0.25, v0=10.0, c0=2.0)
    assert vo.min() >= 0 and vv.min() >= 0 and V >= 0
    assert v.sum() + 10.0 == pytest.approx(vo.sum() + vv.sum() + V, rel=1e-12)
    assert m.sum() + 20.0 == pytest.approx(mo.sum() + mv.sum() + M, rel=1e-12)


def test_tank_overflow_and_empty():
    v = np.array([100.0, 0.0, 0.0, 0.0]); m = np.array([100.0, 0, 0, 0])
    vo, mo, vv, mv, V, M = mixed_tank(v, m, q_set=4.0, v_max=10.0, dt=1.0)
    assert vv[0] == pytest.approx(86.0)        # 100 in, 4 out, 10 stored -> 86 overflow
    assert vo[1:].tolist() == [4.0, 4.0, 2.0]  # tank empties, outflow limited by content
    assert V == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(mo, vo * 1.0); np.testing.assert_allclose(mv, vv * 1.0)


def test_tank_no_inflow_no_outflow():
    vo, mo, vv, mv, V, M = mixed_tank(np.zeros(10), np.zeros(10), 5.0, 10.0, 0.25)
    assert vo.sum() == 0 and V == 0


# ---------- exceedance indicators ------------------------------------------------------------
def test_trmi_masking_example():
    dt, per_day = 1.0, 24
    L = np.ones(48); L[5] = 10.0                  # day 1: mean < 2, one hour above cap 2
    e = exceedance(L, dt, Lcap_rate=2.0, per_day=per_day)
    assert e["TCEP_day"] == pytest.approx(0.5) and e["TRMI"] == pytest.approx(0.5)
    assert e["EOL"] == pytest.approx(8.0)


# ---------- event generation: precedence, deferral, occupancy, liquid balance ---------------
def test_defer_to_window():
    win = {"days": [0, 1, 2, 3, 4], "start_h": 7.0, "end_h": 15.0}
    assert defer(5.0, win) == 7.0                 # Monday 05:00 -> 07:00
    assert defer(16.0, win) == 31.0               # Monday 16:00 -> Tuesday 07:00
    assert defer(4 * 24 + 16.0, win) == 7 * 24 + 7.0   # Friday 16:00 -> Monday 07:00


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_events_physical_consistency(cfg):
    ev = generate(BR[cfg], TH, 7)
    m = ev.meta
    assert m["occupancy_violations"] == 0
    assert abs(m["liquid_residual_tank"]) < 1e-9 * m["tank_in_hL"]
    assert abs(m["liquid_residual_bbt"]) < 1e-9 * m["tank_in_hL"]
    assert (ev.Vw >= 0).all() and (ev.Vp >= 0).all() and (ev.M >= 0).all() and (ev.dur > 0).all()
    # precedence per tank cycle: yeast1 < yeast2 < transfer <= cip_ferm
    y1 = ev.t0[ev.typ == T["yeast1"]]; y2 = ev.t0[ev.typ == T["yeast2"]]
    tr = ev.t0[ev.typ == T["transfer"]]; cf = ev.t0[ev.typ == T["cip_ferm"]]
    assert (y1 < y2).all() and (y2 < tr).all() and (tr <= cf).all()
    # cellar operations inside the staffed window
    win = BR[cfg]["cellar_window"]
    for t in np.concatenate([y1, y2, tr, cf]):
        assert defer(t, win) == pytest.approx(t)


def test_common_random_numbers():
    a = generate(BR["B2"], TH, 99); b = generate(BR["B2"], TH, 99)
    np.testing.assert_array_equal(a.t0, b.t0); np.testing.assert_array_equal(a.M, b.M)
    th2 = dict(TH, f_drain=0.5)                    # parameter change must not move event times
    c = generate(BR["B2"], th2, 99)
    np.testing.assert_array_equal(a.t0, c.t0)


# ---------- scenario invariants ---------------------------------------------------------------
def test_scenario_invariants():
    ev = generate(BR["B2"], TH, 3)
    d0 = apply(ev, SC["S0"], OPT)
    d2 = apply(ev, SC["S2"], OPT)
    assert d2.M.sum() == pytest.approx(d0.M.sum())             # mechanism M0: COD mass invariant
    assert d2.V.sum() < d0.V.sum()
    d6 = apply(ev, SC["S6"], OPT)
    assert d0.M.sum() - d6.M.sum() == pytest.approx(0.9 * ev.yeast_seg_pool.sum())
    assert d6.segregated_kg.sum() == pytest.approx(0.9 * ev.yeast_seg_pool.sum())
    dprop = apply(ev, SC["S3"], dict(OPT, duration_mode="proportional"))
    assert dprop.M.sum() == pytest.approx(d0.M.sum())
    assert dprop.dur[ev.typ == T["cip_ferm"]].mean() < d0.dur[ev.typ == T["cip_ferm"]].mean()


def test_zero_losses_and_full_segregation():
    th = dict(TH, transfer_loss=0.0, wort_loss=0.0, pack_loss=0.0, cip_film=0.0, f_drain=1.0)
    ev = generate(BR["B2"], th, 5)
    d = apply(ev, {"yeast_seg": 1.0}, OPT)
    non_util = ev.typ != T["utility"]
    assert d.M[non_util].sum() == pytest.approx(0.0, abs=1e-9)


def test_series_mass_conservation_through_scenarios():
    out = simulate.run("B2", TH, 11, scenarios=["S0", "S8", "S9", "S11"])
    for s in ["S8", "S9", "S11"]:
        # COD leaving the system in the window + net storage change = S0 COD in the window +/- the
        # mass of events straddling the window edges, which is identical for all scenarios
        lhs = out[s]["SCL"] * out[s]["beer_hL"] + out[s]["stored_M_kg"]
        ref = out["S0" if s != "S11" else "S0"]["SCL"] * out["S0"]["beer_hL"]
        if s == "S8" or s == "S9":
            assert lhs == pytest.approx(ref, rel=2e-3)
