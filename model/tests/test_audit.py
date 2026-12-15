"""Additional verification tests introduced after the independent audit (K.2)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sbrew import monte_carlo, params, simulate                    # noqa: E402
from sbrew.events import T, generate                               # noqa: E402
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


def test_product_loss_prevention_balance_and_functional_unit():
    th = params.nominal()
    out = simulate.run("B2", th, np.random.SeedSequence([13]), scenarios=["S0", "S2", "S7"])
    ev = generate(BR["B2"], th, np.random.SeedSequence([13]), PAR, H)
    d0 = apply(ev, SC["S0"], SC["options"]); d7 = apply(ev, SC["S7"], SC["options"])
    lo = 24.0 * PAR["simulation"]["warmup_d"]
    win = (ev.t0 >= lo) & (ev.t0 < H)
    saved_tr = ((ev.Vp - (d7.V * 10.0 - ev.Vw)) * (ev.typ == T["transfer"]) * win).sum()
    saved_pk = ((ev.Vp - (d7.V * 10.0 - ev.Vw)) * (ev.typ == T["packaging"]) * win).sum()
    expect = saved_tr * (1.0 - th["pack_loss"]) + saved_pk
    assert out["S7"]["beer_hL"] - out["S0"]["beer_hL"] == pytest.approx(expect, rel=1e-9)
    assert out["S7"]["beer_hL"] > out["S0"]["beer_hL"]
    assert out["S2"]["beer_hL"] == out["S0"]["beer_hL"]
    assert np.allclose(d0.M, ev.M)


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
