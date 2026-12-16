# Author: Ketney Otto
"""Tests of the post-hoc observation-operator analyses (model/run_external_validation_observation.py).

The analyses must (i) use window weights identical to those of the model run, (ii) reproduce the frozen Level D comparison when the
frozen assignment and the flow-weighted mean are used, (iii) apply the filtered-fraction logic in the right direction and (iv) compare
the observed arithmetic mean COD with the arithmetic window mean of the model, not with the flow-weighted COD over the 90-day window.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "src"))
sys.path.insert(0, str(ROOT / "model"))

import run_external_validation_observation as obs   # noqa: E402
from sbrew import extval as ev                        # noqa: E402
from sbrew import monte_carlo as mc                   # noqa: E402
from sbrew import simulate                            # noqa: E402

EVD = ROOT / "results" / "ExternalValidation"


def test_weightings_of_the_department_concentration():
    df = pd.DataFrame({"V_a": [10.0, 30.0], "M_a": [10.0, 30.0], "V_b": [10.0, 10.0], "M_b": [40.0, 10.0], "ts_X": [1500.0, 2500.0]})
    # flow-weighted: 1000 * sum(M) / sum(V)
    assert obs.dept_conc(df, "X", ["a", "b"], "flow-weighted")[0] == pytest.approx(1000.0 * 50.0 / 20.0)
    assert obs.dept_conc(df, "X", ["a", "b"], "flow-weighted")[1] == pytest.approx(1000.0 * 40.0 / 40.0)
    # time-sampled: the stored arithmetic mean of the hourly concentration of the department stream
    assert list(obs.dept_conc(df, "X", ["a", "b"], "time-sampled")) == [1500.0, 2500.0]
    # a department without volume is undefined, not zero
    z = pd.DataFrame({"V_a": [0.0], "M_a": [0.0], "ts_X": [np.nan]})
    for w in ("flow-weighted", "time-sampled"):
        assert np.isnan(obs.dept_conc(z, "X", ["a"], w)[0])


def test_structural_parameters_follow_the_structure():
    sp = dict(extra_cod_factor=1.2, extra_intermittent=0.5, atten_tau_h=2.0)
    assert obs._sp_use("M0", sp)["extra_cod_factor"] == 0.0 and obs._sp_use("M0", sp)["atten_tau_h"] == 0.0
    assert obs._sp_use("M1", sp)["extra_cod_factor"] == 1.2 and obs._sp_use("M1", sp)["atten_tau_h"] == 0.0
    assert obs._sp_use("M2", sp)["extra_cod_factor"] == 0.0 and obs._sp_use("M2", sp)["atten_tau_h"] == 2.0
    assert obs._sp_use("M3", sp)["extra_cod_factor"] == 0.0 and obs._sp_use("M3", sp)["atten_tau_h"] == 0.0
    assert obs._sp_use("M4", sp)["extra_cod_factor"] == 1.2 and obs._sp_use("M4", sp)["atten_tau_h"] == 2.0


def test_collection_attenuation_is_applied_in_the_evaluation_path():
    """M2 and M4 route the series through the collection reservoir; the earlier version of the evaluation path ignored it (M2 = M0)."""
    config, k, r = "B2", 7, 3
    n_draws = 20
    thetas, _ = mc.outer_draws(config, n_draws, obs.BASE)
    sps = mc.structural_draws(config, n_draws, obs.BASE)
    seed = lambda: np.random.SeedSequence([obs.BASE, mc.CFG_ID[config], k + 1, r])
    sp_mid = dict(sps[k]); sp_mid["atten_tau_h"] = 4.0
    r0 = ev.trajectory_record(config, thetas[k], seed(), obs._sp_use("M0", sp_mid), "M0")
    r2 = ev.trajectory_record(config, thetas[k], seed(), obs._sp_use("M2", sp_mid), "M2")
    assert r2["A_all_peak_mean"] < r0["A_all_peak_mean"]                   # the flow is smoothed
    assert r2["A_wash_peak_mean"] < r0["A_wash_peak_mean"]
    assert r2["mean_Q_m3h"] == pytest.approx(r0["mean_Q_m3h"], rel=0.02)     # the volume is conserved up to the window edges
    # raw-stream hourly concentration: lower dispersion with attenuation
    c0 = ev.hourly_concentration(config, thetas[k], seed(), obs._sp_use("M0", sp_mid), 0.0, "M0")
    c2 = ev.hourly_concentration(config, thetas[k], seed(), obs._sp_use("M2", sp_mid), 0.0, "M2")
    assert np.nanstd(c2) < np.nanstd(c0)
    # a zero time constant leaves the reference record unchanged
    r0b = ev.trajectory_record(config, thetas[k], seed(), obs._sp_use("M0", sps[k]), "M0")
    assert r0b["A_all_peak_mean"] == r0["A_all_peak_mean"]


def test_event_types_cover_the_model_events_and_the_frozen_assignment_matches_the_model_areas():
    from sbrew.events import AREA, T
    frozen_ferm = sorted(t for t, a in AREA.items() if a == "fermentation")
    assert sorted(obs.FERM["F1 frozen (yeast slurry, transfer, fermenter CIP)"]) == frozen_ferm
    assert sorted(obs.RACK["R1 frozen (filtration, bright-beer tank CIP)"]) == sorted(t for t, a in AREA.items() if a == "cellar")
    assert sorted(obs.BREW) == sorted(t for t, a in AREA.items() if a == "brewhouse")
    assert sorted(obs.BOTT) == sorted(t for t, a in AREA.items() if a == "packaging")
    for group in list(obs.FERM.values()) + list(obs.RACK.values()) + [obs.BREW, obs.BOTT]:
        assert all(t in T for t in group)


def test_type_record_volume_and_mass_close_against_the_model_run():
    """Sum over the event types of the window-weighted volume and COD equals the totals that simulate.run reports for S0."""
    config, k, r = "B2", 7, 3
    n_draws = 20
    thetas, _ = mc.outer_draws(config, n_draws, obs.BASE)
    sps = mc.structural_draws(config, n_draws, obs.BASE)
    sp0 = obs._sp_use("M0", sps[k])
    rec = obs.type_record(config, thetas[k], np.random.SeedSequence([obs.BASE, mc.CFG_ID[config], k + 1, r]), sp0)
    out = simulate.run(config, thetas[k], np.random.SeedSequence([obs.BASE, mc.CFG_ID[config], k + 1, r]), scenarios=["S0"], sp=sp0, return_L=True)["S0"]
    from sbrew.events import T
    assert sum(rec[f"V_{t}"] for t in T) == pytest.approx(out["gen_V_m3"], rel=1e-9)
    assert sum(rec[f"M_{t}"] for t in T) == pytest.approx(out["gen_COD_kg"], rel=1e-9)
    # packaging quantiles are ordered
    assert rec["pack_P5"] <= rec["pack_P50"] <= rec["pack_P95"]
    # the time-sampled operator exists for every group and is a concentration (mg/L) of the order of the event concentrations
    for key in obs.GROUPS:
        assert key in {"BREW", "BOTT", "F1", "F2", "F3", "R1", "R2", "R3"}
        assert np.isfinite(rec[f"ts_{key}"]) and 0.0 < rec[f"ts_{key}"] < 2.0e5


def test_filtered_fraction_logic_on_a_constructed_band():
    # a model band of 1000-3000 mg/L and an observed filtered COD of 600: f = filtered / total is at most 1, so the total COD that
    # would be consistent is obs / f; f must lie between obs / hi and obs / lo
    lo, hi, o = 1000.0, 3000.0, 600.0
    f_lo, f_hi = o / hi, o / lo
    assert (f_lo, f_hi) == (pytest.approx(0.2), pytest.approx(0.6))
    assert lo <= o / 0.4 <= hi and not (lo <= o / 0.7 <= hi) and not (lo <= o / 0.1 <= hi)
    # an observed filtered COD above the whole band cannot be explained by filtration (f > 1 would be needed)
    assert 4000.0 / hi > 1.0


@pytest.mark.skipif(not (EVD / "observation_level_D_operators.csv").exists(), reason="analysis output not present")
def test_frozen_assignment_with_flow_weighting_reproduces_the_frozen_level_d_count():
    o = pd.read_csv(EVD / "observation_level_D_operators.csv")
    frozen = o[(o.weighting == "flow-weighted") & o.fermentation_house.str.startswith("F1") & o.racking_kegging.str.startswith("R1")]
    assert set(frozen.config) == {"B1", "B2", "B3"}
    assert (frozen.n_consistent_of_7 == 3).all() and (frozen.verdict == "mixed").all()
    assert set(o.weighting) == {"flow-weighted", "time-sampled"}
    # the number of consistent comparisons can only rise with the assumed filtered fraction if the observation lies below the band
    assert (o["n_consistent_of_7_if_f=1"] == o["n_consistent_of_7"]).all()


@pytest.mark.skipif(not (EVD / "observation_B5_window_mean.csv").exists(), reason="analysis output not present")
def test_b5_uses_the_arithmetic_mean_of_the_observed_series():
    b5 = pd.read_csv(EVD / "observation_B5_window_mean.csv")
    xobs = ev.xu_observed_stats(ev.read_xu(obs.DATA))
    assert np.allclose(b5.observed, xobs["point"][ev.B_STATS.index("mean_mgL")])
    assert set(b5.structure) == set(obs.STRUCTURES) and set(b5.config) == {"B1", "B2", "B3"}
    # the arithmetic mean of hourly concentrations is below the flow-weighted COD in the reference model (peaks coincide with flow)
    raw_file = obs.rv.RAW / "mc_main_B2_S0.csv.gz"
    if not raw_file.exists():
        pytest.skip("trajectory-level results are not tracked in Git")
    fw = pd.read_csv(raw_file, usecols=["FWCOD"]).FWCOD.median()
    m0 = b5[(b5.structure == "M0") & (b5.config == "B2") & (b5.tau_h == 0.0)].model_P50.iloc[0]
    assert m0 < fw


def test_circular_band_is_not_degenerate_when_the_model_mean_is_opposite_to_the_observed_hour():
    """The frozen shift relative to the observed hour gives a band that covers almost the circle when the model mean lies about 12 h away."""
    rng = np.random.default_rng(1)
    h = (6.0 + rng.normal(0.0, 1.5, 4000)) % 24.0                     # model mean hour about 6 h, observed 16.75 h (10.75 h away)
    shifted = ((h - 16.75 + 12.0) % 24.0) - 12.0
    lo, hi = np.percentile(shifted, [2.5, 97.5])
    assert hi - lo > 20.0                                               # degenerate frozen band: any observation would be 'consistent'
    b = obs.circ_band(h, 16.75)
    assert not b["consistent"]
    assert 2.5 < b["P2_5"] < 3.5 and 8.5 < b["P97_5"] < 9.5 and 5.8 < b["P50"] < 6.2
    assert obs.circ_band((16.0 + rng.normal(0.0, 1.5, 4000)) % 24.0, 16.75)["consistent"]
    across = obs.circ_band((0.3 + rng.normal(0.0, 1.0, 4000)) % 24.0, 23.5)    # band across midnight
    assert across["consistent"] and not obs.circ_band((0.3 + rng.normal(0.0, 1.0, 4000)) % 24.0, 4.0)["consistent"]
