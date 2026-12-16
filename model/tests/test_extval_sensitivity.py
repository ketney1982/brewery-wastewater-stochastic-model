# Author: Ketney Otto
"""Tests of the post-hoc sensitivity analyses of the external temporal validation (model/run_external_validation_sensitivity.py).

The analyses must (i) reproduce the frozen verdicts when the frozen settings are used, (ii) reduce to the frozen model statistics when
the added noise is zero, and (iii) behave in the expected direction when noise is added.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "src"))
sys.path.insert(0, str(ROOT / "model"))

import run_external_validation_sensitivity as sens   # noqa: E402
from sbrew import extval as ev                        # noqa: E402
from sbrew import monte_carlo as mc                   # noqa: E402

EVD = ROOT / "results" / "ExternalValidation"
RAW_OK = (sens.RAW / "mc_main_B3_S0.csv.gz").exists()


def _frozen_verdicts():
    return pd.read_csv(EVD / "external_validation_verdicts.csv").set_index("level")["verdict"]


def test_frozen_variants_reproduce_the_frozen_headline_verdicts():
    r = sens.rules()
    v = _frozen_verdicts()
    a = r[(r.level == "A") & r.variant.str.startswith("frozen") & r.config.str.startswith("headline")].verdict.iloc[0]
    b = r[(r.level == "B") & r.variant.str.startswith("frozen") & r.config.str.startswith("headline")].verdict.iloc[0]
    d = r[(r.level == "D") & r.variant.str.startswith("frozen") & (r.config == "B3")].verdict.iloc[0]
    assert a == v["A (hydraulic)"] and b == v["B (COD dynamics)"] and d == v["D (departmental COD concentrations)"]


def test_leave_one_out_has_both_directions_and_best_is_not_worse_than_worst():
    r = sens.rules()
    order = ["supported", "mixed", "not supported"]
    for level in ("A", "D"):
        best = r[(r.level == level) & r.variant.str.contains("best of")]
        worst = r[(r.level == level) & r.variant.str.contains("worst of")]
        assert len(best) == len(worst) > 0
        for x, y in zip(best.verdict, worst.verdict):
            assert order.index(x) <= order.index(y)


def test_verdict_functions_follow_the_protocol_rule():
    assert sens.cfg_verdict_b([72.0, 120.0]) == "supported"
    assert sens.cfg_verdict_b([240.0]) == "inconclusive"
    assert sens.cfg_verdict_b([]) == "not supported"
    assert sens.headline_b({"B1": "supported", "B2": "supported", "B3": "supported"}) == "supported"
    assert sens.headline_b({"B1": "not supported", "B2": "not supported", "B3": "not supported"}) == "not supported"
    assert sens.headline_b({"B1": "inconclusive", "B2": "inconclusive", "B3": "supported"}) == "inconclusive"


def test_digitisation_error_matches_the_marker_versus_column_data():
    tab, sd = sens.digitisation_error()
    d = pd.read_csv(ROOT / "data" / "external_validation" / "xu2022_fig5a_digitisation_error.csv")
    assert len(d) == 62 and tab.set_index("quantity").loc["n_bins_with_detected_marker", "value"] == 62
    assert sd == pytest.approx(float((d.column_mg_L - d.marker_mg_L).std(ddof=1)), abs=1e-12)
    assert 20.0 < sd < 35.0


def test_zero_noise_reproduces_the_stored_trajectory_statistics():
    thetas, _ = mc.outer_draws("B1", sens.K, sens.BASE); sps = mc.structural_draws("B1", sens.K, sens.BASE)
    sp = sps[0]
    sp_use = dict(extra_cod_factor=0.0, extra_intermittent=sp["extra_intermittent"], atten_tau_h=0.0, extra_conc_gL=0.0)
    def fresh():                         # a SeedSequence that has spawned children is not reusable: one object per call
        return np.random.SeedSequence([sens.BASE, mc.CFG_ID["B1"], 1, 0])
    cs = sens.series_all_tau("B1", thetas[0], fresh(), sp_use)
    B = sens.window_stats_with_noise(cs, [0.0], np.zeros(len(cs[0])))[:, :, 0, :]
    rec = ev.trajectory_record("B1", thetas[0], fresh(), sp_use, "M0")["_B"]
    idx = [ev.B_STATS.index(s) for s in sens.NOISE_STATS]
    np.testing.assert_allclose(B, rec[:, :, idx], rtol=1e-12, atol=1e-12, equal_nan=True)


def test_white_noise_raises_cv_and_lowers_acf1_of_a_smooth_series():
    h = np.arange(2160.0)
    c = 3000.0 + 120.0 * np.sin(2 * np.pi * h / 240.0)
    z = np.random.default_rng(5).standard_normal(len(c))
    B = sens.window_stats_with_noise([c], [0.0, 30.0, 60.0], z)
    cv, acf1 = B[:, 0, :, 0], B[:, 0, :, 1]
    assert (cv[:, 1] > cv[:, 0]).all() and (cv[:, 2] > cv[:, 1]).all()
    assert (acf1[:, 1] < acf1[:, 0]).all() and (acf1[:, 2] < acf1[:, 1]).all()


def test_wusiman_error_bar_readings_are_ordered_and_only_the_sd_reading_is_plausible():
    w = sens.wusiman_errorbars()
    cv = w.implied_day_to_day_CV_of_hourly_flow.to_numpy()
    assert cv[0] < cv[1] < cv[2]
    assert w.consistent_B1.tolist() == [True, False, False] and w.consistent_B2.tolist() == [True, False, False]
    ci, se = [[float(x) for x in s.split(";")] for s in w.weekend_day_mean_minus_one_sd_m3d.iloc[1:]]
    assert all(x < -15.0 for x in ci) and all(x < -40.0 for x in se)   # mean - 1 SD far below zero: an implausible daily flow


@pytest.mark.skipif(not RAW_OK, reason="stored main-experiment results (results/Raw_Simulation) not present")
def test_frozen_department_mapping_reproduces_the_frozen_level_d_counts():
    m = sens.level_d_mapping()
    fr = m[m.mapping.str.startswith("frozen")].set_index("config").n_consistent_of_7
    vd = pd.read_csv(EVD / "level_D_verdicts_by_config.csv").set_index("config").n_consistent
    for cfg in ("B1", "B2", "B3"):
        assert fr[cfg] == vd[cfg]
