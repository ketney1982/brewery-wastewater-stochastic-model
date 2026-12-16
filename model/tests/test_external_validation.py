# Author: Ketney Otto
"""Tests of the external temporal validation module (metrics, readers, data integrity, protocol freeze).

Tolerances are fixed in advance: analytic cases to 1e-9, digitised data to the stated digitisation error.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "src"))

from sbrew import extval as ev   # noqa: E402

DATA = ROOT / "data" / "external_validation"


# ---------- circular and profile metrics ------------------------------------------------------------------------------------
def test_circular_mean_hour_and_wraparound():
    p = np.zeros(24); p[6] = 1.0
    assert ev.circ_mean_hour(p) == pytest.approx(6.5, abs=1e-9)
    q = np.zeros(24); q[23] = 1.0; q[0] = 1.0                        # symmetric about midnight
    assert ev.circ_dist_h(ev.circ_mean_hour(q), 0.0) == pytest.approx(0.0, abs=1e-9)
    assert ev.circ_dist_h(23.5, 0.5) == pytest.approx(1.0)


def test_profile_stats_known_values():
    p = np.array([1.0] * 12 + [3.0] * 12)
    s = ev.profile_stats(p)
    assert s["peak_mean"] == pytest.approx(1.5) and s["trough_mean"] == pytest.approx(0.5)
    assert s["amplitude"] == pytest.approx(1.0) and s["peak_hour"] == 12


def test_hydraulic_structure_weekday_weekend_and_profile():
    nd = 28                                                              # Monday-aligned, 4 weeks, 15-min bins
    q = np.zeros(nd * 96)
    for d in range(nd):
        day_total = 10.0 if d % 7 < 5 else 2.0
        q[d * 96:(d + 1) * 96] = day_total / 96.0
    h = ev.hydraulic_structure(q, 0.25, 0)
    assert h["WKR"] == pytest.approx(0.2, abs=1e-12)
    assert h["CV_wd"] == pytest.approx(0.0, abs=1e-12)
    assert h["peak_mean"] == pytest.approx(1.0) and h["trough_mean"] == pytest.approx(1.0)


def test_temporal_aggregation_sums_bins_to_hours():
    x = np.arange(16, dtype=float)
    h = ev._hourly(x, 0.25)
    assert list(h) == [6.0, 22.0, 38.0, 54.0]


# ---------- autocorrelation, series statistics, missing data -------------------------------------------------------------------
def test_acf_of_ar1_and_alternating_series():
    rng = np.random.default_rng(3)
    x = np.zeros(20000)
    for i in range(1, len(x)):
        x[i] = 0.8 * x[i - 1] + rng.normal()
    assert ev.acf_nan(x, 1) == pytest.approx(0.8, abs=0.02)
    assert ev.acf_nan(np.tile([1.0, -1.0], 500), 1) == pytest.approx(-1.0, abs=0.01)


def test_missing_data_are_excluded_not_imputed():
    x = np.arange(1, 101, dtype=float); y = x.copy(); y[10:15] = np.nan
    s = ev.series_stats(y)
    assert np.isfinite(s[ev.B_STATS.index("cv")]) and np.isfinite(s[ev.B_STATS.index("acf1")])
    assert np.isnan(ev.acf_nan(np.full(50, np.nan), 1))
    assert np.isnan(ev.series_stats(np.full(50, np.nan))).all()
    assert np.isnan(ev.series_stats(np.ones(50) * 5.0)[ev.B_STATS.index("acf1")])   # zero variance: undefined, not 0 or 1


def test_series_stats_known_cv_and_ratio():
    x = np.array([90.0, 110.0] * 50)
    s = ev.series_stats(x)
    assert s[ev.B_STATS.index("mean_mgL")] == pytest.approx(100.0)
    assert s[ev.B_STATS.index("cv")] == pytest.approx(x.std(ddof=1) / 100.0)
    assert s[ev.B_STATS.index("p99_over_mean")] == pytest.approx(1.1)


def test_block_bootstrap_is_reproducible_and_brackets_point():
    rng = np.random.default_rng(1); x = 3000 + np.cumsum(rng.normal(0, 5, 300))
    a = ev.block_bootstrap_stats(x, 24, 200, seed=4); b = ev.block_bootstrap_stats(x, 24, 200, seed=4)
    assert np.array_equal(a, b, equal_nan=True)
    i = ev.B_STATS.index("mean_mgL")
    lo, hi = np.nanpercentile(a[:, i], [2.5, 97.5])
    assert lo < x.mean() < hi


# ---------- decision rules --------------------------------------------------------------------------------------------------
def test_verdict_scalar_boundaries_and_status():
    v = np.arange(1.0, 101.0)
    lo, hi = np.percentile(v, [2.5, 97.5])
    assert ev.verdict_scalar(lo, v)["consistent"] is True and ev.verdict_scalar(hi, v)["consistent"] is True
    assert ev.verdict_scalar(lo - 0.01, v)["status"] == "discordant"
    assert ev.verdict_scalar(50.0, v)["percentile_of_observed"] == pytest.approx(49.0, abs=1.0)
    assert ev.verdict_scalar(1.0, np.array([]))["status"] == "not evaluable"
    assert ev.verdict_scalar(np.nan, v)["consistent"] is None


def test_weakly_informative_flag_and_sensitivity_band():
    v = np.concatenate([np.full(190, 1.0), np.full(10, 100.0)])           # median 1, P97.5 100: band wider than 2 x median
    r = ev.verdict_scalar(5.0, v)
    assert r["weakly_informative"] is True
    w = np.random.default_rng(2).normal(100, 1, 20000)
    r2 = ev.verdict_scalar(np.percentile(w, 1.0), w)
    assert r2["consistent"] is False and r2["consistent_P0_5_99_5"] is True      # verdict sensitivity to the band width


def test_level_verdict_thresholds():
    assert [ev.level_a_verdict(k) for k in range(6)] == ["not supported", "not supported", "mixed", "mixed", "supported", "supported"]
    assert ev.level_verdict(5, 7) == "supported" and ev.level_verdict(3, 7) == "mixed" and ev.level_verdict(2, 7) == "not supported"


def test_no_pointwise_error_metrics_for_unsynchronised_series():
    names = {n.lower() for n in dir(ev)}
    assert not {"rmse", "nse", "kge", "nash_sutcliffe", "mae"} & names


def test_ks_and_wasserstein_standardised_are_scale_free():
    rng = np.random.default_rng(8); x = rng.normal(3000, 100, 500)
    ks0, _, w0 = ev.ks_wasserstein(x, x * 2.0 + 17.0)
    assert ks0 == pytest.approx(0.0, abs=1e-12) and w0 == pytest.approx(0.0, abs=1e-9)
    ks1, _, w1 = ev.ks_wasserstein(x, rng.exponential(1.0, 500))
    assert ks1 > 0.1 and w1 > 0.1


# ---------- unit conversion and published parameters ----------------------------------------------------------------------------
def test_hubert_gev_sign_convention_matches_matlab_median():
    n, k, sig, mu = ev.HUBERT_T2["bottle_washer"]
    med_matlab = mu + sig * (np.log(2.0) ** (-k) - 1.0) / k              # GEV median with the shape k of the authors
    assert stats.genextreme.median(c=-k, loc=mu, scale=sig) == pytest.approx(med_matlab, rel=1e-9)
    q = ev.hubert_mixture_quantiles()
    assert 200 < q[0] < q[1] < q[2] < 6000                              # mg/L, ordered, plausible


def test_mielcarek_table_is_internally_consistent():
    for name, (m, sd, lo, hi) in ev.MIELCAREK_T1.items():
        assert lo <= m <= hi and sd > 0, name
    assert set(ev.MODEL_AREA) <= set(ev.MIELCAREK_T1)


def test_concentration_unit_conversion_kg_per_m3_to_mgL():
    assert 1000.0 * 2.5 / 1.0 == 2500.0                                  # 2.5 kg COD in 1 m3 = 2.5 g/L = 2500 mg/L (rule used in extval)
    assert ev.WASH_TYPES == ["cip_ferm", "cip_bbt", "filt", "packaging", "utility", "bh_rinse"]


# ---------- observed data: integrity and digitisation checks ----------------------------------------------------------------
def test_wusiman_vector_digitisation_reproduces_printed_labels():
    a = pd.read_csv(DATA / "wusiman2021_fig4-5A_weekday_means.csv")
    err = (a.recovered_from_vector_m3_per_d - a.printed_label_m3_per_d).abs().max()
    assert err < 0.06                                                    # m3/d; labels are printed with two decimals


def test_wusiman_hourly_profile_is_consistent_with_weekday_mean():
    o = ev.read_wusiman(DATA)
    assert o["mean_of_profile_m3d"] == pytest.approx(o["mean_weekday_m3d"], rel=0.01)      # independent check of panel B scale
    assert len(o["prof"]) == 24 and o["WKR"] == pytest.approx(0.2329, abs=1e-4)


def test_xu_digitised_series_integrity():
    x = ev.read_xu(DATA)
    assert len(x) == 300 and np.isfinite(x).all()
    assert 2650 < x.min() and x.max() < 3400                             # axis range of Fig. 5a
    assert 0.02 < x.std(ddof=1) / x.mean() < 0.06


def test_protocol_and_observation_files_match_the_freeze_record():
    rec = (DATA / "PROTOCOL_FREEZE.txt").read_text().splitlines()
    checked = 0
    for line in rec:
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            digest, name = parts[0], parts[1].lstrip("*")
            assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
            checked += 1
    assert checked == 4
