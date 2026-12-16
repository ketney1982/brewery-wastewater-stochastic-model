# Author: Ketney Otto
"""Tests of the alternative operating calendars (model/config/calendars.yaml) and of the sampling operators.

The calendars must (i) leave the reference results untouched when none is selected, (ii) keep the number of brews per week, (iii) stay
feasible (no fermenter occupancy conflicts) and (iv) change the timing of the discharges in the way they declare. The sampling operators
must reproduce the benchmark descriptors at the clock time used in the benchmarking.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "src"))
sys.path.insert(0, str(ROOT / "model"))

from sbrew import extval as ev           # noqa: E402
from sbrew import monte_carlo as mc      # noqa: E402
from sbrew import simulate               # noqa: E402
from sbrew.events import T, generate     # noqa: E402
from sbrew.params import nominal         # noqa: E402

PAR = simulate._PAR
HORIZON = 24.0 * (PAR["simulation"]["warmup_d"] + PAR["simulation"]["horizon_d"])
CALS = simulate.calendar_names()


def test_the_three_alternative_calendars_are_defined():
    assert CALS == ["weekend_cellar", "compressed_week", "short_shifts"]


def test_no_calendar_is_the_reference_configuration():
    for c in ("B1", "B2", "B3"):
        assert simulate.brewery_config(c, None) is simulate._BR[c]
        assert simulate.brewery_config(c, "base") is simulate._BR[c]


def test_unknown_calendar_is_rejected():
    with pytest.raises(KeyError):
        simulate.brewery_config("B1", "night_shift")


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
@pytest.mark.parametrize("cal", CALS)
def test_calendars_keep_brews_per_week_and_replace_only_listed_keys(cfg, cal):
    ref, alt = simulate._BR[cfg], simulate.brewery_config(cfg, cal)
    assert len(alt["brew_days"]) * len(alt["brew_starts_h"]) == len(ref["brew_days"]) * len(ref["brew_starts_h"])
    listed = set(simulate._CAL[cal].get(cfg, {}))
    for key in ref:
        if key not in listed:
            assert alt[key] == ref[key]
    assert alt["n_tanks"] == ref["n_tanks"] and alt["brew_volume_hL"] == ref["brew_volume_hL"]


@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
@pytest.mark.parametrize("cal", CALS)
@pytest.mark.parametrize("resources", [False, True])
def test_calendars_are_feasible(cfg, cal, resources):
    th = nominal(PAR)
    for i in range(3):
        e = generate(simulate.brewery_config(cfg, cal), th, np.random.SeedSequence([11, i]), PAR, HORIZON, resources=resources)
        assert e.meta["occupancy_violations"] == 0
        ref = generate(simulate._BR[cfg], th, np.random.SeedSequence([11, i]), PAR, HORIZON, resources=resources)
        # the calendars keep the output, except the small brewery with one cellar crew and one CIP station and a 4-h staffed window
        # (M3/M4 with short_shifts): the fermenters are then occupied longer and brews are postponed (about 22% fewer); reported, not hidden
        limited = resources and cfg == "B1" and cal == "short_shifts"
        lo = 0.70 if limited else 0.97
        assert lo * ref.meta["n_brews"] <= e.meta["n_brews"] <= 1.03 * ref.meta["n_brews"]
        if limited:
            assert e.meta["n_brews"] < 0.97 * ref.meta["n_brews"]


def _weekday(t):
    return (np.floor(np.asarray(t) / 24.0) % 7).astype(int)


def test_weekend_calendar_adds_cellar_work_on_sunday():
    th = nominal(PAR)
    seed = lambda: np.random.SeedSequence([5, 1])
    ref = generate(simulate._BR["B2"], th, seed(), PAR, HORIZON)
    alt = generate(simulate.brewery_config("B2", "weekend_cellar"), th, seed(), PAR, HORIZON)
    sunday = lambda e: int(((_weekday(e.t0) == 6) & np.isin(e.typ, [T["cip_ferm"], T["yeast1"], T["yeast2"], T["transfer"]])).sum())
    assert sunday(ref) == 0 and sunday(alt) > 0


def test_compressed_week_brews_only_on_the_listed_days():
    th = nominal(PAR)
    cfg = simulate.brewery_config("B2", "compressed_week")
    e = generate(cfg, th, np.random.SeedSequence([5, 2]), PAR, HORIZON)
    start = e.t0[e.typ == T["wort_loss"]] + 1.0 - float(cfg["brewhouse_cycle_h"])       # cast-out minus the cycle = brew start (plus the delay)
    days = set(_weekday(start - 0.5).tolist())
    assert days <= set(cfg["brew_days"]) | {(d + 1) % 7 for d in cfg["brew_days"]}      # a delayed start may run into the next day
    ref = generate(simulate._BR["B2"], th, np.random.SeedSequence([5, 2]), PAR, HORIZON)
    friday = lambda x: int((_weekday(x.t0[x.typ == T["wort_loss"]]) == 4).sum())       # a brew day of the reference, not of the compressed week
    assert friday(ref) > 0 and friday(e) < 0.2 * friday(ref)


def test_short_shifts_deferral_is_inside_the_shorter_window():
    th = nominal(PAR)
    cfg = simulate.brewery_config("B2", "short_shifts")
    e = generate(cfg, th, np.random.SeedSequence([5, 3]), PAR, HORIZON)
    cw = cfg["cellar_window"]
    t = e.t0[np.isin(e.typ, [T["yeast1"], T["yeast2"], T["transfer"], T["cip_ferm"]])]
    hod = t % 24.0
    assert np.all((hod >= cw["start_h"] - 1e-9) & (hod <= cw["end_h"] + 1e-9)) and set(_weekday(t)) <= set(cw["days"])


def test_calendar_is_forwarded_and_none_equals_base_in_a_run():
    th = nominal(PAR)
    seed = lambda: np.random.SeedSequence([20261215, 2, 1, 0])
    a = simulate.run("B2", th, seed(), scenarios=["S0", "S9"])
    b = simulate.run("B2", th, seed(), scenarios=["S0", "S9"], calendar="base")
    c = simulate.run("B2", th, seed(), scenarios=["S0", "S9"], calendar="compressed_week")
    for k in ("FWCOD", "SCL", "TPAF15", "beer_hL"):
        assert a["S0"][k] == b["S0"][k] and a["S9"][k] == b["S9"][k]
    assert a["S0"]["TPAF15"] != c["S0"]["TPAF15"]


def test_run_script_and_all_calendars_are_listed_in_the_calendar_experiment():
    sh = (ROOT / "model" / "run_calendars.sh").read_text(encoding="utf-8")
    assert all(re.search(rf"\b{c}\b", sh) for c in CALS) and "M0 M4" in sh


# ---------------------------------------------------------------------------------------------- sampling operators
def _record(config, structure, sampling):
    thetas, _ = mc.outer_draws(config, 200, 20261215); sps = mc.structural_draws(config, 200, 20261215)
    k, r = 10, 3
    st = simulate.STRUCTURES[structure]; sp = sps[k]
    sp_use = dict(extra_cod_factor=sp["extra_cod_factor"] if st.get("extra") else 0.0, extra_intermittent=sp["extra_intermittent"],
                  atten_tau_h=sp["atten_tau_h"] if st.get("atten") else 0.0, extra_conc_gL=0.0)
    seed = lambda: np.random.SeedSequence([20261215, mc.CFG_ID[config], k + 1, r])
    rec = ev.trajectory_record(config, thetas[k], seed(), sp_use, structure, sampling=sampling)
    run = simulate.run(config, thetas[k], seed(), scenarios=["S0"], structure=structure, sp=sp_use)["S0"]
    return rec, run


@pytest.mark.parametrize("structure", ["M0", "M4"])
def test_sampling_operators_reproduce_the_benchmark_descriptors_at_offset_zero(structure):
    rec, run = _record("B2", structure, True)
    assert rec["S_grab4_mean_o0"] == pytest.approx(run["mean_grab4"], rel=1e-12)
    assert rec["S_grab4_cv_o0"] == pytest.approx(run["CV_grab4"], rel=1e-12)
    assert rec["S_comp8_mean_o0"] == pytest.approx(run["mean_comp8h"], rel=1e-12)
    assert rec["S_comp8_cv_o0"] == pytest.approx(run["CV_comp8h"], rel=1e-12)
    assert rec["S_comp24_mean_o0"] == pytest.approx(run["mean_comp24h"], rel=1e-12)
    assert rec["S_comp24_cv_o0"] == pytest.approx(run["CV_comp24h"], rel=1e-12)


def test_sampling_option_does_not_change_the_frozen_descriptors():
    plain, _ = _record("B1", "M0", False)
    full, _ = _record("B1", "M0", True)
    assert "_Bg" not in plain and "_Sm" not in plain
    assert np.array_equal(plain["_B"], full["_B"], equal_nan=True)
    for k in plain:
        if not k.startswith("_") and not k.startswith("A_"):
            assert plain[k] == full[k] or (plain[k] != plain[k] and full[k] != full[k])


def test_composite_scheme_of_the_window_mean_equals_the_frozen_window_mean():
    rec, _ = _record("B3", "M0", True)
    i = ev.B_STATS.index("mean_mgL")
    assert np.allclose(rec["_Sm"][:, :, 0], rec["_B"][:, :, i], equal_nan=True)         # scheme 0 is the frozen hourly composite
    assert ev.SAMPLING_SCHEMES[0].startswith("hourly composite") and rec["_Bg"].shape == rec["_B"].shape


def test_clock_time_of_the_first_sample_changes_the_composites_but_not_the_overall_mean_much():
    rec, _ = _record("B2", "M0", True)
    g = np.array([rec[f"S_grab4_mean_o{o}"] for o in ev.GRAB4_OFFSETS_H])
    assert g.max() > g.min()                                       # the clock time matters
    c = np.array([rec[f"S_comp24_mean_o{o}"] for o in ev.COMP24_OFFSETS_H])
    assert np.all(np.isfinite(c)) and c.max() / c.min() < 1.5      # a 24-h composite hardly depends on its start


# ---------------------------------------------------------------------------------------------- run_all.py
def test_run_all_runs_the_calendars_and_the_temporal_validation_after_the_export():
    src = (ROOT / "model" / "run_all.py").read_text(encoding="utf-8")
    paths = set(re.findall(r'"(model/[A-Za-z_0-9]+\.(?:py|sh))"', src))
    assert paths and all((ROOT / p).exists() for p in paths)                 # every script named in run_all.py exists
    for name in ("run_calendars.sh", "analyze_calendars.py", "run_external_validation.py",
                 "run_external_validation_sensitivity.py", "run_external_validation_observation.py"):
        assert f"model/{name}" in src
    full = src[src.index('run([py, "model/run_simulation.py", "--K", "2000"'):]
    assert full.index("run_calendars.sh") < full.index("analyze_calendars.py") < full.index("export_csv()") < full.index("temporal_validation(py)")
    assert "--temporal-only" in src
