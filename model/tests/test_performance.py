# Author: Ketney Otto
"""Equivalence tests for the performance work: the optimised code must reproduce the original results.

The reference values in golden_original_code.json were produced by the code BEFORE optimisation (same trajectories, same
seeds). Tolerances are fixed in advance: results that are logically exact (integer counts, tank states) must be identical;
floating-point sums must agree to 1e-12 relative (round-off only). The checks of serial against parallel execution, of the
number of workers, of the order of completion, of checkpointing and of cache integrity use exact equality.
"""
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sbrew import equalization, indicators as ind, monte_carlo as mc, params, simulate   # noqa: E402

TH = params.nominal()
SP0 = dict(extra_cod_factor=0.0, extra_intermittent=0.5, atten_tau_h=0.0, extra_conc_gL=0.0)
GOLD = json.loads((Path(__file__).with_name("golden_original_code.json")).read_text())
CID = {"B1": 1, "B2": 2, "B3": 3}


# ---------- tank kernel: compiled against reference loop -----------------------------------------------------------------
def _cases(n=60, seed=5):
    rng = np.random.default_rng(seed)
    for i in range(n):
        m = int(rng.integers(50, 600))
        v = rng.gamma(0.4, 3.0, m) * (rng.random(m) < 0.5)
        mm = v * rng.gamma(2.0, 3.0, m)
        yield v, mm, float(rng.uniform(0.2, 3.0)), float(rng.uniform(0.5, 40.0)), float(rng.choice([0.25, 0.5, 1.0])), \
            float(rng.uniform(0, 5)), float(rng.uniform(0, 20)), (int(rng.integers(0, m)) if i % 2 else None)


def test_mixed_tank_python_reference_equals_original_loop_shape():
    v, m, q, vmax, dt, v0, c0, rec = next(_cases())
    out = equalization.mixed_tank(v, m, q, vmax, dt, v0=v0, c0=c0, record_at=rec, jit=False)
    assert len(out) == (7 if rec is not None else 6)
    # conservation: inflow + initial = outflow + overflow + stored (volume and mass)
    vo, mo, vv, mv, V, M = out[:6]
    assert v.sum() + v0 == pytest.approx(vo.sum() + vv.sum() + V, rel=1e-10)
    assert m.sum() + v0 * c0 == pytest.approx(mo.sum() + mv.sum() + M, rel=1e-10)


@pytest.mark.skipif(not equalization.HAVE_NUMBA, reason="Numba not installed (optional)")
def test_mixed_tank_compiled_is_bit_identical_to_python():
    n = 0
    for v, m, q, vmax, dt, v0, c0, rec in _cases():
        a = equalization.mixed_tank(v, m, q, vmax, dt, v0=v0, c0=c0, record_at=rec, jit=False)
        b = equalization.mixed_tank(v, m, q, vmax, dt, v0=v0, c0=c0, record_at=rec, jit=True)
        for x, y in zip(a[:4], b[:4]):
            assert np.array_equal(x, y)
        assert a[4] == b[4] and a[5] == b[5]
        if rec is not None:
            assert a[6] == b[6]
        n += 1
    assert n == 60


@pytest.mark.skipif(not equalization.HAVE_NUMBA, reason="Numba not installed (optional)")
def test_mixed_tank_falls_back_with_warning_when_jit_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("compiler unavailable")
    monkeypatch.setattr(equalization, "_mixed_tank_jit", boom)
    v, m, q, vmax, dt, v0, c0, rec = next(_cases())
    ref = equalization.mixed_tank(v, m, q, vmax, dt, v0=v0, c0=c0, record_at=rec, jit=False)
    with pytest.warns(RuntimeWarning):
        out = equalization.mixed_tank(v, m, q, vmax, dt, v0=v0, c0=c0, record_at=rec, jit=True)
    assert np.array_equal(ref[0], out[0])


# ---------- vectorised indicators -----------------------------------------------------------------------------------------
def test_exceedance_many_equals_exceedance_exactly():
    rng = np.random.default_rng(11)
    per_day = 96
    for _ in range(40):
        L = rng.gamma(0.3, 2.0, per_day * 30) * (rng.random(per_day * 30) < 0.6)
        rates = [float(x) for x in rng.uniform(0.05, 1.5, 5)]
        many = ind.exceedance_many(L, 0.25, rates, per_day)
        for r, got in zip(rates, many):
            ref = ind.exceedance(L, 0.25, r, per_day)
            assert list(got.keys()) == list(ref.keys())
            for k in ref:
                assert got[k] == ref[k] or (np.isnan(got[k]) and np.isnan(ref[k]))


# ---------- the optimised simulator reproduces the original one ------------------------------------------------------------
@pytest.mark.parametrize("cfg", ["B1", "B2", "B3"])
def test_trajectory_matches_original_code(cfg):
    seed = np.random.SeedSequence([20261215, CID[cfg], 7, 3])
    out = simulate.run(cfg, TH, seed, scenarios=["S0", "S4", "S8", "S9"], sp=SP0)
    for s, ref in GOLD[cfg].items():
        for k, v in ref.items():
            assert out[s][k] == pytest.approx(v, rel=1e-12, abs=1e-12), (cfg, s, k)


# ---------- Monte Carlo driver: worker count, order, resume, cache ---------------------------------------------------------
def _design(P, **kw):
    return mc.run_design("B1", K=6, R=2, processes=P, scenarios=["S0", "S9"], **kw)


@pytest.fixture(scope="module")
def serial():
    return _design(1)


def _same(a, b):
    pd.testing.assert_frame_equal(a[0], b[0], check_exact=True)
    pd.testing.assert_frame_equal(a[1], b[1], check_exact=True)


def test_serial_equals_parallel_and_worker_count_does_not_matter(serial):
    _same(serial, _design(2))
    _same(serial, _design(3))


def test_no_duplicate_or_missing_trajectories(serial):
    df = serial[0]
    assert len(df) == 6 * 2 * 2
    assert not df.duplicated(["config", "k", "r", "scenario"]).any()
    assert set(df.k) == set(range(6)) and set(df.r) == {0, 1} and set(df.scenario) == {"S0", "S9"}


def test_global_latin_hypercube_is_independent_of_processes():
    a, _ = mc.outer_draws("B2", 50, 20261215)
    b, _ = mc.outer_draws("B2", 50, 20261215)
    assert a == b and len(a) == 50


def test_checkpoint_resume_and_chunk_size_are_exact(serial):
    d = Path(tempfile.mkdtemp())
    try:
        full = _design(2, checkpoint_dir=d, chunk=2)
        _same(serial, full)
        key_dir = next(d.iterdir())
        assert len(list(key_dir.glob("chunk_*.pkl"))) == 3
        (key_dir / "chunk_000002.pkl").unlink()                       # an interrupted run: one block missing
        _same(serial, _design(3, checkpoint_dir=d, chunk=2))         # resumed with another worker count
        (key_dir / "chunk_000000.pkl").write_bytes(b"truncated")      # a corrupt block is recomputed, never trusted
        _same(serial, _design(1, checkpoint_dir=d, chunk=2))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_cache_key_changes_with_inputs_and_not_with_workers():
    k0 = mc.design_key("B1", 6, 2, 20261215, ["S0"], "uniform", "independent", {})
    assert k0 == mc.design_key("B1", 6, 2, 20261215, ["S0"], "uniform", "independent", {})
    assert k0 != mc.design_key("B2", 6, 2, 20261215, ["S0"], "uniform", "independent", {})
    assert k0 != mc.design_key("B1", 7, 2, 20261215, ["S0"], "uniform", "independent", {})
    assert k0 != mc.design_key("B1", 6, 2, 20261216, ["S0"], "uniform", "independent", {})
    assert k0 != mc.design_key("B1", 6, 2, 20261215, ["S0", "S9"], "uniform", "independent", {})
    assert k0 != mc.design_key("B1", 6, 2, 20261215, ["S0"], "uniform", "independent", {"dt_min": 30.0})


def test_stale_cache_is_not_reused_after_a_change_of_inputs():
    d = Path(tempfile.mkdtemp())
    try:
        mc.run_design("B1", K=4, R=2, processes=1, scenarios=["S0"], checkpoint_dir=d, chunk=2)
        mc.run_design("B1", K=4, R=2, processes=1, scenarios=["S0"], base=1, checkpoint_dir=d, chunk=2)
        assert len(list(d.iterdir())) == 2                           # two keys, nothing overwritten
    finally:
        shutil.rmtree(d, ignore_errors=True)
