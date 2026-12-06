"""Cross-check with the learning side's CIC/communication statistics (issue AND-26).

Both implementations read the same SYNTHETIC fixture, which has a closed-form CIC
(`mocks/analytics_fixtures/crosscheck_cic.py`). The learning module is imported read-only from a
git revision; the test skips when that revision is not available in the clone.
"""

import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from emergence import communication as E
from emergence.vocab import DEFAULT_VOCAB
from mocks.analytics_fixtures import crosscheck_cic as X

BITS = 1.0 / np.log(2.0)
REV = "origin/eng2/learning"
TOL = 0.05  # bits


def _bench_module():
    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "benchmarks"
        / "emergence"
        / "crosscheck_cic.py"
    )
    name = "_emergence_crosscheck_cic"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load():
    bench = _bench_module()
    episode_rows = bench.episode_rows
    to_episode_stats = bench.to_episode_stats
    load_learning_module = bench.load_learning_module
    try:
        mod = load_learning_module(REV)
    except (subprocess.CalledProcessError, FileNotFoundError):  # pragma: no cover - env dependent
        pytest.skip(f"{REV}:learning/comm_analysis.py not available in this clone")
    return mod, episode_rows, to_episode_stats


@pytest.fixture(scope="module")
def impl():
    return _load()


@pytest.mark.parametrize("variant", X.VARIANTS)
def test_same_statistics_from_the_same_events(impl, variant):
    mod, episode_rows, to_episode_stats = impl
    bundle = X.generate(variant, seed=21, n_episodes=16, episode_len=256)
    store = bundle.store()
    cue = E.cue_measures(store, DEFAULT_VOCAB, "local")["per_world"]["0"]
    run = mod.run_statistics(
        to_episode_stats(mod, episode_rows(store, DEFAULT_VOCAB), "conditional")[0]
    )
    assert cue["speaker_entropy_bits"] == pytest.approx(run["speaker_entropy"] * BITS, abs=TOL)
    assert cue["cic_one_step_bits"] == pytest.approx(run["cic"] * BITS, abs=TOL)
    assert cue["cic_given_own_context_bits"] == pytest.approx(
        run["cic_conditional"] * BITS, abs=TOL
    )


@pytest.mark.parametrize("variant", ["planted:uniform", "planted:skewed", "planted:noisy"])
def test_both_track_the_closed_form(impl, variant):
    mod, episode_rows, to_episode_stats = impl
    bundle = X.generate(variant, seed=22, n_episodes=16, episode_len=256)
    truth = bundle.truth["analytic_per_world"][0]
    store = bundle.store()
    cue = E.cue_measures(store, DEFAULT_VOCAB, "local")["per_world"]["0"]
    run = mod.run_statistics(
        to_episode_stats(mod, episode_rows(store, DEFAULT_VOCAB), "conditional")[0]
    )
    assert cue["cic_one_step_bits"] == pytest.approx(truth["cic_bits"], abs=0.06)
    assert run["cic"] * BITS == pytest.approx(truth["cic_bits"], abs=0.06)


def test_null_reports_no_cic(impl):
    mod, episode_rows, to_episode_stats = impl
    bundle = X.generate("null:independent", seed=23, n_episodes=16, episode_len=256)
    store = bundle.store()
    cue = E.cue_measures(store, DEFAULT_VOCAB, "local")["per_world"]["0"]
    run = mod.run_statistics(
        to_episode_stats(mod, episode_rows(store, DEFAULT_VOCAB), "conditional")[0]
    )
    assert abs(cue["cic_one_step_bits"]) < TOL
    assert abs(run["cic"] * BITS) < TOL


def test_naive_conversion_pitfall_is_the_marginal(impl):
    """Replaying events as `cic_sums = count(m, a)` double-counts p(m) in their formula: the
    result matches only for a uniform marginal. Documented in docs/analytics/crosscheck_cic.md."""
    mod, episode_rows, to_episode_stats = impl
    for variant, expect_agree in (("planted:uniform", True), ("planted:skewed", False)):
        bundle = X.generate(variant, seed=24, n_episodes=16, episode_len=256)
        store = bundle.store()
        rows = episode_rows(store, DEFAULT_VOCAB)
        good = mod.run_statistics(to_episode_stats(mod, rows, "conditional")[0])["cic"] * BITS
        naive = mod.run_statistics(to_episode_stats(mod, rows, "naive")[0])["cic"] * BITS
        if expect_agree:
            assert naive == pytest.approx(good, abs=TOL)
        else:
            assert naive < good - 0.3
