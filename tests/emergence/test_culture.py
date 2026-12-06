import json

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import adjusted_rand_score

from emergence import culture as C
from emergence.evidence import EvidenceLevel, Outcome, promote
from emergence.store import EventStore
from mocks.analytics_fixtures import culture as fx
from mocks.analytics_fixtures.base import concat_events, make_births, make_events
from mocks.analytics_fixtures.calibration import run_case

ALPHA = 0.05
N_NULL, MAX_FP = 200, 18  # one-sided binomial P(X >= 19 | p = 0.05, n = 200) ~ 0.01
N_POWER, MIN_POWER = 50, 0.8


def _acts(world, ticks, agents, acts, row=None, col=None):
    return make_events(
        world, ticks, "action", agents, row=row, col=col, payload={"action": np.array(acts)}
    )


def test_nbda_statistic_exact_small_case():
    adopt = np.array([[2, 6, 10]])
    c_tick = np.array([4, 4, 5])
    c_ego = np.array([1, 2, 2])
    c_par = np.array([0, 0, 0])
    v = C.nbda_statistic(adopt, c_tick, c_ego, c_par, n_ticks=10, window=5)
    # adopter 0 at t=2: own 0, at-risk {1, 2} have 0 -> 0; adopter 1 at t=6: own 1, at-risk {2}
    # has 2 -> -1; mean = -0.5
    assert v[0] == pytest.approx(-0.5)
    # a contact with a partner who adopts later does not count
    v2 = C.nbda_statistic(np.array([[8, 6, 10]]), c_tick, c_ego, c_par, 10, 5)
    assert v2[0] == pytest.approx(0.0)
    # rows are independent labellings; chunking does not change results
    rows = np.array([[2, 6, 10], [8, 6, 10], [6, 2, 10]])
    full = C.nbda_statistic(rows, c_tick, c_ego, c_par, 10, 5)
    tiny = C.nbda_statistic(rows, c_tick, c_ego, c_par, 10, 5, max_cells=1)
    np.testing.assert_allclose(full, tiny)


def test_adoption_contacts_strata_and_paths():
    ev = concat_events(
        [
            _acts(
                0,
                [0, 1, 2, 3, 4, 5],
                [1, 2, 3, 1, 2, 3],
                ["a", "a", "a", "X", "a", "a"],
                row=[0, 0.5, 40, 0, 0.6, 40],
                col=[0, 0.5, 40, 0, 0.6, 40],
            ),
            _acts(0, [7, 9], [2, 3], ["X", "X"], row=[0.0, 40.0], col=[0.0, 40.0]),
            make_events(0, [5, 8], "give", [3, 1], [1, 3], payload={"item": "f", "amount": 1.0}),
            make_events(
                0,
                [0, 0, 0],
                "policy_assign",
                [1, 2, 3],
                payload={"policy_id": np.array(["p", "p", "q"])},
            ),
        ]
    )
    births = make_births(0, [0, 0, 0], [None, 1, None], [1, 2, 3])
    s = EventStore.from_frames(events=ev, births=births)
    at = {r["agent_id"]: r["adoption_tick"] for r in C.adoption_times(s, "X").iter_rows(named=True)}
    assert at == {1: 3, 2: 7, 3: 9}
    summ = C.adoption_summary(s, "X").row(0, named=True)
    assert summ["n_adopters"] == 3 and summ["adoption_rate"] == 1.0 and summ["first_tick"] == 3
    curve = C.adoption_curve(s, "X", n_points=10)
    assert curve.filter(pl.col("tick") == 7)["n_adopters"].item() == 2
    con = C.contacts(s, radius=1.0)
    pairs = set(
        zip(con["tick"].to_list(), con["ego"].to_list(), con["partner"].to_list(), strict=True)
    )
    # no two agents share a tick within 1 cell; each give event is a contact in both directions
    assert pairs == {(5, 3, 1), (5, 1, 3), (8, 1, 3), (8, 3, 1)}
    colo = C.contacts(s, radius=1.0, contact_events=())
    assert colo.height == 0
    two = EventStore.from_frames(
        events=_acts(0, [1, 1, 1], [1, 2, 3], ["a"] * 3, row=[0, 0.7, 2.5], col=[0, 0.7, 0])
    )
    c2 = C.contacts(two, radius=1.0)
    assert set(zip(c2["ego"].to_list(), c2["partner"].to_list(), strict=True)) == {(1, 2), (2, 1)}
    st = {r["agent_id"]: r for r in C.agent_strata(s, region_size=32).iter_rows(named=True)}
    assert st[1]["region"] == st[2]["region"] == "0_0" and st[3]["region"] == "1_1"
    assert (st[1]["policy"], st[3]["policy"]) == ("p", "q")
    assert st[2]["lineage"] == st[1]["lineage"] == "1" and st[3]["lineage"] == "3"
    paths = {r["agent_id"]: r for r in C.transmission_paths(s, "X", window=5).iter_rows(named=True)}
    # agent 3 adopts at 9 after contacts at 5 and 8 with agent 1 (adopted 3): other lineage, region
    assert paths[3]["n_adopter_contacts"] == 2 and paths[3]["source"] == 1
    assert paths[3]["same_lineage"] is False and paths[3]["same_region"] is False
    assert paths[2]["n_adopter_contacts"] == 0 and paths[2]["source"] is None
    sh = C.transfer_shares(C.transmission_paths(s, "X", window=5)).row(0, named=True)
    assert sh["frac_cross_lineage"] == 1.0 and sh["frac_with_adopter_contact"] == pytest.approx(
        1 / 3
    )


def test_profiles_similarity_and_diversity():
    ev = _acts(0, range(8), [1, 1, 1, 1, 2, 2, 3, 3], ["a", "b", "a", "b", "a", "b", "c", "c"])
    s = EventStore.from_frames(events=ev)
    w, a, acts, p = C.profile_matrix(s)
    assert acts == ["a", "b", "c"] and a.tolist() == [1, 2, 3]
    np.testing.assert_allclose(p, [[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])
    sim = C.behavioural_similarity(s, world_id=0)
    m = np.array(sim["similarity"])
    assert m[0, 1] == pytest.approx(1.0) and m[0, 2] == pytest.approx(0.0)
    assert sim["per_world"][0]["mean_similarity"] == pytest.approx(1 / 3)
    d = C.behavioural_diversity(s).row(0, named=True)
    assert d["n_action_types"] == 3
    assert d["mean_individual_entropy_bits"] == pytest.approx(2 / 3)
    assert d["mean_pairwise_js_bits"] == pytest.approx(2 / 3)


def test_clustering_recovers_planted_behaviour_types():
    b = fx.generate("planted", seed=4)
    s = b.store()
    out = C.behavioural_clusters(s, seed=0, exclude=[fx.VARIANT])
    aris = []
    for g in out["groups"]:
        t = b.truth[g["world_id"]]
        truth = dict(zip(t["agent_ids"], t["behaviour_type"], strict=True))
        aris.append(adjusted_rand_score([truth[x] for x in g["agent_ids"]], g["labels"]))
        assert g["k"] == fx.N_TYPES and not g["weak_structure"]
    assert min(aris) >= 0.9, aris
    agg = C.behavioural_clusters(s, method="agglomerative", per_world=False, exclude=[fx.VARIANT])
    assert agg["groups"][0]["k"] == fx.N_TYPES
    json.dumps(out, allow_nan=False)


def test_candidate_variant_and_detector_contract():
    s = fx.generate("planted", seed=2).store()
    assert C.candidate_variants(s)[0] == fx.VARIANT
    f = C.detect_social_transmission(s, seed=2)
    assert f.metrics["variant"] == fx.VARIANT
    assert f.evidence_level is EvidenceLevel.STATISTICAL_PATTERN and f.outcome is Outcome.DETECTED
    assert f.tests[0].n_units == 4 and f.tests[0].unit.value == "world"
    assert "candidate social transmission" in f.claim
    assert C.detect_social_transmission(s, seed=2).to_dict() == f.to_dict()
    with pytest.raises(ValueError):
        C.detect_social_transmission(s, strata=("weather",))
    empty = EventStore.from_frames(events=make_events(0, [1], "move", 1))
    assert C.detect_social_transmission(empty) is None
    assert C.summary(empty)["status"] == "unavailable"


def test_stratification_is_what_removes_the_confound():
    """Unstratified, the shared-environment null is (wrongly) detected most of the time."""
    hits = 0
    for sd in range(5):
        s = fx.generate("null:environment", seed=sd).store()
        f = C.detect_social_transmission(s, variant=fx.VARIANT, seed=sd, strata=())
        hits += f.outcome is Outcome.DETECTED
    assert hits >= 3


def test_summary_json_safe():
    s = fx.generate("planted", seed=1, n_worlds=2).store()
    out = C.summary(s, seed=1)
    json.dumps(out, allow_nan=False)
    assert out["data_label"] == "SYNTHETIC"
    assert out["variants"][0]["variant"] == fx.VARIANT
    assert out["findings"][0]["kind"] == "social_transmission"
    assert out["founder_removal_template"]["removal_tick"] is None


def _retention_store(frac_x, n=20, seed=0):
    rng = np.random.default_rng(seed)
    acts = np.where(rng.random(n) < frac_x, "X", "a")
    return EventStore.from_frames(events=_acts(0, np.full(n, 50), np.arange(n), acts))


def test_founder_removal_interface():
    spec = C.FounderRemovalSpec("X", removal_tick=40, horizon=30, n_naive=5)
    assert spec.to_dict()["unit"] == "run"
    treat = [_retention_store(0.1, seed=i) for i in range(6)]
    ctrl = [_retention_store(0.8, seed=100 + i) for i in range(6)]
    res = C.evaluate_founder_removal(treat, ctrl, spec, n_perm=999)
    assert res.n_treatment == res.n_control == 6
    assert res.effect_size.value < 0 and res.p_value < 0.05 and res.significant
    s = fx.generate("planted", seed=2).store()
    f = C.detect_social_transmission(s, variant="X", seed=2)
    promoted = promote(f, res)
    assert promoted.evidence_level is EvidenceLevel.EXPERIMENTALLY_VALIDATED
    assert C.retention(treat[0], "X", 40, 70, exclude=list(range(20))) is None


@pytest.mark.parametrize(
    "case", [c for c in fx.CALIBRATION_CASES if not c.expect_detect], ids=lambda c: c.name
)
def test_calibration_null_fpr(case):
    res = run_case(case, N_NULL, seed0=10_000, alpha=ALPHA)
    assert res.detected <= MAX_FP, res.as_row()


@pytest.mark.parametrize(
    "case", [c for c in fx.CALIBRATION_CASES if c.expect_detect], ids=lambda c: c.name
)
def test_calibration_power(case):
    res = run_case(case, N_POWER, seed0=20_000, alpha=ALPHA)
    assert res.rate >= MIN_POWER, res.as_row()
