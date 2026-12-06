"""Economic analytics (brief section 16): exact unit tests on hand-made SYNTHETIC events and
detector calibration on SYNTHETIC fixtures (FPR on matched nulls, power on planted structure)."""

import json

import numpy as np
import pytest

from emergence import economic as E
from mocks.analytics_fixtures import economic as F
from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_events
from mocks.analytics_fixtures.calibration import run_case


def _store(events):
    return FixtureBundle("hand", "planted", 0, {}, {}, concat_events(events)).store()


def _give(w, t, a, b, item="food", row=0.0, col=0.0):
    t = np.atleast_1d(t)
    return make_events(
        w, t, "give", a, b, row=row, col=col, payload={"item": np.full(t.size, item), "amount": 1.0}
    )


def _act(kind, w, t, a, item, row=0.0, col=0.0, amount=1.0):
    t = np.atleast_1d(t)
    return make_events(
        w, t, kind, a, row=row, col=col, payload={"item": np.full(t.size, item), "amount": amount}
    )


# ---------------------------------------------------------------------------------------------
# calibration (SYNTHETIC fixtures)
N_NULL, MAX_FP, N_POWER, MIN_POWER = 200, 18, 50, 40


# slowest first so pytest-xdist packs workers well
@pytest.mark.parametrize(
    "case", sorted(F.CALIBRATION_CASES, key=lambda c: c.expect_detect), ids=lambda c: c.name
)
def test_calibration(case):
    if case.expect_detect:
        res = run_case(case, N_POWER, seed0=10_000)
        assert res.detected >= MIN_POWER, res.as_row()
    else:
        res = run_case(case, N_NULL, seed0=20_000)
        assert res.detected <= MAX_FP, res.as_row()


# ---------------------------------------------------------------------------------------------
# descriptive metrics
def test_time_pairs_match_brute_force():
    t = np.sort(np.random.default_rng(0).integers(0, 50, 80))
    k, j = E._time_pairs(t, 4)
    got = set(zip(k.tolist(), j.tolist(), strict=True))
    want = {(a, b) for a in range(80) for b in range(80) if 0 < t[b] - t[a] <= 4}
    assert got == want


def test_reciprocal_exchange_rate_window():
    st = _store(
        [_give(0, 0, 1, 2), _give(0, 2, 2, 1, "wood"), _give(1, 0, 1, 2), _give(1, 9, 2, 1)]
    )
    r = E.reciprocal_exchange_rate(st, window=5).sort("world_id")
    assert r["return_rate"].to_list() == [0.5, 0.0]
    same = E.reciprocal_exchange_rate(st, window=5, require_different_item=True)
    assert same["return_rate"][0] == 0.5
    st2 = _store([_give(0, 0, 1, 2), _give(0, 2, 2, 1)])
    assert E.reciprocal_exchange_rate(st2, require_different_item=True)["return_rate"][0] == 0


def test_volume_and_recurrence():
    st = _store([_give(0, [0, 1, 2], 1, 2), _give(0, 3, 2, 3, "wood")])
    v = E.transfer_volume(st).row(0, named=True)
    assert (v["n_transfers"], v["amount"], v["n_pairs"], v["n_items"]) == (4, 4.0, 2, 2)
    r = E.transfer_recurrence(st).row(0, named=True)
    assert r["repeat_share"] == pytest.approx(0.5) and r["n_repeat_pairs"] == 1
    assert E.transfer_volume(_store([_act("harvest", 0, 0, 1, "food")])) is None


def test_specialization_entropy_and_geography():
    st = _store(
        [
            _act("harvest", 0, range(4), 1, "food", row=0.0, col=0.0),
            _act("harvest", 0, range(2), 2, "food", row=15.0, col=15.0),
            _act("harvest", 0, range(2, 4), 2, "wood", row=15.0, col=15.0),
        ]
    )
    s = E.activity_specialization(st).sort("agent_id")
    assert s["entropy_bits"].to_list() == pytest.approx([0.0, 1.0])
    assert s["normalized_entropy"].to_list() == pytest.approx([0.0, 1.0])
    assert s["dominant_share"].to_list() == pytest.approx([1.0, 0.5])
    g = E.geographic_dependence(st, region_size=10).row(0, named=True)
    # food: 4 of 6 from its top region, wood: 2 of 2 -> mean (2/3 + 1) / 2
    assert g["n_regions"] == 2 and g["top_region_share"] == pytest.approx(5 / 6)


def test_storage_matches_drop_to_later_pickup_at_same_cell():
    st = _store(
        [
            _act("drop", 0, 1, 1, "food", row=2.0, col=3.0),
            _act("pickup", 0, 4, 1, "food", row=2.0, col=3.0),
            _act("drop", 0, 2, 2, "wood", row=5.0, col=5.0),
            _act("pickup", 0, 3, 2, "wood", row=6.0, col=5.0),  # other cell: no match
        ]
    )
    s = E.storage(st).row(0, named=True)
    assert s["n_drops"] == 2 and s["retrieved_share"] == 0.5
    assert s["self_retrieved_share"] == 0.5 and s["median_delay"] == 3
    assert E.storage(st, max_delay=2)["retrieved_share"][0] == 0
    assert E.storage(_store([_act("drop", 0, 1, 1, "food")])) is None


def test_concentration_productivity_and_sustainability():
    st = _store(
        [
            _act("harvest", 0, 0, 1, "food", amount=4.0),
            _act("harvest", 0, 0, 2, "food", amount=1.0),
            _act("move", 0, 9, 1, "food"),
            _give(0, 1, 1, 2),
        ]
    )
    c = E.concentration(st).row(0, named=True)
    # holdings: agent 1 = 4 - 1 = 3, agent 2 = 1 + 1 = 2 -> gini = (3 - 2) / (2 * 5)
    assert c["holdings_gini"] == pytest.approx(0.1)
    assert c["receipts_gini"] == pytest.approx(0.0)
    p = E.productivity(st).sort("agent_id")
    # agent 1 acts at ticks 0..9 (10 ticks); agent 2 acts only at tick 0 (receiving is not acting)
    assert p["per_tick"].to_list() == pytest.approx([0.4, 1.0])
    s = E.sustainability(st)
    assert s["status"] == "unavailable" and "consume" in s["reason"]
    st2 = _store([_act("harvest", 0, 0, 1, "food", amount=4.0), _act("consume", 0, 3, 1, "food")])
    s2 = E.sustainability(st2, n_windows=1)
    assert s2["windows"][0]["production_consumption_ratio"] == pytest.approx(4.0)


def test_pass_through_flow():
    st = _store([_give(0, 0, 1, 2, "x"), _give(0, 2, 2, 3, "x"), _give(0, 3, 2, 1, "x")])
    r = E.pass_through_flow(st, window=5, n_perm=19)["per_world"][0]
    # 1->2 passes on (2->3, same item, third party); 2->1 back to the sender does not count
    assert r["pass_through_share"] == pytest.approx(1 / 3)
    assert r["n_pass_through_agents"] == 1 and r["mean_downstream_partners"] == 1
    assert r["consumed_share"] is None
    assert E.pass_through_flow(_store([_act("harvest", 0, 0, 1, "x")]))["status"] == "unavailable"


def test_route_recurrence_needs_transfers_at_both_ends():
    ticks = np.arange(8)
    cols = np.where(ticks % 2 == 0, 1.0, 15.0)
    ev = [_give(0, int(t), 1, 9, row=1.0, col=float(c)) for t, c in zip(ticks, cols, strict=True)]
    r = E.route_recurrence(_store(ev), region_size=10, min_trips=3).row(0, named=True)
    assert r["n_trips"] == 14 and r["n_recurrent_routes"] == 2  # agents 1 and 9 share the sites
    moves = [make_events(0, range(8), "move", 1, row=1.0, col=cols)]
    assert E.route_recurrence(_store(moves)) is None


# ---------------------------------------------------------------------------------------------
# detectors: contract
def test_detectors_unavailable_without_events():
    st = _store([make_events(0, [0], "move", [1], row=0.0, col=0.0)])
    assert E.detect_reciprocal_exchange(st) is None
    assert E.detect_specialization(st) is None


def test_detector_findings_contract_and_determinism():
    st = F.generate("planted", 1, n_worlds=1).store()
    for name, fn in E.DETECTORS.items():
        f1, f2 = fn(st, seed=5), fn(st, seed=5)
        assert f1.to_dict() == f2.to_dict(), name
        assert f1.data_label.value == "SYNTHETIC"
        assert all(t.n_units == 1 for t in f1.tests)
        assert any("single world" in x for x in f1.limitations)
        assert "currency" not in f1.claim.lower() and "trade route" not in f1.claim.lower()


def test_summary_is_strict_json():
    s = E.summary(F.generate("planted", 0, n_worlds=2, ticks=60).store())
    json.dumps(s, allow_nan=False)
    assert s["data_label"] == "SYNTHETIC" and s["n_worlds"] == 2
    assert s["sustainability"]["status"] == "ok"
    assert s["findings"]["reciprocal_exchange"]["status"] == "ok"
    s2 = E.summary(_store([_give(0, 0, 1, 2)]))
    json.dumps(s2, allow_nan=False)
    assert s2["sustainability"]["status"] == "unavailable"
    assert s2["storage"] == {"status": "unavailable"}
    assert s2["findings"]["specialization"] == {"status": "unavailable"}
