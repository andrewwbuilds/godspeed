import numpy as np
import pytest

from mocks.fixtures import FIXTURES, run_fixture


@pytest.fixture(scope="module")
def runs():
    return {name: run_fixture(name, steps=40) for name in FIXTURES}


def _events(arr):
    return [tuple(x) for x in np.argwhere(arr).tolist()]


def test_death_gap_birth(runs):
    o = runs["death_gap_birth"]
    assert (8, 0) in _events(o["terminated"]) and (10, 0) in _events(o["born"])
    assert not o["alive"][9, 0]
    assert o["agent_id"][7, 0] == 0 and o["agent_id"][10, 0] == 5


def test_death_then_birth_next_tick(runs):
    o = runs["death_then_birth_next_tick"]
    term, born = _events(o["terminated"]), _events(o["born"][1:])
    born = [(t + 1, s) for t, s in born]
    assert term[:3] == [(8, 0), (16, 1), (21, 0)]
    assert all((t + 1, s) in born for t, s in term[:3])
    assert not np.any(o["terminated"] & o["born"])


def test_same_tick_death_birth(runs):
    o = runs["same_tick_death_birth"]
    both = _events(o["terminated"] & o["born"])
    assert both[:3] == [(8, 0), (16, 1), (20, 0)]
    t, s = both[0]
    assert o["alive"][t, s] and o["agent_id"][t, s] != o["agent_id"][t - 1, s]
    assert o["age"][t, s] == 0
    assert np.all(o["agent_id"][t - 1 : t + 1, :][:, s] >= 0)


def test_truncation_autoreset(runs):
    o = runs["truncation_autoreset"]
    t = 12
    assert o["truncated"][t].tolist() == [False, True, True, True, False, False]
    assert o["born"][t].tolist() == [True, True, True, True, False, False]
    assert (8, 0) in _events(o["terminated"])
    assert not np.any(o["truncated"] & o["terminated"])
    assert o["agent_id"][t].tolist()[:4] == [0, 1, 2, 3]


def test_all_dead(runs):
    o = runs["all_dead"]
    assert _events(o["terminated"]) == [(8, 0), (16, 1), (24, 2), (32, 3)]
    assert not o["alive"][32:].any() and o["world_done"][32] and not o["world_done"][31]
    assert not o["born"][1:].any()


def test_reproduction(runs):
    o = runs["reproduction"]
    assert o["born"][1].tolist() == [False, True, False]
    assert o["parent_id"][1].tolist() == [-1, 0, -1]
    assert o["agent_id"][1].tolist() == [0, 1, -1]
