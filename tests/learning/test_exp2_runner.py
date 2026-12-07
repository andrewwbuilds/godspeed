"""The Experiment-2 runner's analysis helpers: tick-table series and its null."""

from __future__ import annotations

import numpy as np

from experiments.exp2_comm import series_from_ticks
from learning.comm_analysis import episode_permutation_mi


def _rows(episodes=3, ticks=8, slots=4):
    rows = []
    rng = np.random.default_rng(0)
    for e in range(episodes):
        for t in range(ticks):
            for s in range(slots):
                speaker = s % 2 == 0
                rows.append(dict(
                    episode_index=e, tick=t, slot=s, alive=True, is_speaker=speaker,
                    x=5 + (t % 3), y=5, patch_x=2 + e, patch_y=3,
                    action_type=int(rng.integers(0, 8)), direction=5,
                    emitted_symbol=int(rng.integers(0, 16)) if speaker else 16,
                    received_0=int(rng.integers(0, 16)) if not speaker else 16,
                    received_1=16, n_received=1,
                ))
    return rows


def test_series_shapes_and_validity():
    series = series_from_ticks(_rows())
    m, x, valid, r_x = series["listening_mi"]
    assert m.shape == x.shape == valid.shape
    assert m.shape[0] == 3 and valid.dtype == bool
    assert r_x == 8
    m2, x2, valid2, r9 = series["task_mi"]
    assert m2.shape == x2.shape == valid2.shape and r9 == 9
    assert m.shape[1] == 8 * 2  # ticks x listener slots


def test_series_null_runs_on_the_exported_shape():
    series = series_from_ticks(_rows())
    m, x, valid, r_x = series["listening_mi"]
    res = episode_permutation_mi(m, x, valid, b=50, seed=1, r_x=r_x)
    assert 0.0 <= res["observed"] <= np.log(17)
    assert 0.0 < res["p"] <= 1.0
