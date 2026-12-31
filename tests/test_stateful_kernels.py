"""State transitions, prefix consistency and restart tests independent of routing."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from factor_evolution.expression.operators.stateful import delta_cap, trade_when, ts_ema


def panel(values):
    return pd.DataFrame({"a": values}, dtype=float)


def test_trade_when_priority_invalid_inputs_and_reentry():
    score = panel([1, 2, 3, np.nan, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    trigger = panel([0, 1, np.nan, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    leave = panel([0, 0, 0, 0, np.nan, 0, 1, 0, 0, 0, 1, 0, 0, 0])
    active = score.notna() | score.isna()
    active.iloc[[10, 12]] = False
    member = active.copy()
    member.iloc[10] = True
    result, stats = trade_when(trigger, score, leave, active=active, member=member)
    nan = np.nan
    expected = panel([nan, 2, 2, 2, nan, 2, nan, nan, 9, 9, nan, 9, nan, nan])
    pd.testing.assert_frame_equal(result, expected)
    assert stats["exited"] == stats["unknown_exit"] == stats["unknown_trigger"] == 1
    assert stats["paused"] == stats["outside"] == stats["rejected_score"] == 1
    assert stats["reset"] == stats["initialized"] == stats["updated"] == 2
    assert stats["held"] == 5 and stats["waiting"] == 3 and stats["emitted"] == 7


def test_delta_cap_steps_from_filtered_value_and_pauses():
    score = panel([0.5, 4, 4, -2, np.nan, 8, 2, 7, 9])
    active = score.notna() | score.isna()
    member = active.copy()
    active.iloc[[5, 7]] = False
    member.iloc[7] = False
    result, stats = delta_cap(score, 0.25, active=active, member=member)
    expected = panel([0.5, 0.75, 1, 0.75, np.nan, np.nan, 1, np.nan, 9])
    pd.testing.assert_frame_equal(result, expected)
    assert stats["clipped"] == 4 and stats["updated"] == 6
    assert stats["held"] == stats["reset"] == stats["paused"] == 1


def test_recursive_ema_warms_again_after_each_gap():
    score = panel([2, 4, 6, 8, np.nan, 2, 2, 2, 9, 3, 4, 2, 1, 3])
    active = score.notna() | score.isna()
    member = active.copy()
    active.iloc[8] = False
    member.iloc[10] = False
    result, stats = ts_ema(score, 3, active=active, member=member)
    nan = np.nan
    expected = panel([nan, nan, 4.5, 6.25, nan, nan, nan, 2, nan, nan, nan, nan, nan, 2.25])
    pd.testing.assert_frame_equal(result, expected)
    assert stats["reset"] == 3 and stats["initialized"] == 4 and stats["warming"] == 7
    identity, _ = ts_ema(score, 1, active=active, member=member)
    pd.testing.assert_frame_equal(identity, score.where(active & member))


@pytest.mark.parametrize("kernel", [delta_cap, ts_ema, trade_when])
def test_checkpoint_matches_continuous_run_and_every_prefix(kernel):
    rng = np.random.default_rng(62)
    score = pd.DataFrame(rng.normal(size=(75, 9)))
    score.iloc[9:14, 1] = np.nan
    trigger = score.gt(0).astype(float).where(score.notna())
    leave = score.lt(-2).astype(float).where(score.notna())
    active = pd.DataFrame(rng.random(score.shape) > 0.05)
    member = pd.DataFrame(rng.random(score.shape) > 0.10)

    def run(s, initial=None):
        args = {
            delta_cap: (score.iloc[s], 0.1),
            ts_ema: (score.iloc[s], 7),
            trade_when: (trigger.iloc[s], score.iloc[s], leave.iloc[s]),
        }
        checkpoint = {}
        result, stats = kernel(
            *args[kernel],
            active=active.iloc[s],
            member=member.iloc[s],
            initial=initial,
            checkpoint=checkpoint,
        )
        return result, stats, json.loads(json.dumps(checkpoint, allow_nan=False))

    full, totals, final = run(slice(None))
    previous = None
    pieces = []
    diagnostics = Counter()
    for start, end in [(0, 1), (1, 5), (5, 16), (16, 60), (60, 75)]:
        part, stats, previous = run(slice(start, end), previous)
        pieces.append(part)
        diagnostics.update(stats)
        prefix, _, _ = run(slice(end))
        pd.testing.assert_frame_equal(full.iloc[:end], prefix, check_exact=True)
    pd.testing.assert_frame_equal(pd.concat(pieces), full, check_exact=True)
    assert previous == final and dict(diagnostics) == totals
    json.dumps(totals, allow_nan=False)
    for invalid in ({"operator": "wrong"}, {"version": 2}, {"values": []}, {"parameter": -9}):
        with pytest.raises(ValueError, match="checkpoint"):
            run(slice(1), {**previous, **invalid})


def test_malformed_masks_predicates_and_ema_counts_fail():
    x = panel([1, 1])
    valid = x.notna()
    with pytest.raises(ValueError, match="counts"):
        initial = {"operator": "ts_ema", "version": 1, "parameter": 2, "values": [1], "counts": [0]}
        ts_ema(x, 2, active=valid, member=valid, initial=initial)
    with pytest.raises(ValueError, match="axes"):
        delta_cap(x, 1, active=valid.iloc[::-1], member=valid)
    with pytest.raises(ValueError, match="booleans"):
        delta_cap(x, 1, active=x, member=valid)
    with pytest.raises(ValueError, match="predicate"):
        trade_when(x, x, panel([-1, 2]), active=valid, member=valid)
    value, _ = trade_when(x, x, False, active=valid, member=valid)
    pd.testing.assert_frame_equal(value, x)
