from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_evolution.evaluation.scores import quintile_target
from factor_evolution.library.cn_eval import fractional
from factor_evolution.library.cn_fields import SPEC, supplement, task_for
from factor_evolution.library.cn_pairs import dimension, select
from factor_evolution.library.gtja_audit import adapt, audit
from factor_evolution.library.hs300 import FORM, read
from factor_evolution.library.models import TaskSpec


def sample():
    dates = pd.date_range("2025-01-01", periods=4)
    cols = pd.Index(["a"], name="symbol")
    idx = pd.MultiIndex.from_product([dates, cols])

    def panel(x):
        return pd.DataFrame(x, index=dates, columns=cols, dtype=float)

    raw = {"open": panel([10, 5.5, 5, 5]), "close": panel([11, 4.5, 5, 6]), "volume": panel(100)}
    adj = panel([1, 2, 2, 2])
    cap = pd.DataFrame(
        {"turn_pct": 2, "active": True, "small_denominator": False, "float_shares_est": 5000.0},
        index=idx,
    )
    bands = pd.DataFrame(
        {
            "upper": [11, 5.5, 5.5, 5.5],
            "lower": [9, 4.5, 4.5, 4.5],
            "unknown": [False, False, True, False],
            "suspended": False,
            "at_upper": False,
        },
        index=idx,
    )
    return raw, adj, cap, bands


def test_close_flags_and_unknown():
    x, a = supplement(*sample())
    assert x["close_at_upper"].iloc[:2, 0].tolist() == [1, 0]
    assert x["close_at_lower"].iloc[:2, 0].tolist() == [0, 1]
    assert x["close_at_upper"].iloc[2:].isna().all().all()
    assert a["outside_bounds"] == 1 and a["unknown"] == 1


def test_split_and_future():
    args = sample()
    x, _ = supplement(*args)
    assert x["overnight_return"].iloc[1, 0] == 0
    assert x["intraday_return"].iloc[1, 0] == pytest.approx(-1 / 5.5)
    args[1].iloc[-1, 0] = 77
    args[0]["close"].iloc[-1, 0] = 4
    y, _ = supplement(*args)
    for k in x:
        pd.testing.assert_frame_equal(x[k].iloc[:-1], y[k].iloc[:-1])


def test_share_units():
    raw, adj, cap, bands = sample()
    cap.iloc[1, cap.columns.get_loc("small_denominator")] = True
    x, _ = supplement(raw, adj, cap, bands)
    assert x["turnover"].iloc[0, 0] == 0.02
    assert np.isnan(x["float_shares_est"].iloc[1, 0])
    cap["turn_pct"] = 0.02
    with pytest.raises(ValueError, match="units"):
        supplement(raw, adj, cap, bands)


def test_broken_axes():
    raw, adj, cap, bands = sample()
    with pytest.raises(ValueError, match="axes"):
        supplement(raw, adj.iloc[:-1], cap, bands)


def test_event_ties():
    x = pd.DataFrame([[1] * 10, [1] + [0] * 9, list(range(10)), [np.nan] * 10])
    t = fractional(x)
    np.testing.assert_allclose(t.sum(axis=1), 0, atol=1e-12)
    assert t.iloc[[0, 3]].abs().sum().sum() == 0
    assert t.iloc[1, 0] == pytest.approx(0.5)
    np.testing.assert_allclose(t.iloc[1, 1:], -0.5 / 9)
    pd.testing.assert_frame_equal(t, fractional(x.iloc[:, ::-1]).iloc[:, ::-1])
    np.testing.assert_allclose(t.iloc[2], quintile_target(x, x.notna()).iloc[2])


def test_dedup_reverse_unknown():
    entry = {
        "exact": False,
        "review": False,
        "unknown": None,
        "abs": 0.91,
        "same": 0.1,
        "opposite": 0.7,
    }
    rows = {
        ("A", "B"): entry,
        ("A", "C"): dict(entry, unknown="short"),
        ("B", "C"): dict(entry, abs=0.1),
    }
    out = select(["A", "B", "C"], rows)
    assert out["keep"] == ["A", "C"] and out["unknown"] == [["A", "C"]]
    assert out["removed"] == {"B": ["A"]}


def test_shared_dimension():
    x = pd.DataFrame([np.arange(220), np.ones(220)])
    r = dimension({"a": x, "b": -x}, {"ab": ["a", "b"]})
    assert r["days"] == 1 and r["ab"] == pytest.approx(1)


@pytest.mark.parametrize(
    "expr", ["SMA(CLOSE,5,1)", "CLOSE^2", "A.B(CLOSE)", "RANK(CLOSE);", "HIGHDAY(HIGH,5)"]
)
def test_reject_unreviewed(expr):
    with pytest.raises(ValueError):
        adapt(expr)


def test_preflight():
    r = audit()
    assert sum(r["counts"].values()) == 191
    assert [x["id"] for x in r["items"] if "stub" in x["review"]] == [165, 183]
    assert [v["alias"] for v in r["items"] if v["status"] == "implemented"] == ["CN11", "CN12"]


def test_library_versioned():
    base = TaskSpec(**read(Path("reports/m3_task.json")))
    new = task_for(base)
    assert new.id != base.id and new.snapshot == base.snapshot
    assert "turnover" not in base.fields and new.fields["float_shares_est"] == "shares"
    ids = [new.compile(x["formula"]).root.digest for x in read(SPEC).values()]
    assert len(set(ids)) == 12
    for f in read(FORM).values():
        assert base.compile(f).root.digest == new.compile(f).root.digest
