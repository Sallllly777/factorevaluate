"""Simple hand-calculated checks for the offline summary."""
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

diagnostic = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/cn_diagnostics.py"))[
    "diagnostic"
]


def test_fixed_membership_and_cost():
    idx = pd.date_range("2024-01-01", periods=3)
    x = pd.DataFrame([[1, 2, 3, 4, 5]] * 3, index=idx)
    label = x / 10000
    score, daily = diagnostic({"a": x}, label)
    assert score["stats"]["a"]["rank_ic"] == pytest.approx(1)
    assert score["stats"]["a"]["gross_bp"] == pytest.approx(4)
    assert daily["a"]["traded"].tolist() == [2, 0, 0]
    np.testing.assert_allclose(daily["a"]["after_cost_bp"], [-6, 4, 4])


def test_missing_future_does_not_replace_top_stock():
    idx = pd.date_range("2024-01-01", periods=3)
    x = pd.DataFrame([[1, 2, 3, 4, 5, 6]] * 3, index=idx)
    label = x / 10000
    label.iloc[1, -1] = np.nan
    score, daily = diagnostic({"a": x}, label)
    assert score["ic_days"] == 3
    assert score["stats"]["a"]["missing_leg_observations"] == 1
    assert score["stats"]["a"]["spread_days"] == 2
    assert daily.index.tolist() == [idx[0], idx[-1]]
