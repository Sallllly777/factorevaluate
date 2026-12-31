"""4C contractual tests, independent of the local market."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from generation_buffer import buffered
from generation_exposure import scaling

from factor_evolution.evaluation.scores import quintile_target
from factor_evolution.library.budget import Budget
from factor_evolution.library.hs300 import read
from factor_evolution.library.portfolios import plan_id, recipe
from factor_evolution.library.records import connect
from factor_evolution.search.contracts import LIMITS
from factor_evolution.search.generations.edits import action, mutate
from factor_evolution.search.generations.engine import STYLES, balance, feedback, gates, priority

CFG = read(Path("design/three_generations_v1.json"))


def test_scaling_uses_only_available_exposure():
    e = pd.Series([1.0] * 40 + [2.0] * 20 + [7.0] * 10)
    limit, v = scaling(e, 40, 10)
    assert limit == 1 and v.iloc[59] == 0.5 and v.max() == 1
    e.iloc[60:] = 0
    limit2, v2 = scaling(e, 40, 10)
    assert limit == limit2 and v.iloc[:60].equals(v2.iloc[:60])


def test_real_lineage_decay():
    p = {
        "alias": "CN12",
        "family": "candle",
        "id": "A",
        "formula": {},
        "history": 1,
        "depth": 0,
        "plan": recipe(["cap", "A"]),
    }
    p["plan_id"] = plan_id(p["plan"])
    seen = {p["plan_id"]}
    for g, n in enumerate((3, 10, 5), 1):
        a = action(CFG, p, g)
        child = mutate(None, p, a, "x", CFG)
        assert child["plan"]["inputs"] == ["cap", "A"] and child["plan"]["window"] == n
        assert child["origin"] == p["plan_id"] and child["depth"] == g and child["plan_id"] not in seen
        seen.add(child["plan_id"])
        p = child


def test_wrong_edit():
    with pytest.raises(ValueError):
        action(CFG, {"alias": "CN02", "formula": {"field": "close"}}, 1)
    with pytest.raises(ValueError):
        action(CFG, {}, 4)


def accounts():
    b = {"drawdown_bp": 100, "industry_l1": 1, "net_bp": 1}
    for k in STYLES:
        b[k + "_abs"] = 0.1
        b[k + "_missing"] = 0
    return {"control": b, "treatment": {**b, "net_bp": 2}, "net": 1}


@pytest.mark.parametrize(
    "name,value",
    [
        ("log_size_missing", 0.011),
        ("beta60_abs", 0.26),
        ("vol20_abs", np.nan),
        ("industry_l1", 1.101),
        ("drawdown_bp", 120.01),
    ],
)
def test_risk_rejects(name, value):
    a = accounts()
    a["treatment"][name] = value
    assert name in gates({"net": 1}, a, CFG["gate"])


def test_no_free_promotion():
    a = accounts()
    assert not gates({"net": 1}, a, CFG["gate"])
    assert "shadow_only" in gates({"net": 1}, a, None)
    assert "no_parent_gain" in gates({"net": 0}, a, CFG["gate"])
    assert "below_anchor" in gates({"net": 1}, {**a, "net": -1}, CFG["gate"])
    a["treatment"]["net_bp"] = 0
    assert "negative_net" in gates({"net": 1}, a, CFG["gate"])


def proposals():
    return [
        {
            "seat": k,
            "status": "ready",
            "screen": {"delta_ic": ic, "common_delta_ic": ic, "delta_turn": t},
            "max_corr": c,
        }
        for k, ic, t, c in [("A", 0.01, 0.5, 0.2), ("B", 0.008, -0.1, None), ("C", -0.001, -0.4, 0.1)]
    ]


@pytest.mark.parametrize(
    "role,expected", [("prediction", "A"), ("execution", "B"), ("exploration", "C")]
)
def test_allocation(role, expected):
    chosen, back = priority(proposals(), role)
    assert chosen["seat"] == expected and not back


def test_unknown_similarity_falls_back_and_empty_skips():
    rows = proposals()
    for row in rows:
        row["max_corr"] = None
    picked, fallback = priority(rows, "exploration")
    assert picked["seat"] == "A" and fallback
    assert priority([], "prediction") == (None, False)


def test_feedback_no_pollution():
    rows = proposals()
    feedback(rows, [{"selected": "A", "trial": {"accepted": False, "reasons": ["vol20_abs"]}}])
    assert priority(rows, "prediction")[0]["seat"] == "B"
    assert priority(proposals(), "prediction")[0]["seat"] == "A"


def test_restored_budget():
    with closing(connect(":memory:")) as db:
        meter = Budget(db, "t", "p", "f", LIMITS)
        for k in ("seed/X", "f/a/1/X", "1/parent", "1/child", "f/a/2/X"):
            unit = "accounts" if k.startswith("1/") else "expressions"
            meter.run(k, {"k": k}, {unit: 1}, lambda: True)
        assert balance(meter, 1)["charged"]["expressions"] == 2
        assert balance(meter, 1)["charged"]["accounts"] == 2
        assert balance(meter, 2)["charged"] == meter.status()["charged"]


def test_band_exit_and_reset():
    x = pd.DataFrame(np.tile(np.arange(20, dtype=float), (4, 1)))
    x.iloc[1:, [15, 16]] = x.iloc[1:, [16, 15]].values
    x.iloc[2, 16] = np.nan

    def target(start, band):
        return quintile_target(buffered(x, start, 4, band), x.notna())

    assert target(0, 0).equals(quintile_target(x, x.notna()))
    assert target(0, 0.05).iloc[1, 16] > 0 and target(1, 0.05).iloc[1, 16] == 0
    assert target(0, 0.05).iloc[2, 16] == 0
