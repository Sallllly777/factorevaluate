import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_evolution.data.schema import FEATURES, UNITS
from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.engine import evaluate
from factor_evolution.expression.operators import DEFAULT
from factor_evolution.expression.registry import Operator, ratio

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {k: UNITS[k] for k in FEATURES}


def plan(expr, reg=DEFAULT):
    return compile_formula(expr, FIELDS, reg)


def matrix(x):
    return pd.DataFrame(x, dtype=float)


def ev(expr, **data):
    return evaluate({"out": plan(expr)}, data).signals["out"]


def test_text_json_normalization_and_sharing():
    tree = {"op": "delta", "args": [{"field": "close"}, 3], "version": 1}
    assert plan("  delta@1( close,3.0 ) ").root.digest == plan(tree).root.digest
    assert plan("close*2").root.digest != plan("2*close").root.digest
    p = plan("ts_mean(delta(close,3),5)")
    assert p.root.history == 7
    items = {"a": p, "b": plan("delta(close,3)+ts_mean(delta(close,3),5)")}
    assert evaluate(items, {"close": matrix(range(20))}).computed == 3


@pytest.mark.parametrize(
    "bad",
    [
        "__import__('os')",
        "close.shift(-1)",
        "delay(close,-3)",
        "ts_mean(close,0)",
        "ts_mean(close,3.5)",
        "ts_rank(close,99999)",
        "1+2",
        "close+volume",
        "close+is_st",
        "close()",
        "close_location(volume,low,close)",
        "where(close,high,low)",
        "delta(close)",
        "cs_rank@99(close)",
        "group_rank(close,industry)",
        "label",
        "adj_close",
        "trading",
        "nan",
        "close/1e500",
        {"field": "close", "path": "file"},
        {"op": "delay", "args": [{"field": "close"}, True]},
        {"op": "neg", "args": [{"field": "close"}], "version": None},
        "neg(" * 25 + "close" + ")" * 25,
    ],
)
def test_rejected(bad):
    with pytest.raises(ValueError):
        plan(bad)


def test_cycle():
    expr = {"op": "neg", "args": []}
    expr["args"].append(expr)
    with pytest.raises(ValueError, match="cyclic"):
        plan(expr)


def test_prices_and_diagnostics():
    inputs = {
        "high": matrix([4, 5, 3, 1, np.nan]),
        "low": matrix([2, 5, 4, 0, 2]),
        "close": matrix([3, 5, 3, 3, 2]),
    }
    result = evaluate({"pos": plan("close_location(high,low,close)")}, inputs)
    pd.testing.assert_frame_equal(result.signals["pos"], matrix([0.5, 0.5, np.nan, np.nan, np.nan]))
    assert list(result.diagnostics.values()) == [{"missing": 1, "flat": 1, "invalid_order": 2}]


def test_arithmetic_units_and_nan():
    c = matrix([1, 0, np.nan, 2])
    o = matrix([2, 1, 1, 1])
    pd.testing.assert_frame_equal(
        ev("1/(close/open)", close=c, open=o), matrix([2, np.nan, np.nan, 0.5])
    )
    pd.testing.assert_frame_equal(
        ev("where(gt(close,open),close,open)", close=c, open=o), matrix([2, 1, np.nan, 2])
    )
    assert ev("close/0", close=c).isna().all().all()
    pd.testing.assert_frame_equal(
        ev("amount/volume-close", close=c, amount=c * 2, volume=o * 2), c / o - c
    )


def test_strict_windows_mask_and_ties():
    x = matrix([[1, 1, 2], [2, np.nan, 2], [3, 3, 3], [4, 0, 3]])
    pd.testing.assert_frame_equal(
        ev("ts_mean(close,3)", close=x),
        matrix([[np.nan] * 3, [np.nan] * 3, [2, np.nan, 7 / 3], [3, np.nan, 8 / 3]]),
    )
    assert ev("cs_rank(close)", close=x).iloc[0].tolist() == [0.5, 0.5, 1]
    assert ev("ts_rank(close,2)", close=x).iloc[-1, 2] == 0.75
    active = x.notna()
    active.iloc[-1, 2] = False
    masked = evaluate({"a": plan("cs_rank(delay(close,1))")}, {"close": x}, active).signals["a"]
    assert np.isnan(masked.iloc[-1, 2]) and masked.iloc[-1, 0] == 0.75
    with pytest.raises(ValueError):
        ev("close+open", close=x, open=x.iloc[1:])


def test_operator_addition_pin_rollback():
    def twice(x):
        return x * 2

    def dense(x):
        return x.rank(axis=1, method="dense", pct=True)

    new = Operator("twice", 1, ("panel",), twice)
    v2 = Operator("cs_rank", 2, ("panel",), dense, ratio)
    experimental = DEFAULT.extend(v2, new, pins={"cs_rank": 2})
    stable = plan("cs_rank(close)")
    assert stable.root.digest == plan("cs_rank(close)", DEFAULT.extend(v2)).root.digest
    assert stable.root.digest == plan(stable.root.tree(), experimental).root.digest
    other = plan("cs_rank(close)", experimental)
    assert stable.root.digest != other.root.digest
    out = evaluate(
        {"x": stable, "y": other, "z": plan("twice(close)", experimental)},
        {"close": matrix([[1, 1, 2, 3]])},
    )
    assert out.signals["x"].iloc[0, 0] != out.signals["y"].iloc[0, 0]
    assert out.signals["z"].iloc[0, 3] == 6
    with pytest.raises(ValueError, match="Duplicate"):
        experimental.extend(new)
    with pytest.raises(ValueError):
        plan("twice(close)")


def test_examples_prefix_invariant():
    formulas = json.loads((ROOT / "examples/factors.json").read_text())
    control = json.loads((ROOT / "design/policy_example.json").read_text())["local_control_example"]
    assert formulas["R"] == control["parent"] and formulas["B"] == control["comparator"]
    graph = {k: plan(v) for k, v in formulas.items()}
    x = matrix(np.random.default_rng(8).uniform(size=(55, 8)))
    data = {"high": x + 1, "close": x, "low": x * 0.4, "volume": x * 400}
    full = evaluate(graph, data)
    short = evaluate(graph, {k: v.iloc[:35] for k, v in data.items()})
    for k, v in full.signals.items():
        pd.testing.assert_frame_equal(v.iloc[:35], short.signals[k])
    pd.testing.assert_frame_equal(full.signals["R"], full.signals["A"] * full.signals["B"])


def test_release_lock():
    definitions = runpy.run_path(str(ROOT / "tools/lock_operators.py"))
    assert definitions["contracts"]() == json.loads(definitions["LOCK"].read_text(encoding="utf8"))
