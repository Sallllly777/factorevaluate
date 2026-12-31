import json

import numpy as np
import pandas as pd
import pytest
from test_qfq import split_feed

from factor_evolution.data import store
from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.derived import RECIPES, materialize
from factor_evolution.expression.dialects.brain import convert_batch, translate
from factor_evolution.expression.engine import evaluate
from factor_evolution.expression.published import postprocess
from factor_evolution.runner import run

FIELDS = {
    "close": "price",
    "open": "price",
    "high": "price",
    "low": "price",
    "volume": "shares",
    **RECIPES,
}


@pytest.mark.parametrize(
    "expr,status",
    [
        ("__import__('os')", "unsupported"),
        ("close.__class__", "unsupported"),
        ("group_rank(cashflow_op,subindustry)", "missing_data"),
        ("rank(adv20)", "missing_data"),
        ("rank(future_return)", "missing_data"),
        ("trade_when(close>open,close,-1)", "invalid"),
        ("delay(close,1)", "unsupported"),
        ("winsorize(close,limit=2)", "unsupported"),
        ("winsorize(close,std=2,std=3)", "unsupported"),
        ("rank(open,rate=0)", "unsupported"),
        ("a=close; a=volume; a", "invalid"),
        ("close=open; close", "invalid"),
        ("x=x+1; x", "invalid"),
        ("ts_delay(close,-1)", "invalid"),
        ("open+volume", "invalid"),
        ("log(close)", "invalid"),
        ("rank(" * 30 + "close" + ")" * 30, "invalid"),
    ],
)
def test_blocked(expr, status):
    result = translate(expr, FIELDS)
    assert result["status"] == status and "tree" not in result


def test_local_semantics_review_and_immutable_tree():
    formulas = {"a": "x = ts_delta(close,3); rank(-x)"}
    with pytest.raises(ValueError, match="Review"):
        convert_batch(formulas, FIELDS)
    trees, reviews = convert_batch(formulas, FIELDS, accept_local=True)
    assert (
        compile_formula(trees["a"], FIELDS).root.digest
        == compile_formula("cs_rank(-delta(close,3))", FIELDS).root.digest
    )
    assert reviews["a"]["source"] == formulas["a"] and trees["a"]["version"] == 1
    with pytest.raises(ValueError):
        convert_batch({**formulas, "bad": "cap"}, FIELDS, accept_local=True)


@pytest.mark.parametrize(
    "cmp,expect",
    [
        (">", [0, 0, 1]),
        ("<", [1, 0, 0]),
        ("<=", [1, 1, 0]),
        (">=", [0, 1, 1]),
        ("==", [0, 1, 0]),
        ("!=", [1, 0, 1]),
    ],
)
def test_predicate_syntax_and_nan(cmp, expect):
    s = f"r=close {cmp} open; r ? 1 : 0"
    plan = compile_formula(translate(s, FIELDS)["tree"], FIELDS)
    data = {
        "close": pd.DataFrame([[1.0, 2.0, 3.0, np.nan]]),
        "open": pd.DataFrame([[2.0, 2.0, 2.0, 2.0]]),
    }
    got = evaluate({"p": plan}, data).signals["p"]
    np.testing.assert_allclose(got.iloc[0], [*expect, np.nan])


def test_explicit_unit_translation_and_winsorization():
    result = translate("winsorize((close-open)/(high-low+1e-12),std=3)", FIELDS)
    assert result["tree"]["op"] == "cs_winsorize" and "epsilon_price" in result["notes"]
    assert '"unit": "price"' in json.dumps(result["tree"])
    assert translate("log(volume+1)", FIELDS)["notes"]["log_volume"]
    assert translate("log(open+1)", FIELDS)["status"] == "invalid"
    assert translate("close/(high-low+5)", FIELDS)["status"] == "invalid"
    with pytest.raises(ValueError):
        compile_formula(
            {"op": "delay", "args": [{"field": "close"}, {"literal": 5, "unit": "shares"}]}, FIELDS
        )


def test_derivation_on_split_and_gap(plain_dir):
    feed = split_feed()
    path = store.build(feed, plain_dir)
    fx = {
        "ret": "returns",
        "last": "delay(daily_vwap_proxy,1)",
        "m": "ts_mean(daily_vwap_proxy,2)",
        "r2": "ts_mean(returns,2)",
    }
    a, r = run(path, fx)
    assert r["formulas"]["r2"]["history"] == 2 and r["formulas"]["ret"]["tree"]["recipe_version"] == 1
    assert a["ret"].iloc[2, 0] == pytest.approx(0)
    assert a["last"].iloc[2, 0] == pytest.approx(50.0) and a["m"].iloc[2, 0] == pytest.approx(50.0)
    b, _ = run(path, fx, backend="qlib")
    for k, v in a.items():
        pd.testing.assert_frame_equal(v, b[k], atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError):
        run(path, {"bad": "returns"}, price_mode="source")
    with pytest.raises(ValueError):
        run(path, {"bad": {"field": "returns", "recipe_version": 2}})
    feed.bars.loc[feed.bars.date == feed.sessions[3], "trading"] = 0
    c, _ = run(store.build(feed, plain_dir), fx)
    assert c["ret"].iloc[3:5].isna().all().all()
    assert c["r2"].iloc[5].isna().all()
    pd.testing.assert_frame_equal(c["ret"].iloc[:3], a["ret"].iloc[:3])


def test_quarantine_and_no_lookahead():
    def frame(seq):
        return pd.DataFrame(
            {"A": seq}, index=pd.bdate_range("2024-01-01", periods=len(seq)), dtype=float
        )

    raw = {
        "close": frame([10, 11, 12]),
        "volume": frame([10, 10, 0]),
        "amount": frame([100, 150, 60]),
        "high": frame([11, 11, 12]),
        "low": frame([9, 9, 9]),
    }
    x, log = materialize(raw, frame([1, 1, 1]), RECIPES)
    np.testing.assert_allclose(x["daily_vwap_proxy"].iloc[:, 0], [10, np.nan, np.nan])
    assert log["daily_vwap_proxy"]["quarantined"] == 1
    y, _ = materialize({k: v.iloc[:2] for k, v in raw.items()}, frame([1, 1]), RECIPES)
    for k in RECIPES:
        pd.testing.assert_frame_equal(x[k].iloc[:2], y[k])


def test_published_stage_and_reset():
    x = pd.DataFrame({"s": [1.0, 2.0, 3.0, np.nan, 1.0, 2.0, 3.0]})
    parent = {"history": 19, "cache_key": "key1"}
    expr = {"avg": "ts_decay_linear(score,3)"}
    signals, meta = postprocess(x, parent, expr)
    assert signals["avg"].iloc[3:6].isna().all().all()
    assert meta["avg"]["history"] == 21
    assert (
        meta["avg"]["cache_key"]
        != postprocess(x, {**parent, "cache_key": "key2"}, expr)[1]["avg"]["cache_key"]
    )
    with pytest.raises(ValueError):
        postprocess(x, parent, {"future": "label"})


def test_published_cache_distinguishes_additional_pool_masks():
    x = pd.DataFrame({"s": [1.0, 2.0, 3.0]})
    parent = {"history": 0, "cache_key": "source"}

    def key(score):
        _, meta = postprocess(score, parent, {"avg": "ts_mean(score,2)"})
        return meta["avg"]["cache_key"]

    assert key(x.copy()) == key(x)
    assert key(x.where(x.ne(2))) != key(x)
    assert key(x.rename(columns={"s": "t"})) != key(x)
    assert key(x + 1) != key(x)


def test_intended_dialect_is_explicit(plain_dir):
    path = store.build(split_feed(), plain_dir)
    with pytest.raises(ValueError):
        run(path, {"p": "rank(close)"}, dialect="brain")
    translated, report = run(path, {"p": "rank(close)"}, dialect="brain", accept_local=True)
    control, _ = run(path, {"p": "cs_rank(close)"})
    pd.testing.assert_frame_equal(translated["p"], control["p"])
    assert report["translations"]["p"]["dialect"] == "brain_import@2"
