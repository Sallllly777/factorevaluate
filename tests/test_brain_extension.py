"""BRAIN dialect revisions and the audited local Alpha158 parameter forms."""

import pytest

from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.dialects.brain import convert_batch, translate
from factor_evolution.expression.operators import PROFILES

FIELDS = {"close": "price", "open": "price", "volume": "shares", "returns": "ratio"}


def test_dialect_follows_operator_availability():
    old = PROFILES["1.1"]
    old_rank = translate("rank(close)", FIELDS, old)
    new_rank = translate("rank(close)", FIELDS)
    assert old_rank["dialect"] == "brain_import@1"
    assert new_rank["dialect"] == "brain_import@2"
    assert old_rank["tree"] == new_rank["tree"]
    assert old_rank["formula_id"] == new_rank["formula_id"]
    for text in ("ts_step()", "power(returns,2)", "trade_when(close>open,returns,-1)"):
        assert translate(text, FIELDS, old)["status"] == "unsupported"
    middle = PROFILES["1.2"]
    assert translate("ts_step(1)", FIELDS, middle)["status"] == "unsupported"
    assert translate("ts_decay_exp_window(returns,5,0.8)", FIELDS, middle)["tree"]["op"] == (
        "ts_decay_exp"
    )


@pytest.mark.parametrize(
    "source,local",
    [
        ("ts_decay_exp_window(returns,5,factor=0.8)", "ts_decay_exp(returns,5,0.8)"),
        ("signed_power(returns,2)", "signed_power(returns,2)"),
        ("power(rank(open),rank(close))", "power(cs_rank(open),cs_rank(close))"),
        ("scale(close)", "cs_scale(close)"),
        ("ts_product(returns,3)", "ts_product(returns,3)"),
        ("ts_arg_max(close,3)", "ts_arg_max(close,3)"),
        ("ts_arg_min(close,3)", "ts_arg_min(close,3)"),
        ("ts_step()", "ts_step(close)"),
        ("power(ts_corr(close,ts_step(1),5),2)", "power(ts_corr(close,ts_step(close),5),2)"),
        ("ts_percentage(close,5,percentage=0.8)/close", "ts_quantile(close,5,0.8)/close"),
        (
            "ts_regression(close,ts_step(1),5,lag=0,rettype=2)/close",
            "ts_ols_slope(close,ts_step(close),5)/close",
        ),
        (
            "ts_regression(close,ts_step(1),5,lag=0,rettype=0)/close",
            "ts_ols_resid(close,ts_step(close),5)/close",
        ),
        ("or(close>open,is_nan(returns))", "where(or3(gt(close,open),is_nan(returns)),1,0)"),
        (
            "if_else(or(close>open,is_nan(returns)),returns,0)",
            "where(or3(gt(close,open),is_nan(returns)),returns,0)",
        ),
        (
            "r=rank(close); trade_when(volume>ts_mean(volume,20),r,-1)",
            "trade_when(gt(volume,ts_mean(volume,20)),cs_rank(close),-1)",
        ),
        (
            "trade_when(or(close>open,returns>0),returns,open>close)",
            "trade_when(or3(gt(close,open),gt(returns,0)),returns,gt(open,close))",
        ),
    ],
)
def test_new_forms_require_explicit_review(source, local):
    result = translate(source, FIELDS)
    assert result["status"] == "local_semantics", result
    assert result["notes"] and result["source"] == source
    plan = compile_formula(local, FIELDS)
    assert result["tree"] == plan.root.tree()
    assert result["history"] == plan.root.history
    assert result["formula_id"] == plan.root.digest
    with pytest.raises(ValueError, match="Review"):
        convert_batch({"x": source}, FIELDS)
    trees, _ = convert_batch({"x": source}, FIELDS, accept_local=True)
    assert trees["x"] == result["tree"]


@pytest.mark.parametrize(
    "text",
    [
        "ts_step(2)",
        "ts_step(close)",
        "ts_step(1,1)",
        "ts_regression(close,open,5)",
        "ts_regression(close,open,5,0,2)",
        "ts_regression(close,open,5,lag=1,rettype=2)",
        "ts_regression(close,open,5,lag=0,rettype=1)",
        "ts_regression(close,open,5,lag=0,rettype=close)",
        "ts_regression(close,open,5,lag=0,lag=0)",
        "ts_regression(close,open,5,lag=0,rettype=0,rettype=2)",
        "ts_regression(close,open,2,lag=0,rettype=2)",
        "ts_percentage(close,5,percentage=1.2)",
        "ts_percentage(close,5,p=0.2)",
        "ts_decay_exp_window(close,5)",
        "ts_decay_exp_window(close,5,factor=0)",
        "ts_decay_exp_window(close,5,alpha=0.8)",
        "ts_ema(returns,5)",
        "hump(returns,0.01)",
        "delta_cap(returns,0.01)",
        "ts_quantile(close,5,0.2)",
        "signed_power(close,2)",
        "power(close,2)",
        "trade_when(close>open,close,-1)",
        "trade_when(close>open,returns,-2)",
        "trade_when(-1,returns,-1)",
        "rank(trade_when(close>open,returns,-1))",
        "x=trade_when(close>open,returns,-1); returns",
        "ts_step=returns;ts_step",
    ],
)
def test_no_silent_defaults_or_local_aliases(text):
    result = translate(text, FIELDS)
    assert result["status"] in {"invalid", "unsupported"}, result
    assert "tree" not in result


def test_implicit_calendar_input_and_unknown_adv_are_tracked():
    assert translate("ts_step()", FIELDS)["fields"] == ["close"]
    assert translate("ts_step(1)", {})["missing"] == ["close"]
    pending = translate("trade_when(volume>adv20,rank(close),-1)", FIELDS)
    assert pending["status"] == "missing_data" and pending["missing"] == ["adv20"]
    assert "tree" not in pending
