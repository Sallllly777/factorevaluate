"""Exercise the public formula path, publication boundary and validated restart."""

import json

import numpy as np
import pandas as pd
import pytest
from test_qfq import split_feed

from factor_evolution.data import store
from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.engine import evaluate
from factor_evolution.expression.operators import PROFILES
from factor_evolution.expression.published import postprocess
from factor_evolution.expression.state import advance_state
from factor_evolution.runner import run

FIELDS = {"price": "price", "x": "ratio", "update": "flag"}


@pytest.mark.parametrize(
    "bad",
    [
        "ts_ema(price,3)",
        "delta_cap(price,1)",
        "trade_when(update,price,-1)",
        "delta_cap(x,0)",
        "ts_decay_exp(x,3,0)",
        "ts_decay_exp(x,2,1.01)",
        "ts_mean(delta_cap(x,1),2)",
        "trade_when(update,ts_ema(x,3),-1)",
        "trade_when(update,x,-2)",
        "trade_when(-1,x,update)",
        "trade_when(update,x,1)",
        "ts_ema(x,0)",
        "ts_decay_exp(x,3,x)",
        "ts_ols_slope(price,x,2)",
    ],
)
def test_reject_invalid_state_or_parameters(bad):
    with pytest.raises(ValueError):
        compile_formula(bad, FIELDS)


def test_version_gates():
    for version, formula in [("1.1", "trade_when(update,x,-1)"), ("1.2", "ts_ema(x,3)")]:
        with pytest.raises(ValueError):
            compile_formula(formula, FIELDS, PROFILES[version])
        compiled = compile_formula(formula, FIELDS)
        assert compiled.stateful
        assert compile_formula(compiled.root.tree(), FIELDS).root.digest == compiled.root.digest


def test_calendar_uses_global_position_and_exponential_has_finite_support():
    x = pd.DataFrame({"s": [1.0, 2.0, 3.0, np.nan, 6.0, 7.0, 8.0]})
    p = {
        k: compile_formula(v, FIELDS)
        for k, v in {
            "count": "ts_step(x)",
            "exp": "ts_decay_exp(x,3,0.5)",
            "avg": "ts_decay_exp(x,3,1)",
        }.items()
    }
    full = evaluate(p, {"x": x}).signals
    part = evaluate(p, {"x": x.iloc[4:]}, calendar=x.index).signals
    np.testing.assert_allclose(full["exp"].s, [np.nan, np.nan, 17 / 7, np.nan, np.nan, np.nan, 52 / 7])
    assert full["avg"].s.iloc[-1] == 7
    np.testing.assert_allclose(part["count"].s, [5, 6, 7])
    with pytest.raises(ValueError):
        evaluate(p, {"x": x}, calendar=x.index[1:])


def test_reentry_and_halt_are_distinct_in_published_paths():
    x = pd.DataFrame({"s": [0.4, 0.7, 0.7, 0.8, 0.8, 0.9]})
    active = x.notna()
    active.iloc[1] = False
    pool = x.notna()
    pool.iloc[3] = False
    update = x.copy()
    update.s = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    formulas = {
        "a": "trade_when(trigger,score,-1)",
        "b": "delta_cap(score,0.1)",
        "c": "ts_ema(score,2)",
    }
    parent = {"cache_key": "A", "history": 3}
    actual, meta = postprocess(x, parent, formulas, active=active, member=pool, trigger=update)
    np.testing.assert_allclose(actual["a"].s, [0.4, np.nan, 0.4, np.nan, np.nan, 0.9])
    np.testing.assert_allclose(actual["b"].s, [0.4, np.nan, 0.5, np.nan, 0.8, 0.9])
    np.testing.assert_allclose(actual["c"].s, [np.nan] * 5 + [0.8 / 3 + 0.9 * 2 / 3])
    assert meta["a"]["diagnostics"]["reset"] == 1
    assert meta["a"]["diagnostics"]["paused"] == 1
    assert meta["a"]["history"] == 3 and meta["c"]["history"] == 4
    with pytest.raises(ValueError):
        postprocess(x, parent, formulas, trigger=update)
    with pytest.raises(ValueError):
        postprocess(
            x, {**parent, "dimension": [1, -1]}, formulas, active=active, member=pool, trigger=update
        )
    with pytest.raises(ValueError):
        postprocess(x, parent, formulas, active=active, member=pool, trigger=x)
    _, changed = postprocess(x, parent, formulas, active=active, member=x.notna(), trigger=update)
    assert changed["a"]["cache_key"] != meta["a"]["cache_key"]


def test_checkpoint_rejects_revisions_to_any_prefix_inputs():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 2.0, 1.0]})
    active = x.notna()
    p = compile_formula("delta_cap(x,0.1)", FIELDS)
    first, _, saved = advance_state(p, [x.iloc[:2]], active.iloc[:2], active.iloc[:2], context="sample")

    def restore(score=x, mask=active, plan=p, identity="sample", point=saved):
        return advance_state(plan, [score], mask, active, context=identity, initial=point)[0]

    tail = restore(point=json.loads(json.dumps(saved, allow_nan=False)))
    full = advance_state(p, [x], active, active, context="sample")[0]
    pd.testing.assert_frame_equal(pd.concat([first, tail]), full, check_exact=True)
    changed = x.copy()
    changed.iloc[0, 0] = 0.0
    with pytest.raises(ValueError):
        restore(changed)
    with pytest.raises(ValueError):
        restore(mask=x.gt(0))
    with pytest.raises(ValueError):
        restore(identity="other")
    with pytest.raises(ValueError):
        restore(plan=compile_formula("delta_cap(x,0.2)", FIELDS))
    with pytest.raises(ValueError):
        restore(point={**saved, "state": {}})
    with pytest.raises(ValueError):
        restore(score=x[["b", "a"]])
    changed = x.copy()
    changed.iloc[-1, 0] = -3.0
    assert restore(changed).iloc[0, 0] == pytest.approx(1.0)


def test_dynamic_anchor_state_on_slow_parents_and_calendar(plain_dir):
    path = store.build(split_feed(), plain_dir)
    # On a split day the prior published rank differs from today's reanchored historical rank.
    parent = "cs_rank(ts_mean(close,2))"
    expr = {
        "p": parent,
        "ema": f"ts_ema({parent},2)",
        "a": f"delta_cap({parent},0.1)",
        "when": f"trade_when(gt(volume,0),{parent},-1)",
        "slope": "ts_ols_slope(close,ts_step(close),3)",
        "step": "ts_mean(close,2)*ts_step(close)",
    }
    out, report = run(path, expr)
    replay = out["p"].ewm(span=2, adjust=False, min_periods=2).mean()
    np.testing.assert_allclose(out["ema"], replay, atol=1e-14)
    assert out["ema"].iloc[2, 0] == pytest.approx(2 / 3)
    assert out["a"].iloc[2, 0] == pytest.approx(0.9)
    pd.testing.assert_frame_equal(out["when"], out["p"], check_exact=True)
    assert out["step"].iloc[-1, 1] == 455
    assert out["slope"].iloc[2, 0] == pytest.approx(0.5)
    assert report["formulas"]["ema"]["full_history"]
    assert report["formulas"]["ema"]["stage"] == "published_state@1"
    brain = {"a": "trade_when(volume > 0,rank(ts_mean(close,2)),-1)"}
    other, _ = run(path, brain, dialect="brain", accept_local=True)
    pd.testing.assert_frame_equal(other["a"], out["when"], check_exact=True)
