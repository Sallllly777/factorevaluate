import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_qfq import split_feed

from factor_evolution.data import store
from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.contracts import metadata
from factor_evolution.expression.engine import evaluate
from factor_evolution.expression.operators import BASE, DEFAULT, PROFILES
from factor_evolution.expression.registry import Operator
from factor_evolution.runner import run

FIELDS = {"close": "price", "volume": "shares", "r": "ratio"}
FORMULAS = {
    "a": "abs(r)",
    "s": "sign(r)",
    "lo": "log(r)",
    "hi": "maximum(r,0)",
    "low": "minimum(1,r)",
    "missing": "where(is_nan(r),1,0)",
    "min": "ts_min(r,3)",
    "max": "ts_max(r,3)",
    "corr": "ts_corr(r,volume,3)",
    "cov": "ts_covariance(r,volume,3)",
    "z": "ts_zscore(r,3)",
    "cz": "cs_zscore(r)",
    "win": "cs_winsorize(r,1)",
    "w": "ts_decay_linear(r,3)",
}


def compute(x, y=None, eligible=None, active=None):
    plans = {k: compile_formula(v, FIELDS) for k, v in FORMULAS.items()}
    return evaluate(
        plans, {"r": x, "volume": x if y is None else y}, active=active, eligible=eligible
    ).signals


def test_profile_and_contracts():
    root = Path(__file__).resolve().parents[1]
    assert {k: len(v.entries) for k, v in PROFILES.items()} == {
        "m1": 15,
        "1.1": 29,
        "1.2": 32,
        "1.3": 44,
        "1.4": 57,
    }
    assert PROFILES["1.4"] is DEFAULT
    with pytest.raises(ValueError):
        compile_formula("sign(close)", FIELDS, BASE)
    assert compile_formula("ts_covariance(delta(close,2),volume,3)", FIELDS).root.dimension == (1, 0)
    assert compile_formula("ts_corr(close,delay(volume,2),5)", FIELDS).root.history == 6
    assert any(h.endswith(".moments") for h in metadata(DEFAULT.resolve("cs_zscore"))["dependencies"])
    mod = runpy.run_path(str(root / "tools/lock_operators.py"))
    assert mod["meta_contracts"]() == json.loads(mod["META"].read_bytes())


@pytest.mark.parametrize(
    "bad",
    [
        "log(close)",
        "ts_corr(close,volume,1)",
        "ts_covariance(close,2,3)",
        "ts_zscore(close,1)",
        "ts_decay_linear(close,0)",
        "cs_winsorize(close,-1)",
        "cs_winsorize(close,close)",
        "maximum(volume,close)",
        "minimum(close,1)",
        "sign(2)",
        "where(r,close,close)",
        "ts_min(close,1.5)",
    ],
)
def test_bad(bad):
    with pytest.raises(ValueError):
        compile_formula(bad, FIELDS)


def test_arithmetic_decay_and_gaps():
    x = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan, -1.0, 0.0, 1.0]})
    got = compute(x)
    assert got["w"].iloc[2, 0] == pytest.approx(14 / 6)
    assert got["w"].iloc[3:6].isna().all().all()
    assert got["min"].iloc[-1, 0] == -1 and got["max"].iloc[-1, 0] == 1
    assert got["z"].iloc[2, 0] == 1
    for key in ("hi", "low", "a", "s", "lo"):
        assert pd.isna(got[key].iloc[3, 0])
    assert got["a"].iloc[4, 0] == 1 and got["s"].iloc[4, 0] == -1
    assert got["lo"].iloc[3:6].isna().all().all() and got["lo"].iloc[1, 0] == pytest.approx(np.log(2))
    assert got["hi"].iloc[4, 0] == 0 and got["low"].iloc[2, 0] == 1
    assert got["missing"].sum().sum() == 1
    assert pd.isna(compute(x, active=x.notna())["missing"].iloc[3, 0])


def test_stable_pairwise_and_constant_windows():
    x = pd.DataFrame(
        [[1.0, 1e12 + 1, 0.1], [2.0, 1e12 + 2, 0.1], [3.0, 1e12 + 3, 0.1], [5.0, np.nan, 0.1]]
    )
    y = pd.DataFrame([[1.0, 2.0, 2.0], [3.0, 1.0, 2.0], [5.0, 0.0, 3.0], [8.0, -5.0, 4.0]])
    g = compute(x, y)
    np.testing.assert_allclose(g["corr"].iloc[2], [1, -1, np.nan], atol=1e-12)
    np.testing.assert_allclose(g["cov"].iloc[2], [2, -1, 0])
    assert pd.isna(g["z"].iloc[2, 2])
    assert pd.isna(g["corr"].iloc[-1, 1]) and pd.isna(g["cov"].iloc[-1, 1])


def test_cross_section_mask_and_prefix():
    x = pd.DataFrame([[1, 2, 4, 300], [1, 1, 1, 20], [1, 3, np.nan, 4], [2, 3, 4, 5]], dtype=float)
    eligible = pd.DataFrame(True, index=x.index, columns=x.columns)
    eligible.iloc[:3, 3] = False
    full = compute(x, eligible=eligible)
    np.testing.assert_allclose(
        full["cz"].iloc[0, :3], (np.array([1, 2, 4]) - 7 / 3) / np.std([1, 2, 4])
    )
    assert full["cz"].iloc[1].isna().all()
    assert full["win"].iloc[0, 2] == pytest.approx(7 / 3 + np.std([1, 2, 4]))
    assert full["win"].iloc[1, :3].eq(1).all()
    early = compute(x.iloc[:3], eligible=eligible.iloc[:3])
    for k, v in full.items():
        pd.testing.assert_frame_equal(early[k], v.iloc[:3], check_exact=True)
    assert full["min"].iloc[-1, 3] == 4
    n = compile_formula("ts_mean(cs_zscore(r),2)", FIELDS)
    result = evaluate({"z": n}, {"r": x}, eligible=eligible)
    assert pd.isna(result.signals["z"].iloc[-1, 3])


def test_new_backend_and_dynamic_split(plain_dir):
    feed = split_feed()
    p = store.build(feed, plain_dir)
    expr = {
        "d": "ts_decay_linear(close,3)",
        "corr": "ts_corr(close,volume,3)",
        "max": "ts_max(close,3)",
        "win": "cs_winsorize(close,1)",
    }
    a, rep = run(p, expr)
    b, alt = run(p, expr, "qlib")
    assert a["d"].iloc[2, 0] == pytest.approx((49 + 100 + 150) / 6)
    assert a["max"].iloc[2, 0] == 50
    assert alt["native_nodes"] == 0
    reasons = {v["operator"]: v["reason"] for v in alt["reference_window_reasons"].values()}
    assert reasons["ts_corr"] == "paired_window"
    assert reasons["ts_decay_linear"] == "no_native_mapping"
    for k, v in a.items():
        pd.testing.assert_frame_equal(v, b[k])
        assert rep["formulas"][k]["cache_key"] != alt["formulas"][k]["cache_key"]
    feed.bars.loc[feed.bars.date == feed.sessions[-1], "preclose"] = 21
    later, _ = run(store.build(feed, plain_dir), expr)
    for k, v in a.items():
        pd.testing.assert_frame_equal(v.iloc[:-1], later[k].iloc[:-1])


def test_labels_require_group_contract_and_retain_missing():
    fields = {**FIELDS, "sector": "group"}
    op = Operator(
        "known_group", 1, ("panel", "group"), lambda x, g: x.where(g.notna()), scope="cross_section"
    )
    registry = DEFAULT.extend(op)
    for bad in ("sector", "sector + r", "cs_rank(sector)", "known_group(r,r)", "sign(sector)"):
        with pytest.raises(ValueError):
            compile_formula(bad, fields, registry)
    plan = compile_formula("known_group(r,sector)", fields, registry)
    x = pd.DataFrame([[1.0, 2.0, 3.0]])
    groups = pd.DataFrame([["bank", None, "transport"]])
    result = evaluate({"s": plan}, {"r": x, "sector": groups}, eligible=x.lt(3))
    np.testing.assert_allclose(result.signals["s"].iloc[0], [1, np.nan, np.nan])


def test_custom_cross_section_masks_every_panel():
    def aggregate(a, b):
        return a.add(b.mean(axis=1), axis=0)

    custom = Operator("aggregate", 1, ("panel", "panel"), aggregate, scope="cross_section")
    plan = compile_formula("aggregate(r,r)", FIELDS, DEFAULT.extend(custom))
    r = pd.DataFrame([[1.0, 3.0, 1000.0]])
    x = evaluate({"a": plan}, {"r": r}, eligible=r.lt(100)).signals["a"]
    np.testing.assert_allclose(x.iloc[0], [3, 5, np.nan])
    with pytest.raises(ValueError):
        DEFAULT.extend(
            Operator("native", 1, ("panel", "panel", "pair_window"), aggregate, native="Mean")
        )
