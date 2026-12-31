import numpy as np
import pandas as pd
import pytest

from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.dynamic import dynamic_evaluate
from factor_evolution.expression.engine import evaluate
from factor_evolution.expression.operators import BASE, extended
from factor_evolution.expression.registry import PRICE, RATIO

REGISTRY = BASE.extend(*extended.OPS)
FIELDS = {"r": "ratio", "p": "ratio", "close": "price", "volume": "shares"}


def plan(text):
    return compile_formula(text, FIELDS, REGISTRY)


def compute(text, r, p=None, **kwargs):
    panels = {"r": r}
    if p is not None:
        panels["p"] = p
    return evaluate({"a": plan(text)}, panels, **kwargs).signals["a"]


def test_contracts_and_history():
    assert len(extended.OPS) == 10
    beta = plan("ts_ols_slope(close,delay(volume,2),5)").root
    assert beta.history == 6 and beta.dimension == (1, -2)
    assert plan("ts_ols_resid(close,volume,5)").root.dimension == PRICE
    assert plan("ts_ols_resid(close,volume,2520)").root.history == 2519
    assert plan("ts_quantile(close,2,0.25)").root.dimension == PRICE
    assert plan("ts_arg_max(close,1)").root.dimension == RATIO
    assert plan("cs_scale(volume)").root.dimension == RATIO


@pytest.mark.parametrize(
    "text",
    [
        "signed_power(r,0)",
        "signed_power(close,2)",
        "power(r,volume)",
        "power(close,2)",
        "power(r,gt(r,0))",
        "ts_product(close,3)",
        "ts_arg_min(close,0)",
        "ts_quantile(close,3,1.01)",
        "ts_ols_slope(r,p,2)",
        "ts_ols_slope(r,p,3.5)",
        "ts_ols_resid(r,p,2521)",
        "ts_ols_resid(r,1,3)",
        "where(or3(gt(r,0),p),1,0)",
    ],
)
def test_invalid_contracts(text):
    with pytest.raises(ValueError):
        plan(text)


def test_powers_control_real_domain_and_missing_identity_cases():
    r = pd.DataFrame([[-4, -2, 0, 0, 0, 1, np.nan, 4, 1e300]])
    p = pd.DataFrame([[0.5, -3, -1, 0, 2, np.nan, 0, 0.5, 2]])
    np.testing.assert_allclose(
        compute("power(r,p)", r, p),
        [[np.nan, -0.125, np.nan, np.nan, 0, np.nan, np.nan, 2, np.nan]],
    )
    np.testing.assert_allclose(compute("power(r,-1)", r).iloc[0, :3], [-0.25, -0.5, np.nan])
    np.testing.assert_allclose(
        compute("signed_power(r,0.5)", r).iloc[0, :8], [-2, -np.sqrt(2), 0, 0, 0, 1, np.nan, 2]
    )


def test_three_valued_or_full_truth_table():
    r = pd.DataFrame([np.repeat([1.0, 0.0, np.nan], 3)])
    p = pd.DataFrame([np.tile([1.0, 0.0, np.nan], 3)])
    actual = compute("where(or3(gt(r,0),gt(p,0)),1,0)", r, p)
    np.testing.assert_allclose(actual, [[1, 1, 1, 1, 0, np.nan, 1, np.nan, np.nan]])


def test_extreme_ages_quantile_product_and_strict_gaps():
    r = pd.DataFrame({"b": [3, 1, 3, 2, np.nan, -2, 1, -2], "a": [1.0] * 8})
    np.testing.assert_allclose(
        compute("ts_arg_max(r,3)", r).b, [np.nan, np.nan, 0, 1, np.nan, np.nan, np.nan, 1]
    )
    np.testing.assert_allclose(
        compute("ts_arg_min(r,3)", r).b, [np.nan, np.nan, 1, 2, np.nan, np.nan, np.nan, 0]
    )
    assert compute("ts_arg_min(r,1)", r).a.eq(0).all()
    for q in (0, 0.25, 1):
        assert compute(f"ts_quantile(r,3,{q})", r).b.iloc[2] == pytest.approx(1 + min(4 * q, 2))
    np.testing.assert_allclose(
        compute("ts_product(r,3)", r).b, [np.nan, np.nan, 9, 6, np.nan, np.nan, np.nan, 4]
    )
    assert compute("ts_product(r,2)", r * 1e200).isna().all().all()
    assert compute("ts_product(r,9)", r).isna().all().all()


def test_scale_eligibility_zero_and_overflow():
    r = pd.DataFrame(
        [[1, -3, 400], [0, 0, 400], [1e308, -1e308, np.nan], [np.nan, 4, 400]], dtype=float
    )
    eligible = r.ne(400)
    actual = compute("cs_scale(r)", r, eligible=eligible)
    np.testing.assert_allclose(
        actual,
        [[0.25, -0.75, np.nan], [np.nan] * 3, [0.5, -0.5, np.nan], [np.nan, 1, np.nan]],
    )


def test_ols_stability_orientation_and_alignment():
    x = pd.DataFrame(
        {
            "offset": 1e12 + np.arange(4),
            "constant": [0.1] * 4,
            "tiny": np.arange(4) * 1e-180,
            "large": np.arange(4) * 1e180,
            "gap": [1, 2, np.nan, 4],
        }
    )
    y = 3 * x
    y["offset"] = 1e13 + np.array([1, 3, 6, 7])
    y["constant"] = np.arange(4)
    beta = compute("ts_ols_slope(r,p,3)", y, x)
    resid = compute("ts_ols_resid(r,p,3)", y, x)
    assert beta.iloc[:2].isna().all().all()
    np.testing.assert_allclose(beta.iloc[2], [2.5, np.nan, 3, 3, np.nan])
    np.testing.assert_allclose(resid.offset.iloc[2:], [1 / 6, -1 / 3])
    assert resid[["constant", "gap"]].isna().all().all()
    assert compute("ts_ols_slope(r,p,3)", y * 0, x).offset.iloc[2] == 0
    with pytest.raises(ValueError, match="axes"):
        compute("ts_ols_slope(r,p,3)", y, x.iloc[:, ::-1])


def test_dynamic_split_respects_signal_day_units():
    index = pd.bdate_range("2025-01-01", periods=3)
    raw = {
        "close": pd.DataFrame({"b": [98, 100, 50]}, index=index),
        "volume": pd.DataFrame({"b": [10, 11, 12]}, index=index),
    }
    factors = pd.DataFrame({"b": [1, 1, 2]}, index=index)
    plans = {
        "q": plan("ts_quantile(close,2,0.5)"),
        "beta": plan("ts_ols_slope(close,volume,3)"),
        "age": plan("ts_arg_max(close,3)"),
    }
    got = dynamic_evaluate(plans, raw, factors).signals
    np.testing.assert_allclose(got["q"].b, [np.nan, 99, 50])
    assert got["beta"].b.iloc[-1] == pytest.approx(0.5)
    assert got["age"].b.iloc[-1] == 0


def test_chunked_prefix_and_suspension():
    rng = np.random.default_rng(124)
    r = pd.DataFrame(rng.normal(size=(300, 120)))
    p = pd.DataFrame(rng.normal(size=r.shape))
    active = pd.DataFrame(True, index=r.index, columns=r.columns)
    active.iloc[208, 7] = False
    for text in (
        "ts_product(r,20)",
        "ts_arg_min(r,20)",
        "ts_quantile(r,20,0.3)",
        "ts_ols_slope(r,p,20)",
        "ts_ols_resid(r,p,20)",
    ):
        full = compute(text, r, p, active=active)
        early = compute(text, r.iloc[:241], p.iloc[:241], active=active.iloc[:241])
        pd.testing.assert_frame_equal(early, full.iloc[:241])
        assert full.iloc[208:228, 7].isna().all() and np.isfinite(full.iloc[228, 7])
    x, y = p.iloc[-20:, 7].to_numpy(), r.iloc[-20:, 7].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    assert full.iloc[-1, 7] == pytest.approx(y[-1] - (slope * x[-1] + intercept))
