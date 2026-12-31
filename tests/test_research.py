import json

import numpy as np
import pandas as pd
import pytest

from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.engine import evaluate
from factor_evolution.expression.operators import V13
from factor_evolution.expression.research import TYPES, asof, load_companion, validate

FIELDS = {**TYPES, "s": "ratio", "close": "price"}
JOINT = "cs_regression_neut(s,industry,log_size,beta60,vol20,log_amount20)"


def calc(expr, panels, mask=None):
    plan = compile_formula(expr, FIELDS)
    return evaluate({"p": plan}, panels, eligible=mask).signals["p"]


def test_joint_matches_full_dummy_regression_and_fails_closed():
    rng = np.random.default_rng(347)
    names = ["s", "log_size", "beta60", "vol20", "log_amount20"]
    x = rng.normal(size=(18, 5))
    data = {k: pd.DataFrame([v]) for k, v in zip(names, x.T, strict=True)}
    data["industry"] = pd.DataFrame([list("aaaaaaaabbbbbbbbcc")])
    x[1, 1] = np.nan
    data["log_size"].iloc[0, 1] = np.nan
    valid = np.isfinite(x[:, 1]) & (np.arange(18) < 16)
    mat = np.column_stack([np.arange(18) < 8, np.arange(18) >= 8, x[:, 1:]])[valid]
    y = x[valid, 0]
    expected = y - mat @ np.linalg.lstsq(mat, y, rcond=None)[0]
    actual = calc(JOINT, data).iloc[0]
    np.testing.assert_allclose(actual[valid], expected, atol=1e-12)
    assert actual[~valid].isna().all()
    for bad in [data["beta60"], data["beta60"] * 0 + 1]:
        assert calc(JOINT, dict(data, vol20=bad)).isna().all().all()
    with pytest.raises(ValueError):
        compile_formula(JOINT, FIELDS, V13)


def test_group_mask_and_ties():
    s = pd.DataFrame([[1, 1, 4, 100, 8, 8, 8, 12, 13]])
    m = s.ne(100)
    inputs = {"s": s, "industry": pd.DataFrame([list("aaaabbbcc")])}
    for op, result in [
        ("rank", [0.5, 0.5, 1]),
        ("neutralize", [-1, -1, 2]),
        ("zscore", [-1 / np.sqrt(2), -1 / np.sqrt(2), np.sqrt(2)]),
    ]:
        row = calc("group_" + op + "(s,industry)", inputs, m).iloc[0]
        np.testing.assert_allclose(row.iloc[:3], result)
        assert row.iloc[[3, 7, 8]].isna().all()
        if op == "zscore":
            assert row.iloc[4:7].isna().all()


@pytest.mark.parametrize(
    "expr",
    [
        "industry",
        "vec_avg(s)",
        "vec_count(industry)",
        "pit_value(close,5)",
        "holder_ratios + s",
        "group_rank(s,s)",
        "cs_resid(s,close)",
        "cs_rank(total_assets_cny)",
    ],
)
def test_types(expr):
    with pytest.raises(ValueError):
        compile_formula(expr, FIELDS)


def obs(**changes):
    return dict(
        {
            "symbol": "A",
            "period": "2023-12-31",
            "published": "2024-04-05",
            "field": "total_assets_cny",
            "version": "original",
            "value": "7",
            "unit": "CNY",
            "source": "test",
        },
        **changes,
    )


def test_pit_publication_restatement_age_and_missing():
    ledger = pd.DataFrame(
        [
            obs(),
            obs(published="2024-04-08", period="2024-03-31", value="8"),
            obs(published="2024-04-09", version="revision", value="9"),
        ]
    )
    days = pd.bdate_range("2024-04-05", periods=6)
    f = "total_assets_cny"
    x = asof(ledger, f, days, ["A", "B"])
    assert pd.isna(x.A.iloc[0]) and x.B.isna().all()
    assert x.A.tolist()[1:4] == [(7, 3), (8, 1), (8, 2)]
    assert asof(ledger, f, days, ["A"], period="2023-12-31").A.iloc[3] == (9, 1)
    got = calc("pit_value(total_assets_cny,3)", {f: x})
    np.testing.assert_allclose(got.A, [np.nan, 7, 8, 8, 8, np.nan])


@pytest.mark.parametrize(
    "bad",
    [
        {"source": " "},
        {"unit": "USD"},
        {"value": "inf"},
        {"published": "2023-12-01"},
        {"field": "holder_ratios", "unit": "ratio", "value": "[0.2]"},
        {"field": "filing_flags", "unit": "ratio", "value": "[0.5]"},
    ],
)
def test_bad_ledger(bad):
    with pytest.raises(ValueError):
        validate(pd.DataFrame([obs(**bad)]))
    with pytest.raises(ValueError):
        validate(pd.DataFrame([obs(), obs()]))


def test_events_and_vectors():
    days = pd.bdate_range("2024-04-05", periods=3)
    f = "filing_flags"
    x = asof(pd.DataFrame([obs(field=f, unit="ratio", value="[1,0,1]")]), f, days, ["A"])
    assert x.A.notna().tolist() == [False, True, False]
    for op, want in {
        "sum": 2,
        "avg": 2 / 3,
        "count": 3,
        "max": 1,
        "min": 0,
        "std_dev": np.sqrt(2) / 3,
    }.items():
        got = calc("vec_" + op + "(filing_flags)", {f: x})
        np.testing.assert_allclose(got.A, [np.nan, want, np.nan])
    row = pd.DataFrame([[None, (), (np.nan,), (0.0,)]])
    np.testing.assert_allclose(
        calc("vec_count(holder_ratios)", {"holder_ratios": row}).iloc[0], [np.nan, 0, np.nan, 1]
    )


def test_manifest_is_bound_to_snapshot_and_hash(plain_dir):
    tmp_path = plain_dir
    meta = {"format": "research@1", "snapshot": "x", "files": {"filings.csv": "old"}}
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    (tmp_path / "filings.csv").write_text("changed")
    for sid, msg in [("y", "mismatch"), ("x", "changed")]:
        with pytest.raises(ValueError, match=msg):
            load_companion(tmp_path, sid, ["holder_ratios"], pd.DataFrame())
