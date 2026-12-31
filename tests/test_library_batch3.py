"""Offline invariants for seed selection and conditional evidence."""

import sqlite3
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from factor_evolution.evaluation.incremental import Account, compare, edit, holm, mix
from factor_evolution.library import Library, seed_task
from factor_evolution.library.batch3 import load_records, save_records
from factor_evolution.library.models import recipe_spec
from factor_evolution.library.population import LANES, OLD, choose, stats
from factor_evolution.library.race import shortlist, winner
from factor_evolution.library.similarity import (
    conflict,
    daily_pairs,
    diversity,
    overlap,
    shape,
    summarize,
)
from factor_evolution.library.study import window


def test_identity_and_recipe_contract():
    task = seed_task()
    assert task.id == "4b334677913e20cc33871445c064ca480e1acc56177881dbdd801a51bd9644ae"
    spec = replace(task, fields={**task.fields, "returns": recipe_spec("returns")})
    assert spec.compile("cs_rank(returns)").root.history == 1
    assert spec.compile("cs_rank(close)").root.digest == task.compile("cs_rank(close)").root.digest
    for invalid in ["ratio", {**recipe_spec("returns"), "version": 2}]:
        with pytest.raises(ValueError):
            replace(task, fields={**task.fields, "returns": invalid})
    with pytest.raises(ValueError):
        replace(spec, prices="raw")
    with pytest.raises(ValueError):
        replace(spec, fields={**spec.fields, "close": "money"})


def test_shape_ignores_parameters_but_preserves_structure():
    task = seed_task()
    a, b = [task.compile(f"delta_cap(cs_rank(close),{v})").root for v in (0.02, 0.05)]
    assert a.digest != b.digest and shape(a.tree()) == shape(b.tree())
    assert shape(a.tree()) != shape(task.compile("cs_rank(close)").root.tree())


def test_semantic_duplicate_and_weak_support():
    x = pd.DataFrame(np.tile(np.arange(205), (120, 1)), index=pd.date_range("2022", periods=120))
    pairs = daily_pairs({"x": x, "y": -x, "z": x * 0}, x.notna())
    info = summarize(pairs, x.index)
    assert info["x", "y"]["opposite"] == 1
    assert conflict(info["x", "y"]) and info["x", "y"]["rho"] == pytest.approx(-1)
    assert info["x", "z"]["unknown"] and info["x", "z"]["abs"] is None
    assert summarize(pairs, x.index[:-1])["x", "y"]["unknown"]
    assert diversity(["x", "y"], info)["dimension"] == pytest.approx(1)
    with pytest.raises(ValueError):
        daily_pairs({"x": x.iloc[1:]}, x.notna())


def test_overlap_empty_and_partial():
    same, opp = overlap([[0, 0], [0.5, -0.5]], [[1, 0], [0.25, -0.75]])
    assert np.isnan(same[0]) and same[1] == 0.75 and opp[1] == 0


def test_determinism_and_empty_slots():
    names = sorted(set(OLD).union(*LANES))
    metrics = {
        k: {"ok": True, "ic": i / 100, "gain": None, "turnover": 0.5} for i, k in enumerate(names)
    }
    pairs = {
        k: {"rho": 0.01, "abs": 0.02, "same": 0.2, "opposite": 0.2, "unknown": None}
        for k in combinations(names, 2)
    }
    ids = {k: k for k in names}
    d = choose(metrics, pairs, ids)
    assert d == choose(metrics, pairs, ids)
    assert d["fallback"] and d["feasible"] == 450
    assert d["policies"]["S3"]["members"] == d["policies"]["S4"]["members"]
    for v in metrics.values():
        v["ok"] = False
    assert choose(metrics, pairs, ids)["policies"]["S4"]["empty"] == 6


def test_proxy_gate():
    df = pd.DataFrame(
        {"n": 230, "pool": 240, "distinct": 120, "ic": 0.02, "gain": 0.01, "turn": -0.2},
        index=pd.date_range("2023-01-01", periods=240),
    )
    assert stats(df)["ok"] and stats(df)["gain"] == pytest.approx(0.01)
    assert stats(df.iloc[:60])["gain"] is None
    assert not stats(df.assign(distinct=99))["ok"]


@pytest.mark.parametrize(
    "op,key,other,expected",
    [
        ("add", "c", None, 0.50),
        ("replace", "b", "c", 0.55),
        ("remove", "b", None, 0.2),
        ("interaction", "c", None, 0.36),
    ],
)
def test_contrasts(op, key, other, expected):
    s = {k: pd.DataFrame([[x]]) for k, x in zip("abc", [0.2, 0.6, 0.9], strict=True)}
    old, new = edit(s, {"a": 0.5, "b": 0.5}, op, key, other)
    assert old.iat[0, 0] == pytest.approx(0.4)
    assert new.iat[0, 0] == pytest.approx(expected)
    assert mix(old, new * np.nan).equals(old)
    assert mix(old, new * np.nan, 0.35, True).equals(old)


def test_paired_and_cost():
    days = pd.date_range("2024", periods=150)
    x = pd.DataFrame(
        {
            "entry": days + pd.Timedelta(days=1),
            "valuation": days + pd.Timedelta(days=2),
            "gross_bp": 2.0,
            "traded": 0.2,
            "net_bp": 1.0,
            "blocked_buy": 0,
            "blocked_sell": 0,
        },
        index=days,
    )
    y = x.assign(gross_bp=3.0, traded=0.6, net_bp=0.0)

    def wrap(df, ctx="x"):
        return Account(df, None, [], [], ctx)

    r = compare(wrap(x), wrap(y))
    assert r["net"] == -1 and r["gross"] == 1 and r["cost"] == pytest.approx(2)
    assert r["break_even_bp"] == pytest.approx(2.5)
    assert r["fee_sensitivity"]["10"] == pytest.approx(-3)
    for other in (
        wrap(y.iloc[1:]),
        wrap(y, "wrong"),
        wrap(y.assign(entry=days)),
        wrap(y.assign(net_bp=1)),
    ):
        with pytest.raises(ValueError):
            compare(wrap(x), other)
    a, b = {"p": 0.05}, {"p": 0.02}
    holm([a, b])
    assert b["holm"] == 0.04 and a["holm"] == 0.05


def test_purged_selection_and_no_admission():
    days = pd.bdate_range("2022-01-01", "2025-12-31")
    t, end = window(days, "2024-01-01", "2024-06-30")
    assert days[t - 3 + 2] < days[t] and days[end - 1 + 2] <= pd.Timestamp("2024-06-30")
    assert shortlist([(3, "x", 1), (2, "x", 3), (1, "z", 10)]) == [("x", 1), ("z", 10)]
    assert winner([{"net": -1}, {"net": 0}]) is None
    assert shortlist([(10, "cap02", 1), (1, "x", 10)]) == [("x", 10)]


def test_evidence_idempotence_and_isolation(plain_dir):
    path = plain_dir / "test.sqlite"
    task = seed_task()
    with Library(path, task) as lib:
        evidence = {"near": {"x": {"rho": 0.83}}}
        assert save_records(lib, "uid", {}, evidence)
        assert not save_records(lib, "uid", {}, evidence)
        assert load_records(lib, "uid") == evidence
        with pytest.raises(ValueError):
            save_records(lib, "uid", {"new": 1}, evidence)
        with pytest.raises(sqlite3.IntegrityError):
            lib.db.execute("DELETE FROM evidence")
    with Library(path, replace(task, cost_bp=10)) as other, pytest.raises(KeyError):
        load_records(other, "uid")
