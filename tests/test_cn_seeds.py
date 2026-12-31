"""Selection, budget, date and comparator checks for the CN36 replay."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_evolution.library.cn_compare import paired
from factor_evolution.library.cn_seed import (
    PLAN,
    build_choices,
    check_plan,
    daily_similarity,
    pick,
    splits,
)
from factor_evolution.library.cn_walk import shortlist_fold
from factor_evolution.library.hs300 import read
from factor_evolution.library.race import winner


def trial_inputs():
    keys = list("abcdefg")
    cfg = {"lanes": {x: [x] for x in keys[:6]}}
    cfg["lanes"]["a"].append("g")
    ids = {k: k for k in keys}
    rows = {k: {"ok": True, "gain": 0.0, "turnover": 0.0} for k in keys}
    rows["g"]["gain"] = 0.01
    edges = {
        ab: {"exact": False, "unknown": None, "same": 0.1, "opposite": 0.1, "abs": 0.2}
        for ab in combinations(keys, 2)
    }
    edges["b", "g"]["abs"] = 0.35
    return keys, rows, edges, ids, cfg


def test_ceiling_and_gain():
    args = trial_inputs()
    assert pick(*args)["members"] == list("abcdef")
    assert pick(*args, limit=0.36)["members"] == list("gbcdef")
    with pytest.raises(ValueError, match="fixed limit"):
        pick(*args, limit=0.1)


def test_missing_or_unknown_never_gets_novelty_credit():
    args = trial_inputs()
    args[2]["b", "g"]["unknown"] = "constant"
    assert pick(*args, limit=0.8)["members"] == list("abcdef")
    args[1]["a"]["ok"] = False
    with pytest.raises(ValueError, match="legal"):
        pick(*args)


def test_candidate_plan_matches_published_ids():
    doc = read(Path("reports/cn36_v1.json"))
    cfg = read(PLAN)
    data = {"scores": doc["raw"], "ids": {k: v["id"] for k, v in doc["catalog"].items()}}
    check_plan(cfg, data)
    cfg["arms"]["S3"].pop()
    with pytest.raises(ValueError):
        check_plan(cfg, data)


def test_decision_scores_ignore_later_fold():
    keys, rows, edges, ids, cfg = trial_inputs()
    fold = {"pairs": {"|".join(k): v for k, v in edges.items()}, "metrics": rows}
    cfg.update(arms={"S3": keys}, checks={"nested": keys[:6], "union": keys})
    import copy

    cache = {"folds": {"early": fold, "later": copy.deepcopy(fold)}}
    before = build_choices(cfg, cache, ids)["early"]
    cache["folds"]["later"]["metrics"]["g"]["gain"] = -1
    assert before == build_choices(cfg, cache, ids)["early"]


def test_fold_valuation_precedes_signal():
    days = pd.bdate_range("2022-01-01", "2025-12-31")
    for fold, (cut, first, stop) in splits(days).items():
        if fold == "next":
            assert days[cut + 1] == days[-1]
        else:
            assert days[cut + 1] < days[first]
            assert days[stop + 1].year == days[first].year


def test_three_different_parents_and_no_positive_fallback():
    ranked, p = shortlist_fold(list("abcdef"), lambda k, n: ord(k) + n / 100)
    assert len(ranked) == 18 and p == [("f", 10), ("e", 10), ("d", 10)]
    assert winner([{"net": -1}, {"net": 0}]) is None
    with pytest.raises(ValueError):
        shortlist_fold(list("aabcde"), lambda k, n: 1)
    with pytest.raises(ValueError):
        shortlist_fold(list("abcdef"), lambda k, n: None)


def test_event_undefined_on_flat_day():
    v = pd.DataFrame([range(20), range(20)])
    e = pd.DataFrame([[0] * 20, [0] * 19 + [1]])
    pairs = daily_similarity({"a": v, "b": e}, ["b"])
    assert np.isnan(pairs["a", "b"].rho.iloc[0]) and pairs["a", "b"].rho.iloc[1] > 0


def test_pairing_detects_costs_and_date_mismatch():
    i = pd.date_range("2024-01-01", periods=40)
    a = pd.DataFrame(
        {
            "entry": i,
            "valuation": i,
            "gross_bp": 3.0,
            "traded": 1.0,
            "net_bp": -2.0,
            "blocked_buy": 0,
            "blocked_sell": 0,
        },
        index=i,
    )
    assert paired(a, a)["identical"]
    b = a.assign(traded=0.5, net_bp=0.5)
    assert paired(a, b)["net"] == 2.5
    with pytest.raises(ValueError):
        paired(a, b.assign(valuation=i + pd.Timedelta(days=1)))
