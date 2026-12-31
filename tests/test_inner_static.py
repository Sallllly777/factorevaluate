"""Protocol tests with no external services, held-out winners or market files."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_evolution.expression.contracts import digest
from factor_evolution.library.budget import Budget
from factor_evolution.library.hs300 import read
from factor_evolution.library.records import Records
from factor_evolution.search.contracts import LIMITS, training_view
from factor_evolution.search.diagnostics import diagnose, similarities
from factor_evolution.search.experiment import fit, seal
from factor_evolution.search.policies import allocate
from factor_evolution.search.report import paired
from factor_evolution.search.seeds import LEGACY, NEXT, load_seeds


def freeze(x):
    x["identity"] = digest({k: v for k, v in x.items() if k != "identity"})
    return x


@pytest.fixture
def roster():
    doc = read(LEGACY)
    return {
        "choices": doc["choices"],
        "export": read(NEXT),
        "snapshot": doc["snapshot"],
        "experiment": doc["uid"],
        "lanes": doc["config"]["lanes"],
        "meta": read(Path("reports/cn36_v1.json"))["catalog"],
    }


def test_last_roster_is_not_historical(roster):
    assert load_seeds(roster, "25", "2024-12-31")[4]["alias"] == "CORD20"
    latest = load_seeds(roster, "next", "2025-12-31")
    assert latest[4]["alias"] == "CN11" and latest[4]["family"] == "volume"
    assert latest[4]["plan"]["inputs"][1] == latest[4]["id"]
    with pytest.raises(ValueError, match="clock"):
        load_seeds(roster, "25", "2025-12-31")


@pytest.mark.parametrize("change", ["alias", "order", "id", "identity", "snapshot", "formula"])
def test_seed_drift(roster, change):
    doc = roster["export"]
    slots = doc["cohorts"]["S3"]
    if change == "order":
        slots[0], slots[1] = slots[1], slots[0]
    elif change in ("alias", "id", "formula"):
        slots[0][change] += "0"
    else:
        doc[change] += "0"
    if change != "identity":
        freeze(doc)
    with pytest.raises(ValueError):
        load_seeds(roster, "next", "2025-12-31")


def table():
    items = [
        ("A", 1, 0.09, 0.1),
        ("A", 3, 0.08, -0.5),
        ("B", 1, 0.07, 0.2),
        ("C", 1, 0.06, 0.2),
        ("D", 3, 0.02, -0.3),
        ("E", 10, -0.1, -0.9),
    ]
    rows = [
        {
            "key": f"{k}/{w}",
            "parent": k,
            "window": w,
            "delta_ic": ic,
            "common_delta_ic": ic,
            "delta_turn": change,
            "family": k,
            "plan_id": k,
            "plan": k,
        }
        for k, w, ic, change in items
    ]
    corr = {
        x["key"]: {
            k: {"abs_rho": 0.1 if x["parent"] == "E" else 0.5}
            for k in ["cap02", *[y["key"] for y in rows]]
        }
        for x in rows
    }
    return freeze({"rows": rows, "corr": corr})


def picks(t, policy):
    return [x["key"] for x in allocate(t, policy)["selected"]]


def test_three_roles_and_distinct_parents():
    t = table()
    assert picks(t, "P1") == ["A/1", "B/1", "C/1"]
    assert picks(t, "P2") == ["A/1", "D/3", "E/10"]
    assert picks(t, "family") == picks(t, "P1")
    t["rows"][1]["delta_ic"] = 0.9
    with pytest.raises(ValueError, match="drift"):
        allocate(t, "P1")


def test_unknown_correlation_and_no_saver():
    t = table()
    t["rows"][4]["delta_turn"] = 0
    for r in t["corr"].values():
        r["cap02"] = {"abs_rho": None}
    selected = allocate(freeze(t), "P2")["selected"]
    assert [s["fallback"] for s in selected] == [False, True, True]
    assert picks(t, "P1") == picks(t, "P2")


def test_partial_slot_and_tie():
    t = table()
    for r in t["rows"]:
        r["delta_ic"] = 0.01 if r["parent"] == "A" else None
    t["rows"].reverse()
    assert picks(freeze(t), "P2") == ["A/1"]
    for r in t["rows"]:
        r["delta_ic"] = None
    assert picks(freeze(t), "P1") == []


def test_train_view_ignores_future():
    rng = np.random.default_rng(12)
    dates = pd.bdate_range("2022-01-01", periods=215)

    def panel():
        return pd.DataFrame(rng.normal(size=(215, 220)), index=dates)

    data = {
        "task": SimpleNamespace(id="task"),
        "scores": {"a": panel(), "cap02": panel()},
        "ids": {"a": "a", "cap02": "cap"},
        "label": panel(),
        "mask": panel().notna(),
    }
    cutoff = str(dates[201].date())
    v = training_view(data, 200, cutoff)
    seed = {"id": "a", "alias": "a", "history": 0, "family": "volume"}
    a = diagnose(seed, v, 3)
    data["scores"]["a"].iloc[200:] = np.nan
    data["label"].iloc[200:] = 1234.0
    data["mask"].iloc[200:] = False
    assert diagnose(seed, training_view(data, 200, cutoff), 3) == a
    assert a["days"] == 140 and a["history"] == 2 and a["trading_net_bp"] is None
    with pytest.raises(ValueError):
        training_view(data, 201, cutoff)


def test_rank_ties_survive_memory_layout():
    dates = pd.bdate_range("2022-01-01", periods=206)
    rng = np.random.default_rng(1)

    def panel():
        return pd.DataFrame(rng.integers(0, 45, size=(206, 220)) / 45.0, index=dates)

    data = {
        "task": SimpleNamespace(id="example"),
        "scores": {"a": panel(), "cap02": panel()},
        "ids": {"a": "a", "cap02": "cap"},
        "label": panel(),
        "mask": panel().notna(),
    }
    cutoff = str(dates[201].date())
    seed = {"id": "a", "alias": "a", "history": 0, "family": "risk"}
    a = diagnose(seed, training_view(data, 200, cutoff), 10)
    other = dict(
        data,
        scores={k: x.copy() for k, x in data["scores"].items()},
        label=data["label"].copy(),
        mask=data["mask"].copy(),
    )
    v = training_view(other, 200, cutoff)
    assert v.scores["a"].to_numpy().flags.c_contiguous
    assert diagnose(seed, v, 10) == a


def test_minimum_corr_support():
    a = pd.DataFrame(np.tile(np.arange(220.0), (150, 1)))
    panels = {
        "a": a,
        "reverse": -a,
        "flat": a * 0,
        "short": a.where(a.index.to_numpy()[:, None] * np.ones(a.shape) < 119),
    }
    m = similarities(panels)["a"]
    assert m["reverse"]["abs_rho"] == pytest.approx(1)
    assert m["flat"]["abs_rho"] is None and m["short"]["abs_rho"] is None


def ledger():
    d = pd.bdate_range("2024-01-01", periods=150)
    return pd.DataFrame(
        {
            "entry": d,
            "valuation": d,
            "gross_bp": 2.0,
            "traded": 0.5,
            "net_bp": -0.5,
            "blocked_buy": 0,
            "blocked_sell": 0,
        },
        index=d,
    )


def test_identical_no_false_significance():
    daily = ledger()
    r = paired(daily, daily)
    assert r["changed_days"] == 0 and r["p"] is None and r["ci95"] is None
    with pytest.raises(ValueError):
        paired(daily, daily.assign(net_bp=3.0))


def test_resume_after_completed_pair_and_budget(plain_dir):
    t = table()
    decision = allocate(t, "P2")
    with Records(plain_dir / "budget.db", "task") as store:
        meter = Budget(store.db, "task", "P2", "fold", LIMITS)
        meter.run("initial", {"mode": "expression"}, {"expressions": 24}, lambda: 1)
        calls = []

        def charged(meter, request, plan):
            def execute():
                calls.append(request)
                return True

            meter.run(request, {"plan": plan or "control"}, {"accounts": 1}, execute)
            return ledger()

        bank = SimpleNamespace(charged=charged, context="training")
        charged(meter, "0/control", None)
        charged(meter, "0/variant", "A")
        first = fit(bank, meter, t, decision)
        assert first["plan"] is None and first["winner"] is None
        assert first == fit(bank, meter, t, decision)
        assert len(calls) == 4 and meter.status()["charged"] == LIMITS
        with pytest.raises(ValueError, match="exceeded"):
            meter.reserve("extra", {"plan": "X"}, {"accounts": 1})
    p = plain_dir / "frozen.json"
    seal(p, decision)
    seal(p, decision)
    with pytest.raises(ValueError, match="Frozen"):
        seal(p, allocate(t, "P1"))
