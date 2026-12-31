"""4D invariants and fault injection, no external feeds or models."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fourth.evidence import Fault, Interrupted, Trail, comparable, invoke, validate
from fourth.evolve import allocate, compute_pair, diagnose, evolve, modify, propose
from fourth.portfolio import Panel
from fourth_attribution import conditional_target
from generation_buffer import buffered

from factor_evolution.evaluation.scores import quintile_target
from factor_evolution.library.budget import Budget
from factor_evolution.library.portfolios import plan_id, recipe
from factor_evolution.library.records import Records
from factor_evolution.search.contracts import LIMITS
from factor_evolution.search.experiment import seal


@pytest.fixture
def store():
    with Records(":memory:", "demo") as db:
        yield db


def test_memory_and_cutoff(store):
    t = Trail(store, "A/full", "2024-06-28", "protocol")
    assert not t.memory(1)
    prior = t.add(1, "CN02", "decision", {"outcome": "rejected"})
    t.add(1, "CN08", "decision", {"outcome": "failed"})
    t.add(1, "AV", "decision", {"outcome": "unfunded"})
    t.add(3, "CN12", "decision", {"outcome": "accepted"})
    assert not t.memory(1)
    assert list(t.memory(2)) == [prior]
    assert not Trail(store, "A/no_memory", "2024-06-28", "protocol").memory(2)
    assert not Trail(store, "A/full", "2024-06-28", "other").memory(2)
    assert not Trail(store, "A/full", "2024-06-27", "protocol").memory(2)
    assert not t.memory(2, "2024-06-28T23:59:59+08:00")


@pytest.mark.parametrize(
    "bad",
    [
        {"action": "arbitrary"},
        {"parent": "other"},
        {"parameter": True},
        {"parameter": -1},
        {"evidence": ["future"]},
        {"code": "print()"},
    ],
)
def test_structured_actions_only(bad):
    a = {"parent": "p", "action": "weight", "parameter": 0.05, "hypothesis": "reduce", "evidence": []}
    assert validate(a, "p", {"weight": [0.05]}, []) == a
    with pytest.raises(ValueError):
        validate({**a, **bad}, "p", {"weight": [0.05]}, [])


def test_weight_repair_and_no_nested_anchor():
    plan = recipe(["fixed", "factor"])
    p = {"id": "factor", "plan": plan, "plan_id": plan_id(plan), "tree": {}, "alias": "A", "depth": 0}
    memory = {"id": {"seat": "A", "packet": {"outcome": "rejected"}}}
    plain = propose(p, "full", 2, {})
    repair = propose(p, "full", 2, memory)
    assert plain["parameter"] == 0.1 and repair["parameter"] == 0.05
    c = modify(None, p, repair, "edit")
    assert c["plan"] == recipe(["fixed", "factor"], weight=0.05) and c["origin"] == p["plan_id"]
    assert p["plan"]["weight"] == 0.2


@pytest.mark.parametrize("field", ["fee", "risk", "mask", "start", "stop", "snapshot", "execution"])
def test_false_pair(field):
    left = {
        "mask": "A",
        "risk": "R",
        "fee": 5,
        "execution": "T1",
        "start": 1,
        "stop": 5,
        "snapshot": "frozen",
    }
    with pytest.raises(ValueError):
        comparable(left, {**left, field: "other"})


def test_reservation_is_idempotent(store):
    m = Budget(store.db, "t", "a", "f", LIMITS)

    def go(fault):
        return invoke(m, "request", {"k": 1}, "expressions", lambda: 13, fault)

    with pytest.raises(Interrupted):
        go(Fault("reserved"))
    assert go(Fault()) == go(Fault()) == 13
    assert m.status()["charged"]["expressions"] == 1
    with pytest.raises(ValueError):
        invoke(m, "request", {"k": 2}, "expressions", lambda: 14, Fault())


def test_late_and_failed_work_is_not_free(store):
    clock = [datetime(2024, 1, 1, tzinfo=UTC)]
    m = Budget(store.db, "t", "a", "f", LIMITS, clock=lambda: clock[0])

    def late():
        clock[0] += timedelta(hours=1)
        return 3

    assert invoke(m, "q", {"k": 1}, "expressions", late, Fault()) == {"failed": "expired"}
    with pytest.raises(ZeroDivisionError):
        invoke(m, "error", {"k": 2}, "expressions", lambda: 1 / 0, Fault())
    assert invoke(m, "error", {"k": 2}, "expressions", lambda: 3, Fault()) == {"failed": "failed"}
    assert m.status()["charged"]["expressions"] == 2 and m.status()["failed"] == 2


def test_pair_recovery(store):
    m = Budget(store.db, "t", "a", "f", LIMITS)
    bank = SimpleNamespace(
        panel=SimpleNamespace(target=lambda n: n["plan_id"]),
        get=lambda x: x,
        files={"p": "x", "c": "y"},
        protocol={"id": "frozen"},
        pair=lambda a, b: 2,
    )

    def go(stage):
        return compute_pair(bank, m, 1, {"plan_id": "p"}, {"plan_id": "c"}, Fault(stage), False)

    with pytest.raises(Interrupted):
        go("pair")
    assert go(None)["keys"] == ["p", "c"] and m.status()["charged"]["accounts"] == 2
    bank.files["p"] = "tampered"
    with pytest.raises(ValueError):
        go(None)


def test_freeze_and_recovery(plain_dir):
    path = plain_dir / "selection.json"
    seal(path, {"x": 1})
    with pytest.raises(Interrupted):
        Fault("frozen")("frozen")
    seal(path, {"x": 1})
    with pytest.raises(ValueError):
        seal(path, {"x": 2})


def test_blank_or_duplicate_has_no_chance():
    assert allocate([], {}) is None
    assert allocate([{"screen": {"status": "duplicate"}}], {}) is None
    x = pd.DataFrame(np.ones((230, 205)))
    p = SimpleNamespace(
        target=lambda n: x,
        score=lambda n: x,
        labels=x.iloc[60:],
        mask=x.astype(bool),
        anchor=x,
        scores={"c": x},
        diagnostics={},
    )
    result = diagnose(p, {"plan_id": "new", "id": "c"}, {"min_coverage": 0.8})
    assert result["status"] == "insufficient_support"


def test_repeated_alias_fails(store, monkeypatch):
    monkeypatch.setattr("fourth.evolve.seed_node", lambda *args: {"plan_id": "same"})
    with pytest.raises(ValueError, match="Repeated"):
        evolve(
            None,
            store,
            "s",
            {"budget": LIMITS},
            "fold",
            "full",
            SimpleNamespace(panel=None, protocol={}),
            [{"alias": "X", "id": "t"}] * 6,
            "2024-01-02",
            None,
            Fault(),
            False,
        )


def test_conditional_buffer_has_no_hindsight():
    x = pd.DataFrame(np.random.default_rng(8).normal(size=(60, 100)))
    scale = pd.Series([1.0] * 60)

    def target(y):
        return conditional_target(y, scale, 0, 0.05)

    assert target(x).equals(quintile_target(buffered(x, 0, len(x), 0.05), x.notna()))
    scale.iloc[:] = 0.8
    assert target(x).equals(quintile_target(x, x.notna()))
    scale.iloc[1::2] = 1.0
    before = target(x)
    x.iloc[40:] *= -1
    assert before.iloc[:40].equals(target(x).iloc[:40])


def test_panel_perturbation():
    rng = np.random.default_rng(10)
    x = pd.DataFrame(rng.normal(size=(180, 215)))
    y = pd.DataFrame(rng.normal(size=x.shape))
    d = {
        "scores": {"cap02": x, "CORD20": y},
        "ids": {"cap02": "a", "CORD20": "b"},
        "raw": x.notna(),
        "mask": x.notna(),
        "panels": {},
        "task": None,
        "risk": {k: x.copy() for k in ("vol20", "log_amount20", "beta60", "log_size")},
        "label": y.copy(),
    }
    p = Panel(d, 130)
    before = p.execute(None, 100, 100, "dynamic", 0.05)[0]
    for frame in [x, y, d["label"], *d["risk"].values()]:
        frame.iloc[130:] = 11111.0
    d["mask"].iloc[130:] = False
    new = Panel(d, 130)
    assert new.execute(None, 100, 100, "dynamic", 0.05)[0].equals(before)
    assert new.labels.equals(p.labels)
