"""No market data or external services. Fake clock, real committed SQLite transactions."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import numpy as np
import pandas as pd
import pytest

from factor_evolution.expression.contracts import digest
from factor_evolution.library.budget import Budget
from factor_evolution.library.evolution import allocate, evolve, gate, pair
from factor_evolution.library.portfolios import plan_id, recipe, reconstruct, render
from factor_evolution.library.records import CLOCKS, Records, stamp

START = datetime(2025, 1, 1, tzinfo=UTC)
LATER = START + timedelta(days=1)
TIMES = dict.fromkeys(CLOCKS, START)


class Clock:
    def __init__(self):
        self.now = START

    def __call__(self):
        return self.now


@pytest.fixture
def memory(plain_dir):
    with Records(plain_dir / "store.db", "test", clock=Clock()) as r:
        yield r


def entry(name, **kw):
    return {"key": name, "kind": "note", "body": {"refs": ["A"], "cost_bp": 5}, "times": TIMES, **kw}


@pytest.mark.parametrize("clock", CLOCKS)
def test_knowledge_clocks(memory, clock):
    memory.put(**entry("unknown", times={**TIMES, clock: None}))
    memory.put(**entry("future", times={**TIMES, clock: LATER}))
    pid = memory.put(**entry("hold", sealed=True))
    memory.put(**entry("descendant", parents=[pid]))
    memory.put(**entry("guess", inferred=True))
    assert not memory.view(START)
    with pytest.raises(ValueError):
        memory.view(LATER)
    with pytest.raises(ValueError):
        memory.view("2025-01-01")
    memory.clock.now = LATER
    memory.put(**entry("late", category="hypothesis"))
    assert not memory.view(START)
    assert len(memory.view(LATER)) == 2
    assert len(memory.view(LATER, category="hypothesis", fee_bp=5, ref="A")) == 1
    with pytest.raises(KeyError):
        memory.lineage(LATER, pid)


def test_correction_and_rollback(memory):
    old = memory.put(**entry("old"))
    child = memory.put(**entry("child", parents=[old]))
    assert len(memory.lineage(START, child)) == 2
    with pytest.raises(ValueError):
        memory.ingest([entry("new"), entry("bad", parents=["unknown"])])
    assert len(memory.view(START)) == 2
    corrected = memory.put(
        **entry("new", supersedes=old, times={**TIMES, "published": LATER}, category="counterexample")
    )
    assert len(memory.view(START)) == 2
    memory.clock.now = LATER
    assert [r["id"] for r in memory.view(LATER)] == [corrected]
    with pytest.raises(sqlite3.IntegrityError):
        memory.db.execute("DELETE FROM records")


def test_brain_permission_and_task(plain_dir):
    path = plain_dir / "store.db"
    with Records(path, "test", sources=["brain"], clock=Clock()) as brain:
        uid = brain.put(**entry("external", source="brain"))
        assert brain.view(START)
    with Records(path, "test", clock=Clock()) as local:
        assert not local.view(START)
        with pytest.raises(ValueError):
            local.put(**entry("external", source="brain"))
        with pytest.raises(ValueError):
            local.put(**entry("child", parents=[uid]))
    with Records(path, "other", sources=["brain"], clock=Clock()) as other:
        assert not other.view(START)


def test_portfolio_identity_reconstruction(memory):
    x = pd.DataFrame([[0.5, 1.0], [1.0, 0.5], [0.2, 0.4]])
    scores = {"a": x, "b": 1 - x}
    ids = [memory.put(**entry(k, kind="formula", body={"id": k})) for k in scores]
    example = recipe(["a", "b"], window=3)
    assert plan_id(example) != plan_id(recipe(["b", "a"], window=3))
    assert plan_id(example) != plan_id(recipe(["a", "b"], window=3, weight=0.3))
    uid = memory.put(
        **entry("p", kind="recipe", parents=ids, body={"plan": example, "id": plan_id(example)})
    )
    result = reconstruct(memory, START, uid, scores, x.notna())
    pd.testing.assert_frame_equal(result, render(example, scores, x.notna()))
    assert np.allclose(result.iloc[:2], x.iloc[:2])
    for bad in (0, -1, 1.2):
        with pytest.raises(ValueError):
            recipe(["a", "b"], weight=bad)
    with pytest.raises(ValueError):
        plan_id({**example, "missing": "ignore"})


def test_budget_reserve_cache_retry(memory):
    limits = {"tokens": 90, "model_calls": 3, "micro_cny": 130}
    b = Budget(memory.db, "T", "S", "F", limits, clock=memory.clock)
    key = {"v": 1}
    request = {"model_calls": 1, "tokens": 50, "micro_cny": 80}
    t = b.reserve("one", key, request)
    with pytest.raises(RuntimeError):
        b.reserve("one", key, request)
    with pytest.raises(ValueError):
        b.reserve("two", key, request)
    with pytest.raises(ValueError):
        b.finish(t, result=12, actual={"tokens": 51})
    b.finish(t, result=12, actual={"tokens": 40, "micro_cny": 45})
    assert b.run("one", key, request, lambda: 0) == 12
    assert b.run("cached", key, request, lambda: 0) == 12
    b.run("other", {"v": 2}, request, lambda: 1)
    d = b.status()
    assert d["cache_hits"] == 1 and d["physical_attempts"] == 2
    assert d["charged"]["micro_cny"] == 125 and d["charged"]["tokens"] == 90
    with pytest.raises(ValueError):
        b.run("limit", key, request, lambda: 0)
    with pytest.raises(ValueError):
        b.reserve("one", {"v": 2}, request)
    with pytest.raises(ValueError):
        Budget(memory.db, "T", "S", "F", {**limits, "tokens": 100})


def test_money_and_interruption(plain_dir):
    c = Clock()
    path = plain_dir / "store.db"
    limits = {"accounts": 5, "micro_cny": 21}
    item = {"candidate": "a"}
    cost = {"accounts": 1, "micro_cny": 10}
    with Records(path, "A") as store:
        b = Budget(store.db, "A", "S", "F", limits, clock=c)
        old = b.reserve("pending", item, cost, ttl=1)
    c.now = LATER
    with Records(path, "A") as store:
        b = Budget(store.db, "A", "S", "F", limits, clock=c)
        assert b.recover() == ["pending"]
        assert not b.recover()
        with pytest.raises(ValueError):
            b.finish(old, result=45)
        assert b.run("pending", item, cost, lambda: 9, retry=True) == 9
        with pytest.raises(ValueError):
            b.reserve("price", {"candidate": "b"}, cost)
        assert b.status()["charged"]["micro_cny"] == 20


def test_failure_and_late_completion(memory):
    b = Budget(memory.db, "T", "S", "F", {"accounts": 3}, clock=memory.clock)
    req = {"accounts": 1}
    with pytest.raises(ZeroDivisionError):
        b.run("err", req, req, lambda: 1 / 0)
    with pytest.raises(RuntimeError):
        b.reserve("err", req, req)
    t = b.reserve("err", req, req, retry=True)
    memory.clock.now = LATER
    with pytest.raises(TimeoutError):
        b.finish(t, result="stale")
    assert b.status()["failed"] == 2
    assert b.run("ok", req, req, lambda: 2) == 2
    assert b.status()["physical_attempts"] == 3


def test_competing_writers(plain_dir):
    path = plain_dir / "store.db"
    barrier = Barrier(2)

    def take(i):
        with Records(path, "A") as store:
            b = Budget(store.db, "A", "S", "F", {"accounts": 1})
            barrier.wait(timeout=10)
            try:
                b.reserve(str(i), {"x": i}, {"accounts": 1})
                return True
            except ValueError:
                return False

    with ThreadPoolExecutor(max_workers=2) as ex:
        assert sum(ex.map(take, range(2))) == 1


PROTOCOL = {
    "arm": "test",
    "fold": "F",
    "policy": "roles",
    "version": "mock@1",
    "snapshot": "x",
    "mask": "common",
    "dates": "sample",
    "risk": "raw",
    "execution": "next_open",
    "cost_bp": 5,
    "cutoff": stamp(START),
    "valuation": stamp(START),
    "max_drawdown_bp": 50,
    "max_exposure": 0.5,
}


@pytest.mark.parametrize(
    "field", ["mask", "dates", "valuation", "snapshot", "cost_bp", "risk", "execution"]
)
def test_no_false_pair(field):
    x = {**PROTOCOL, "net_bp": 1}
    with pytest.raises(ValueError):
        pair(x, {**x, field: "other"}, PROTOCOL)


@pytest.mark.parametrize("policy", ["ic", "roles", "diverse"])
def test_three_generations_resume_freeze(memory, policy):
    calls = []
    spec = {**PROTOCOL, "policy": policy}

    def account(x):
        calls.append(x)
        return {**spec, "net_bp": x}

    def proposal(parent, gen, i):
        return parent + (gen + 1) * 100

    def screen(x):
        return {
            "score": x,
            "role": ("prediction", "execution", "exploration")[x % 3],
            "family": str(x % 2),
        }

    def run():
        return evolve(memory, spec, list(range(6)), proposal, screen, account)

    res = run()
    assert res["confirmation"] == "pending"
    assert res["budget"]["charged"]["expressions"] == 24
    assert res["budget"]["charged"]["accounts"] == 6
    assert 3 <= len(calls) <= 6
    old = len(calls)
    assert res == run() and len(calls) == old
    plan = res["plan"]
    candidate = {
        "plan": digest(plan),
        "selected": plan["selected"],
        "start": LATER,
        "end": LATER,
        "drawdown_bp": 20,
        "exposure": 0.3,
        "net_bp": 1,
        "gain_lower_bp": 0.5,
        "feasible": True,
    }
    assert gate(plan, candidate) == "eligible"
    assert gate(plan, {**candidate, "net_bp": -1}) == "rollback"
    assert gate(plan, {**candidate, "exposure": 0.6}) == "rollback"
    with pytest.raises(ValueError):
        gate(plan, {**candidate, "start": START})


def test_null_and_duplicate(memory):
    def score(x):
        return {"score": 0, "role": "prediction", "family": "none"}

    res = evolve(
        memory, PROTOCOL, list(range(6)), lambda p, g, i: p, score, lambda x: pytest.fail("no replay")
    )
    assert res["plan"]["selected"] is None
    assert len(memory.view(START, kind="note")) == 18
    assert res["budget"]["charged"]["accounts"] == 0
    assert allocate([], "ic", 0, set()) is None


def test_development_adapter_ignores_future(memory):
    from types import SimpleNamespace

    from factor_evolution.evaluation.replay import Market
    from factor_evolution.library.development import Development

    dates = pd.bdate_range("2024-01-01", periods=85)
    cols = pd.Index([str(i) for i in range(210)])
    x = pd.DataFrame(np.random.default_rng(7).random((85, 210)), index=dates, columns=cols)
    mask = x.notna()
    market = Market(dates, cols, np.ones(x.shape), np.zeros(x.shape, bool), mask.to_numpy(), {}, {})
    data = {
        "market": market,
        "permits": (mask.to_numpy(), mask.to_numpy()),
        "size": x,
        "mask": mask,
        "label": x.copy(),
        "scores": {"a": x.copy(), "b": 1 - x},
        "ids": {"a": "a", "b": "b"},
        "risk": {"industry": mask.astype(int)},
        "task": SimpleNamespace(
            snapshot="example",
            id="example",
            cost_bp=5,
            execution="fixture",
            timezone="Asia/Shanghai",
            data_cutoff="2024-12-31",
        ),
    }
    cutoff = dates[75].to_pydatetime().replace(tzinfo=UTC, hour=8)
    candidate = {"plan": recipe(["a", "b"], window=3), "role": "execution", "family": "x"}
    first = Development(data, cutoff)
    assert first.stop == 74
    score = first.screen(candidate)
    account = first.account(candidate)
    data["label"].iloc[74:] = -999
    data["scores"]["a"].iloc[74:] = 999
    market.growth[76:] = 1.5
    second = Development(data, cutoff)
    assert score == second.screen(candidate)
    assert account == second.account(candidate)
    with pytest.raises(ValueError):
        Development(data, START - timedelta(days=355))


def test_recipe_cannot_gain_new_identity_from_new_tags():
    from factor_evolution.library.evolution import candidate_id

    p = recipe(["a", "b"])
    assert candidate_id({"plan": p, "role": "one"}) == candidate_id({"plan": p, "role": "two"})
