"""Bounded policy mutations, evidence dating, ageing, selection, independent court."""

from dataclasses import asdict, dataclass

import numpy as np
from evolution56 import choose
from fe_memory.base import check, digest
from policy57 import select
from wire5d import build


@dataclass(frozen=True)
class Policy:
    quality: int = 50
    ttl: int = 2
    half: int = 4
    hurdle: int = 3
    state: int = 50

    def vector(self):
        return list(asdict(self).values())

    def uid(self):
        return digest(self.vector())[:14]


PATCHES = {
    "retire": (10, -1, -2, 3, -25),
    "defend": (-10, 0, -1, 5, 0),
    "explore": (10, 0, 0, -3, -25),
    "recall": (-10, 1, 2, -2, 25),
    "simplify": (0, -1, -1, 0, -50),
    "condition": (0, 0, 1, 0, 50),
}
LIMITS = ((30, 80), (0, 3), (1, 8), (0, 15), (0, 100))


def options(policy):
    items = {}
    for k, step in PATCHES.items():
        new = Policy(
            *(max(a, min(b, x + d)) for (a, b), x, d in zip(LIMITS, policy.vector(), step, strict=True))
        )
        if new != policy and new not in items.values():
            items[k] = new
    return items


def packet(policy, history, first, last):
    settled = [r for r in history if r["maturity"] < first][-6:]
    check(bool(settled))
    inputs = ["lift", "reuse", "old", "count", "parent_bp", "buffer_bp", "missed", "worst"]
    p = dict(
        role="allocate",
        config=policy.vector(),
        options=[x.vector() for x in options(policy).values()],
        episodes=[[round(float(r[k]), 2) for k in inputs] for r in settled],
        previous=last,
    )
    build(p)
    return p, [r["period"] for r in settled]


def statistical(p):
    x = np.array(p["episodes"])
    # Corrections are based on the very same rounded observations as the language model.
    weights = 2.0 ** ((np.arange(len(x)) - len(x) + 1) / 3)
    gain, reuse, old, n, parent, anchor, miss, worst = np.average(x, axis=0, weights=weights)
    scores = dict(
        retire=-reuse if old else -100,
        defend=-gain - 0.25 * worst,
        explore=6 * miss + max(0, anchor),
        recall=reuse + 0.2 * parent,
        simplify=-anchor,
        condition=gain,
    )
    menu = options(Policy(*p["config"]))
    return list(menu).index(max(menu, key=scores.get)) + 1


def visible(rows, first):
    return [r for r in rows if r["maturity"] < first]


def prior(history, k, state, policy, now, kind):
    mass = 3.0
    signal = 0.0
    refs = []
    for r in history:
        if kind == "root" and r["child"].split("/")[0] != k.split("/")[0]:
            continue
        if kind == "edit" and r["child"].split("/")[-1] != k.split("/")[-1]:
            continue
        check(r["i"] < now)
        weight = 2 ** (-(now - r["i"]) / policy.half) * (1 + (r["state"] == state) * policy.state / 50)
        # Marginal return from funded orders has priority over a parent-only gain.
        v = 0.25 * r["parent_bp"] + 0.4 * r["buffer_bp"] + 0.35 * r["marginal"]
        signal += weight * np.clip(v / 20, -3, 3)
        mass += weight
        refs.append(r["maturity"])
    return float(signal / mass), len(refs), max(refs, default=-1)


def propose(engine, t, i, policy, first, queue, settled):
    # Yield of descendants competes with the current parent's training quality.
    n = engine.folds[t]["search"]
    state = int(engine.pack.state.iloc[engine.folds[t]["first"]])
    pool = [first] + [k for row in queue[-3:] for k in row if k.count("/") < 3]
    ranking = {}
    for k in dict.fromkeys(pool):
        engine.get(k)
        train = engine.bank.info(k, n)
        quality = np.clip(train["objective"], -3, 3)
        memory, _, _ = prior(settled, k, state, policy, i, "root")
        ranking[k] = float((policy.quality * quality + (100 - policy.quality) * memory) / 100)
    parent = max(ranking, key=ranking.get)
    op = choose(engine.bank.info(parent, n), parent.split("/")[1:], [])
    child = parent + "/" + op
    check(child.count("/") <= 3)
    engine.get(child)
    return child, ranking


def choose_parts(engine, t, i, policy, mode, current, queue, settled):
    ages = {
        k: age for age, keys in reversed(list(enumerate([current] + queue[-3:][::-1]))) for k in keys
    }
    rows = []
    traces = []
    for k, age in ages.items():
        x = engine.getscore(t, k)
        v, n, last = prior(settled, k, x["state"], policy, i, "edit")
        veto = x["veto"]
        freshness = mode != "Raw"
        dual = mode not in ("Raw", "Age")
        reliability = 2 ** (-age / max(policy.ttl, 1)) if freshness else 1.0
        if freshness and age > policy.ttl:
            veto = veto or "expired"
        realized = [r for r in settled if r["child"] == k and r["i"] >= i - 4]
        if (
            age
            and freshness
            and realized
            and realized[-1]["marginal"] < 0
            and realized[-1]["buffer_bp"] < 0
        ):
            veto = veto or "failed_reuse"
        paired = float(np.clip(x["parent_review"], -3.0, 3.0))
        value = x["robust"] + policy.state / 100 * x["shift"] + 0.6 * v
        if dual:
            value += 0.3 * paired
            if x["review"] <= 0 and x["parent_blocks"] < 2:
                veto = veto or "no_dual_support"
        value = value * reliability - policy.hurdle / 10
        rows.append(dict(x, robust=value, cap=min(x["cap"], 0.35 * reliability), veto=veto))
        traces.append(
            dict(
                key=k,
                age=age,
                prior=v,
                last_read=last,
                matches=n,
                review=x["review"],
                direct=x["parent_review"],
                value=value,
                veto=veto,
                cap=rows[-1]["cap"],
            )
        )
    selected = select([dict(x, prior=0.0, shift=0.0) for x in rows], "Mix")
    return [(z["key"], float(z["weight"])) for z in selected], traces


def court(live, trial, first, can_rollback):
    # Compare the first three scored periods; the fourth is reserved for settlement.
    a, b = live[:3], trial[:3]
    check(len(a) == len(b) == 3 and [r["period"] for r in a] == [r["period"] for r in b])
    check(all(r["maturity"] < first for r in a + b))
    gains = np.array([v["net"] - u["net"] for u, v in zip(a, b, strict=True)])
    edge = float(gains.sum())
    stress = sum(v["stress"] - u["stress"] for u, v in zip(a, b, strict=True))
    wins = int((gains > 1e-7).sum())
    mistakes = sum(r["error"] for r in b) - sum(r["error"] for r in a)
    loss = sum(r["loss"] for r in b) - sum(r["loss"] for r in a)
    old_loss = sum(r["reuse_loss"] for r in b) - sum(r["reuse_loss"] for r in a)
    reasons = []
    if wins < 2:
        reasons.append("wins")
    if edge < 5:
        reasons.append("net")
    if stress <= 0:
        reasons.append("stress")
    if mistakes > 0 or loss > 5 or old_loss > 5:
        reasons.append("harm")
    if gains.min() < -35:
        reasons.append("tail")
    rollback = bool(
        can_rollback and sum(r["lift"] for r in a) < -25 and sum(r["error"] for r in a) >= 2
    )
    verdict = "rollback" if rollback else ("reject" if reasons else "promote")
    return dict(
        verdict=verdict,
        delta=edge,
        stress=stress,
        wins=wins,
        errors=mistakes,
        loss=loss,
        old_loss=old_loss,
        reason="live_loss" if rollback else "|".join(reasons),
        last=max(x["maturity"] for x in a + b),
        cut=first,
    )
