"""Research-slot allocation and evidence gate. No price evaluation before committing the slate."""

from collections import Counter
from pathlib import Path

import numpy as np
from api_g import D, O, wire
from grammar_f import tree
from inputs_e import check, read
from learn_f import programs, summarize
from live_f import publish
from lock_g import LOCKG, sha

F = Path("reports/discovery_v1")
PREV = read(F / "learning.json")
SETS = ["rule", "memory", "llm", "joint", "explore"]


def packets():
    jobs = []
    counts = Counter()
    for i, r in enumerate(PREV):
        check(r["known"] < r["day"])
        if not i:
            continue
        # Recompute the common historical archive from strictly earlier valuation dates.
        mem, _, _, _ = summarize([u["groups"]["evolve"] for u in PREV[:i]], r["day"])
        check(mem == r["memory"])
        gains = {k: n * val / (n + 3) for k, n, val, _ in mem}
        priority = max(
            range(1, 5), key=lambda k: np.clip(gains.get(k, 0), -2, 2) + 6 / np.sqrt(1 + counts[k])
        )
        counts[priority] += 1
        p = dict(role="replace", diag=r["diag"], memory=mem, seed=(i * 37 + 11) % 97, priority=priority)
        wire(p)
        jobs.append(p)
    return jobs


def plan():
    publish(D / "jobs.json", packets())
    design = dict(
        version="5G.1",
        prior=sha(LOCKG),
        jobs=sha(D / "jobs.json"),
        extra=read(D / "extra.json"),
        pools=[
            "HS300 same 696 days",
            "old400 sleeve 358 days",
            "rank401:800 sleeve",
            "rank801:1200 sleeve",
        ],
        periods=36,
        frozen_active=20,
        first_anchor=1,
        live_periods=15,
        slots=3,
        repeats=3,
        fee=5,
        stress=[0, 10, 15],
        primary="joint_gate, average of 3 outcome ledgers, no best-of-three",
        secondary="explore_gate",
        controls=SETS,
        benchmark=["rule10", "rule25", "memory10 for old400"],
        gate=dict(minimum=3, win=2 / 3, penalty=1, cooldown=2),
        scope="Same fixed HS300 clock; transfer without recalibration. Study target is the reserve sleeve. Each draw is a separate experiment. Full deployment requires later forward data.",
        code={
            n: sha(Path(__file__).with_name(n + ".py"))
            for n in ["policy_g", "api_g", "extra_g", "lock_g"]
        },
    )
    publish(O / "design.json", design)


def shape(node):
    if isinstance(node, int):
        return "#"
    if node == "r":
        return node
    return node[0] + "(" + ",".join(shape(n) for n in node[1:]) + ")"


def slate(mode, i, ans, seen, priority):
    if not i:
        return []
    if mode == "memory":
        return [(x["family"], x["formula"], "archive") for x in PREV[i]["groups"]["evolve"]["trials"]]
    pg = [(k, s, "program") for k, s in programs(i)]
    if mode == "rule":
        return pg
    options = [(f, ans[k], "model_" + k) for k, f in [("a", 5), ("b", priority)] if k in ans]
    if mode == "llm":
        return options
    # Reserve one local slot, pick model proposal by grammar novelty only. Fall back before evaluation.
    pool = [x for x in options if tree(x[1]) != tree(pg[0][1])]

    def benefit(x):
        fam, s, src = x
        return (
            (1.0 if src == "model_a" else 0.0)
            + 1.4 / (1 + seen[shape(tree(s))])
            + (0.45 if fam != pg[0][0] else 0)
        )

    if mode == "explore":

        def benefit(x):
            fam, s, src = x
            return (
                2 / (1 + seen[shape(tree(s))])
                + (0.9 if fam != pg[0][0] else 0)
                + (0.5 if src == "model_b" else 0)
            )

    pick = max(pool, key=benefit) if pool else pg[1]
    return [pg[0], pick]


def advantages(hist, day):
    diffs = [[], [], []]
    for h in hist:
        ix = np.array(h["marks"]) < day
        if ix.sum() < 10:
            continue
        pnl = np.asarray(h["reward"])[:, ix].mean(1)
        base = h["pick"][0]
        for j, k in enumerate(h["pick"]):
            if k != base:
                diffs[j].append(float(np.clip(pnl[k] - pnl[base], -15, 15)))
    return diffs


class Gate:
    def __init__(self):
        self.live = 0
        self.cool = 0
        self.since = 0

    def step(self, diffs):
        if self.live:
            post = diffs[self.live][self.since :]
            if post and (sum(post) < -5 or (len(post) >= 2 and max(post[-2:]) < 0)):
                self.live = 0
                self.cool = 2
                return 0, "rollback"
            return self.live, "hold"
        if self.cool:
            self.cool -= 1
            return 0, "cooldown"
        good = {}
        for j in [1, 2]:
            x = np.array(diffs[j][-8:])
            if len(x) < 3 or (x > 0).mean() < 2 / 3:
                continue
            lower = x.mean() - x.std(ddof=1) / np.sqrt(len(x))
            if lower > 1:
                good[j] = lower
        if good:
            self.live = max(good, key=good.get)
            self.since = len(diffs[self.live])
            return self.live, "promote"
        return 0, "retain"
