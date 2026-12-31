"""Causal research routing. Rank possible edits without computing any uncharged child."""

from dataclasses import dataclass

from fe_memory.base import check, digest
from menu56 import OPS
from policy5d import visible
from study56 import priority, problem
from wire_d2 import build, interpret

ISSUES = ("exposure", "drawdown", "turnover", "weak", "decay", "healthy")


def root(k):
    return k.split("/")[0]


def opid(x):
    return OPS.index(x) + 1


def utility(r):
    return max(
        -3.0, min(3.0, (0.25 * r["parent_bp"] + 0.40 * r["buffer_bp"] + 0.35 * r["marginal"]) / 20)
    )


def posterior(rows, i, state):
    weights = [2 ** ((r["i"] - i) / 4) * (1 + (state == r["state"])) for r in rows]
    return sum(w * utility(r) for w, r in zip(weights, rows, strict=True)) / (3 + sum(weights))


@dataclass(frozen=True)
class Move:
    parent: str
    edit: str
    value: float
    simple: float

    @property
    def key(self):
        return self.parent + "/" + self.edit


class Route:
    def __init__(self, eng, t, i, lane, mode):
        self.eng = eng
        self.t = t
        self.i = i
        self.mode = mode
        f = eng.folds[t]
        self.n = f["search"]
        self.state = int(eng.pack.state.iloc[f["first"]])
        self.seen = {k for row in lane.queue[-3:] for k in row}
        self.first = next(iter(eng.baseline[t]["R"]["stats"]))
        self.spent = [self.first]
        self.history = visible(lane.evidence, f["first"])
        self.latest = max((r["maturity"] for r in self.history), default=-1)
        self.seeds = list(eng.pack.meta["seeds"])
        self.root_scores = {
            k: self.memory([r for r in self.history if root(r["child"]) == k]) for k in self.seeds
        }
        self.stats = {}
        for op in OPS:
            rows = [r for r in self.history if r["child"].endswith("/" + op)]
            self.stats[op] = [len(rows), round(self.memory(rows), 3)]
        pool = (
            [self.first] + [k for row in lane.queue[-3:] for k in row if k.count("/") < 3] + self.seeds
        )
        for k in dict.fromkeys(pool):
            eng.get(k)
        ordered = sorted(dict.fromkeys(pool), key=lambda k: -self.info(k)["objective"])
        self.parents = [self.first]
        for k in ordered:
            if root(k) not in map(root, self.parents):
                self.parents.append(k)
            if len(self.parents) == 6:
                break
        check(len(self.parents) == 6)

    def memory(self, rows):
        return posterior(rows, self.i, self.state)

    def info(self, k):
        return self.eng.bank.info(k, self.n)

    def score(self, parent, op):
        d = self.info(parent)
        pri = list(dict.fromkeys(priority(d) + list(OPS)))
        heuristic = 0.45 * max(-3, min(3, d["objective"])) - 0.28 * pri.index(op)
        learned = 0.5 * self.root_scores[root(parent)] + 0.6 * self.stats[op][1]
        return Move(parent, op, float(heuristic + learned), float(heuristic))

    def legal(self, m):
        if m.edit in m.parent.split("/")[1:] or m.key in self.spent or m.key.count("/") > 3:
            return "invalid"
        if self.mode != "Plain":
            if m.key in self.seen:
                return "cooldown"
            if len(self.spent) == 2 and len({root(x) for x in self.spent + [m.key]}) < 2:
                return "same_root"
        return ""

    def moves(self, parents):
        choices = [self.score(k, op) for k in parents for op in OPS]
        valid = [m for m in choices if not self.legal(m)]
        return sorted(
            valid, key=lambda m: -(m.simple if self.mode in ("Plain", "Diverse") else m.value)
        )

    def packet(self):
        rows = []
        for k in self.parents:
            d = self.info(k)
            avail = self.moves([k])
            best = avail[0] if avail else self.score(k, priority(d)[0])
            rows.append(
                [
                    self.seeds.index(root(k)) + 1,
                    [opid(op) for op in k.split("/")[1:]],
                    ISSUES.index(problem(d)) + 1,
                    *[
                        round(float(x), 3)
                        for x in [
                            d["edge"],
                            d["recent"],
                            100 * d["turn"],
                            d["risk"],
                            self.root_scores[root(k)],
                        ]
                    ],
                    opid(best.edit),
                    round(best.value, 3),
                ]
            )
        p = dict(role="replace", parents=rows, history=list(self.stats.values()))
        build(p)
        return p

    def step(self, m):
        check(not self.legal(m) and len(self.spent) < 3)
        self.spent.append(m.key)
        self.eng.get(m.key)

    def run(self, plan=None):
        p = self.packet()
        if plan:
            interpret(p, plan)

        def request(field):
            a, b = plan[field]
            return self.score(self.parents[a - 1], OPS[b - 1])

        options = self.moves(self.parents)
        first = request("try") if plan else options[0]
        reason = self.legal(first)
        a = options[0] if reason else first
        self.step(a)
        child = self.info(a.key)
        gain = child["objective"] - self.info(a.parent)["objective"]
        alternative = self.moves(self.parents)
        deeper = self.moves([a.key])
        profitable = gain > 0 and "support" not in child["broken"]
        gap = (deeper[0].value - alternative[0].value) if deeper else None
        # Continue only if an improvement pays the foregone alternative's research value.
        go = bool(
            deeper and profitable and (self.mode in ("Plain", "Diverse") or gap + min(gain, 1.0) >= 0)
        )
        move = "continue" if go else "switch"
        fallback = deeper[0] if go else alternative[0]
        proposed = (
            (self.score(a.key, OPS[plan["continue"] - 1]) if go else request("switch"))
            if plan
            else fallback
        )
        reason2 = self.legal(proposed)
        b = fallback if reason2 else proposed
        self.step(b)
        return self.spent, dict(
            mode=self.mode,
            period=self.t,
            i=self.i,
            latest=self.latest,
            packet=digest(p),
            model_valid=bool(plan),
            menu="|".join(self.parents),
            anchor=self.first,
            requested2=first.key,
            reason2=reason,
            slot2=a.key,
            slot2_value=a.value,
            train_gain=float(gain),
            alternative=alternative[0].key,
            opportunity=alternative[0].value,
            delta_value=gap,
            action=move,
            requested3=proposed.key,
            reason3=reason2,
            slot3=b.key,
            slot3_value=b.value,
            explored=int(len({root(k) for k in self.spent})),
            repeat=sum(k in self.seen for k in self.spent[1:]),
            repeat_anchor=int(self.first in self.seen),
        )
