"""Shared causal paper accounts. Date slicing happens before any objective is evaluated."""

from collections import Counter
from pathlib import Path

import numpy as np
from expand52 import simulate
from fe_memory.base import FOUR, check, digest
from fourth.portfolio import score_target
from generation_buffer import buffered
from menu56 import OPS

from factor_evolution.expression.operators.exposure import residual
from factor_evolution.expression.operators.statistics import decay
from factor_evolution.library.portfolios import plan_id, recipe
from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import START, canonical
from factor_evolution.search.generations.engine import STYLES

ROOT = Path(".local/llm_v1/study5c4")
OUT = Path("reports/llm_v1/study5c4")
PLAN = dict(
    version="5C.4-v1",
    arms=["R", "RM", "L", "LM"],
    generations=3,
    first="deterministic",
    second="rule_or_flash",
    third="feedback_or_stop",
    branch_slots=1,
    buffer=0.05,
    trial="dynamic",
    score_weight=0.2,
    main="Buffer",
    paired="BufferTrend",
    cost_bp=5,
    gate=FOUR["gate"],
    quota=48,
)


def transform(x, op, risk, reversal):
    check(op in OPS)
    if op in ("neutral", "attenuate"):
        z = residual(x, None, *(risk[k] for k in STYLES))
        if op == "attenuate":
            z = 0.5 * (z + x - 0.5)
    elif op in ("decay5", "decay15"):
        z = decay(canonical(x), 5 if op == "decay5" else 15)
    elif op == "reverse":
        z = -x
    elif op == "innovation":
        z = x - x.rolling(15).mean()
    elif op == "contrarian":
        z = 0.7 * x + 0.3 * reversal
    elif op == "liquid":
        z = (x - 0.5) * (0.5 + risk["log_amount20"].where(x.notna()).rank(axis=1, pct=True))
    return canonical(z.where(x.notna()).rank(axis=1, pct=True))


def drawdown(x):
    v = np.r_[0.0, x.cumsum()]
    return float((np.maximum.accumulate(v) - v).max())


def describe(base, x):
    check(len(x) >= 60 and x.index.equals(base.index))
    d = x.net_bp - base.net_bp
    ax = [float(x[k + "_abs"].mean() - base[k + "_abs"].mean()) for k in STYLES]
    traded = float((x.traded - base.traded).mean())
    risk = max(ax)
    reasons = [name for name, a in zip(STYLES, ax, strict=True) if a > FOUR["gate"]["style_abs_add"]]
    if float((x.industry_l1 - base.industry_l1).mean()) > FOUR["gate"]["industry_l1_add"]:
        reasons.append("industry")
    if any(x[k + "_missing"].mean() > FOUR["gate"]["style_missing"] for k in STYLES):
        reasons.append("missing")
    dd = drawdown(x.net_bp.to_numpy())
    if dd > FOUR["gate"]["drawdown_ratio"] * drawdown(base.net_bp.to_numpy()):
        reasons.append("dd")
    mean = float(d.mean())
    tail = float(d.iloc[-60:].mean())
    return dict(
        edge=mean,
        net=float(x.net_bp.mean()),
        recent=tail,
        turn=traded,
        risk=risk,
        style=ax,
        dd=dd,
        broken=reasons,
        objective=mean + 0.25 * tail - 5 * max(0.0, traded) - 4 * max(0.0, risk - 0.15),
    )


class Bank:
    def __init__(self, data, p, market, seeds, cut):
        self.data, self.p, self.cut = data, p, cut
        self.nodes = {"B0": None, **seeds}
        self.scores = {k: p.scores[v["id"]] for k, v in seeds.items()}
        self.days = {}
        self.stats = {}
        self.signature = {}
        self.hist = {}
        self.hits = Counter()
        r = market.fields["returns"]
        self.rev = canonical((-r.rolling(5).sum()).where(p.mask).rank(axis=1, pct=True))
        self.get("B0")

    def get(self, key):
        if key in self.days:
            self.hits[key] += 1
            return self.days[key]
        p = self.p
        if key not in self.nodes:
            parent, op = key.rsplit("/", 1)
            src = self.nodes[parent]
            desc = dict(source=src["id"], operation=op, version=1)
            uid = digest(desc)
            plan = recipe([p.fixed, uid])
            self.nodes[key] = dict(
                id=uid,
                alias=src["alias"],
                family=src["family"],
                plan=plan,
                plan_id=plan_id(plan),
                origin=src["plan_id"],
                depth=src["depth"] + 1,
                transform=desc,
            )
            x = self.scores[parent]
            y = transform(x, op, p.risk, self.rev)
            z = transform(
                x.iloc[: self.cut],
                op,
                {k: v.iloc[: self.cut] for k, v in p.risk.items()},
                self.rev.iloc[: self.cut],
            )
            check(z.equals(y.iloc[: self.cut]), "unstable prefix " + key)
            self.scores[key] = p.scores[uid] = y
        node = self.nodes[key]
        score = p.score(node).where(p.mask)
        raw = buffered(score, START, p.stop, 0.05)
        target = score_target(raw, p.mask)
        self.days[key] = simulate(self.data, p, target, START, p.stop)
        self.signature[key] = (score, target)
        return self.days[key]

    def view(self, key, n):
        return self.get(key).iloc[: n - START]

    def info(self, key, n):
        if (key, n) not in self.stats:
            x = self.view(key, n)
            d = describe(self.view("B0", n), x)
            if key != "B0":
                raw = self.scores[key].iloc[START:n]
                coverage = raw.notna().to_numpy().sum() / self.p.mask.iloc[START:n].to_numpy().sum()
                if coverage < FOUR["min_coverage"] or raw.nunique(axis=1).gt(1).mean() < 0.8:
                    d["broken"].append("support")
                d["coverage"] = float(coverage)
            self.stats[key, n] = d
        return self.stats[key, n]

    def marks(self, key, n):
        self.get(key)
        return tuple(panel_hash(z.iloc[START:n]) for z in self.signature[key])


def lesson(bank, src, child, n):
    a, b = bank.info(src, n), bank.info(child, n)
    gain = bank.view(child, n).net_bp - bank.view(src, n).net_bp
    blocks = np.array_split(gain.to_numpy()[-120:], 3)
    return dict(
        source=src,
        child=child,
        op=child.split("/")[-1],
        cut=n,
        family=bank.nodes[src]["family"],
        effect=[
            round(float(v), 6)
            for v in (
                b["edge"] - a["edge"],
                b["risk"] - a["risk"],
                b["turn"] - a["turn"],
                sum(x.mean() > 0 for x in blocks) / 3,
            )
        ],
    )
