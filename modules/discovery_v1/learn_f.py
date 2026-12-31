"""Sequential research loop. Private panel never touched by TTY client."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from fourth.portfolio import score_target
from freeze_f import LOCK, sha
from grammar_f import ARMS, D, O, build, tree
from inputs_e import Engine, check
from live_f import publish
from protocol import parse
from rules_e import alternatives, orders
from run_e import record

E = Path("reports/recovery_v1")
BASE = pd.read_csv(E / "old_daily.csv").query("arm=='base'").set_index("signal")
SLATE = (
    pd.read_csv(E / "old_decisions.csv")
    .query("arm=='lm_fixed_hedge10' and mandate=='reserve'")
    .t.tolist()
)
check(len(SLATE) == 16)
METHODS = ["loss", "stable", "short"]
NAMES = ["rule", "plain", "diag", "evolve", "diag_update", "evolve_static", "rule_update"]


def spec():
    return dict(
        version="5F.1",
        freeze=sha(LOCK),
        external=parse((D / "external.json").read_bytes()),
        slots=3,
        periods=SLATE,
        anchor="5E 60 days skip 5",
        primary="evolve10",
        guard="evolve10/25 overlay replaces 30 percent only if prior settled mechanism mean vs anchor is positive; otherwise hold anchor.",
        secondary="evolve25",
        budget="36 periods x 3 slots: frozen 20 active slates and 16 reserve slates. Reserve anchor + 2 trees. Invalid seats expire.",
        arms=NAMES,
        methods=METHODS,
        weights=[10, 25],
        fee=5,
        stress=10,
        transfer="400 liquid stocks as of 2025-05-30. Freeze all HS300 decisions. Satellite + hybrid. No transfer recalibration.",
        code={
            k: sha(Path(__file__).with_name(k + ".py"))
            for k in ("grammar_f", "live_f", "learn_f", "external_f", "freeze_f", "start_f")
        },
    )


def compute(node, r, mask):
    if node == "r":
        return r
    op = node[0]
    x = compute(node[1], r, mask)
    if op == "neg":
        return -x
    if op == "rank":
        return x.where(mask).rank(axis=1, pct=True) - 0.5
    if op == "abs":
        return x.abs()
    if op in ("mean", "std", "max", "min", "lag"):
        n = node[2]
        if op == "lag":
            return x.shift(n)
        return getattr(x.rolling(n, min_periods=max(2, int(np.ceil(0.75 * n)))), op)()
    y = compute(node[2], r, mask)
    if op == "add":
        return x + y
    if op == "sub":
        return x - y
    if op == "mul":
        return x * y
    check(op == "div")
    return (x / y.where(y.abs() > 1e-8)).clip(-1e4, 1e4)


def target(formula, r, mask):
    if formula == "anchor":
        return alternatives(r, mask)["momentum"]
    score = compute(tree(formula), r, mask).replace([np.inf, -np.inf], np.nan).where(mask)
    score = score.where(score.std(axis=1) > 1e-12, axis=0)
    return score_target(score, mask).fillna(0).to_numpy()


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if min(np.std(x), np.std(y)) > 1e-8 else 0.0


def diagnostics(b, x, r):
    m = r.mean(axis=1).values
    v = r.std(axis=1).values
    p = b.net_bp.values
    avg = lambda z: float(np.mean(z)) if len(z) else 0.0
    return [
        round(float(k), 3)
        for k in [
            avg(p[-20:]),
            avg(p),
            5 * avg(b.traded),
            avg(p[m < 0]),
            avg(p[m >= 0]),
            corr(p, m),
            corr(p, x),
            avg(x[p < 0]),
            100 * (avg(v[-20:]) / max(avg(v), 1e-7) - 1),
        ]
    ]


def rating(x, b):
    block = x.reshape(3, 40).mean(1)
    sd = max(x.std(), 1e-5)
    return np.array(
        [
            x[b < 0].mean() / sd if (b < 0).sum() >= 20 else 0.0,
            (block.mean() - 0.25 * block.std()) / sd,
            x[-40:].mean() / sd,
        ]
    )


def summarize(history, day):
    # Discount the return advantage of each scoring method and each mechanism.
    methods = np.zeros(3)
    records = {k: [] for k in range(1, 6)}
    for h in history:
        ix = np.array(h["marks"]) < day
        if not ix.any():
            continue
        pnl = np.asarray(h["reward"])[:, ix].mean(1)
        methods = 0.8 * methods + np.clip(pnl[h["pick"]], -12, 12)
        for k, y in zip(h["families"], pnl[1:], strict=True):
            records[k].append(float(y))
    mem = [
        [k, len(v), round(float(np.mean(v)), 3), round(float(np.mean(np.array(v) > 0)), 3)]
        for k, v in records.items()
        if v
    ]
    priority = (
        max(mem, key=lambda v: v[1] * v[2] / (v[1] + 2))[0] if mem and max(v[2] for v in mem) > 0 else 0
    )
    return mem, priority, int(np.argmax(methods)), methods.round(4).tolist()


def programs(i):
    pairs = [
        [(5, "div(mean(r,45),std(r,20))"), (2, "neg(mean(r,5))")],
        [(1, "lag(mean(r,40),10)"), (3, "neg(std(sub(r,abs(r)),20))")],
        [(4, "neg(div(std(r,10),std(r,45)))"), (5, "sub(rank(mean(r,60)),rank(std(r,30)))")],
        [(5, "div(mean(r,30),mean(abs(r),30))"), (1, "sub(mean(r,40),mean(r,5))")],
    ]
    return [list(x) for x in pairs[i % 4]]


def analyze(e, t, a, b, ideas, context, lag, cache):
    r, mask, full = context

    def path(f):
        if f not in cache:
            raw = target(f, r, mask)
            check(np.isfinite(raw).all())

            def sim(start, end):
                e.folds["_local"] = record(start, end, "local")
                try:
                    o, _ = orders(raw[start - a + 302 : end - a + 302], None, full[start:end])
                    return e.play("_local", o, e.empty)["net"]
                finally:
                    del e.folds["_local"]

            cache[f] = (sim(a - 122, a - 2), sim(a, b), raw[180:300])
        return cache[f]

    q, y, z = path("anchor")
    score = [rating(q, lag)]
    reward = [y * 0]
    trials = []
    for mechanism, f in ideas:
        hist, fwd, raw = path(f)
        similarity = float(np.sum(z * raw) / max(np.linalg.norm(z) * np.linalg.norm(raw), 1e-10))
        ok = bool(
            (np.abs(raw).sum(1) > 0).mean() >= 0.8 and hist.std() > 1e-6 and abs(similarity) < 0.98
        )
        score.append(rating(hist, lag) if ok else np.full(3, -1e6))
        reward.append(fwd - y)
        trials.append(
            dict(
                family=mechanism,
                formula=f,
                eligible=ok,
                cosine=similarity,
                review=float(hist.mean()),
                anchor=float(q.mean()),
                ratings=score[-1].tolist(),
            )
        )
    picks = np.argmax(score, axis=0).tolist()
    return dict(
        marks=e.m.days[a + 2 : b + 2].strftime("%Y-%m-%d").tolist(),
        reward=np.array(reward).tolist(),
        families=[k for k, _ in ideas],
        trials=trials,
        pick=picks,
        anchor_rating=score[0].tolist(),
    )


def learn(mode):
    cfg = spec()
    dry = mode == "dry"
    if not dry:
        publish(O / "design.json", cfg)
    hist = {k: [] for k in ["rule", *ARMS]}
    logs = []
    current = ""
    for i, t in enumerate(SLATE):
        if current != t[:2]:
            current = t[:2]
            e = Engine("dev" if current == "25" else "test")
        a, b = [e.folds[t][k] for k in ["first", "stop"]]
        day = str(e.m.days[a].date())
        mask = e.pack.p.mask
        r = e.pack.fields["returns"]
        lag = BASE.reindex(e.m.days[a - 122 : a - 2].strftime("%Y-%m-%d"))
        # At year-end two signals were excluded by the fold design. No forward or backward filling.
        check(lag.net_bp.notna().sum() >= 115 and (lag.valuation.dropna() < day).all())
        context = (r.iloc[a - 302 : b], mask.iloc[a - 302 : b], mask.to_numpy(bool))
        cache = {}
        analyze(e, t, a, b, [], context, lag.net_bp.values, cache)
        use = lag.net_bp.notna().values
        diag = diagnostics(
            lag[use],
            cache["anchor"][0][use],
            r.iloc[a - 122 : a - 2].where(mask.iloc[a - 122 : a - 2]).iloc[use],
        )
        mem, preferred, _, _ = summarize(hist["evolve"], day)
        jobs = [
            dict(
                role="replace",
                seed=(i * 37 + 11) % 97,
                diag=[] if k == "plain" else diag,
                memory=mem if k == "evolve" else [],
                priority=preferred if k == "evolve" else 0,
            )
            for k in ARMS
        ]
        for p in jobs:
            build(p)
        if dry:
            ans = {k: programs(i) for k in ARMS}
        else:
            publish(D / f"job{i}.json", jobs)
            if mode == "first":
                return
            p = D / f"reply{i}.json"
            if mode == "worker":
                for _ in range(2400):
                    if p.exists():
                        break
                    time.sleep(0.5)
            ans = parse(p.read_bytes())
        rec = dict(
            t=t,
            day=day,
            known=str(lag.valuation.dropna().max()),
            diag=diag,
            memory=mem,
            priority=preferred,
            groups={},
            selected={},
        )
        for k in ["rule", *ARMS]:
            ideas = programs(i) if k == "rule" else ans[k]
            _, _, method, values = summarize(hist[k], day)
            h = analyze(e, t, a, b, ideas, context, lag.net_bp.values, cache)
            hist[k].append(h)
            rec["groups"][k] = dict(**h, method=method, values=values)
            for name in [n for n in NAMES if n.split("_")[0] == k]:
                j = method if name == "evolve" or name.endswith("_update") else 0
                idx = h["pick"][j]
                rec["selected"][name] = dict(
                    method=METHODS[j], index=idx, formula=ideas[idx - 1][1] if idx else "anchor"
                )
        logs.append(rec)
        print(t, day, rec["selected"]["evolve"]["method"], flush=True)
    if not dry:
        publish(D / "research.json", logs)
    return logs
