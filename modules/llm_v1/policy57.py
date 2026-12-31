"""Causal allocation with stage-labelled shadow memory and arm-local candidate queues."""

from collections import defaultdict

import numpy as np
import pandas as pd
from bank56 import drawdown
from evolution56 import audit
from expand52 import simulate
from fe_memory.base import FOUR, check, digest, read, seal
from market57 import ROOT
from weights54 import blend, weights

from factor_evolution.search.contracts import START
from factor_evolution.search.generations.engine import STYLES

SPEC = dict(
    main="Mix_LM",
    against=["Buffer", "BufferTrend", "Mix_R", "Mix_RM", "Strict_LM", "Terminal_LM"],
    regime="lag1 equal weighted eligible 60d mean sign,20d sd above prior 120d median",
    replay="settled at stop+1, strictly earlier than first",
    budget=0.5,
    cap=0.35,
    slots=3,
    memory="by operator with family/state bonus and eight-period half-life",
    corr=0.55,
    carry=3,
    execution="one side, cumulative, T+1/T+2, 5bp; 0 and 10 sensitivity",
    horizon="2026-11-30",
)


def regimes(r, mask):
    proxy = r.where(mask).mean(axis=1).shift(1)
    vol = proxy.rolling(20).std()
    state = 2 * proxy.rolling(60).mean().gt(0).astype(int) + vol.gt(
        vol.shift().rolling(120).median()
    ).astype(int)
    return state.rename("state")


def retrieve(rows, first, op, family, state, use_state):
    eligible = [x for x in rows if x["maturity"] < first and x["op"] == op]
    total = 0.0
    mass = 4.0
    for x in eligible:
        w = (
            (1 + int(x["family"] == family))
            * (1 + int(use_state and x["state"] == state))
            * 2 ** (-(first - x["maturity"]) / 160)
        )
        # A pretty training fit that degraded on review earns no extra credit.
        decay = max(0, x["train"] - x["review"])
        total += w * np.clip(0.8 * x["forward"] + 0.2 * x["review"] - 0.1 * decay, -3, 3)
        mass += w
    return float(total / mass), len(eligible), max((x["maturity"] for x in eligible), default=-1)


def score(bank, k, f, state, mem):
    n = f["search"]
    d = bank.info(k, n)
    rv = audit(bank, k, f)
    x = np.asarray(rv["series"])
    blocks = np.array(rv["blocks"])
    regime = int(state.iloc[f["first"]])
    past = np.concatenate([state.iloc[a:b].to_numpy() for a, b in f["review"]])
    match = past == regime
    local = float(x[match].sum() / (match.sum() + 20))
    g = FOUR["gate"]

    def recent(key):
        return pd.concat([bank.days[key].iloc[a - START : b - START] for a, b in f["review"]])

    base = recent("B0")
    z = recent(k)
    risk = max(float((z[s + "_abs"] - base[s + "_abs"]).mean()) for s in STYLES)
    ind = float((z.industry_l1 - base.industry_l1).mean())
    turn = float((z.traded - base.traded).mean())
    # Shrink the marginal sleeve in proportion to the constraint it consumes.
    cap = min(
        SPEC["cap"],
        g["style_abs_add"] / max(0.001, risk, d["risk"]),
        g["industry_l1_add"] / max(0.001, ind),
    )
    veto = []
    if "support" in d["broken"] or "missing" in rv["veto"]:
        veto.append("data")
    if drawdown((base.net_bp + cap * x).to_numpy()) > g["drawdown_ratio"] * drawdown(
        base.net_bp.to_numpy()
    ):
        veto.append("dd")
    if blocks[-1] < -max(1.0, x.std() / np.sqrt(40)) and blocks[-1] < blocks[1]:
        veto.append("reversal")
    if max(blocks) <= 0:
        veto.append("loss")
    if np.std(x) < 1e-6:
        veto.append("duplicate")
    family = bank.nodes[k]["family"]
    op = k.split("/")[-1]
    prior, count, last = retrieve(mem, f["first"], op, family, regime, True)
    plain, _, _ = retrieve(mem, f["first"], op, family, regime, False)
    robust = float(
        0.15 * np.clip(d["edge"], -3, 3)
        + 0.35 * np.median(blocks)
        + 0.25 * rv["edge"]
        + 0.25 * blocks[-1]
        - 0.20 * x.reshape(24, 5).mean(axis=1).std() / np.sqrt(24)
        - 5 * max(0, turn)
    )
    adjustment = 0.45 * (local - float(x.mean()) * match.sum() / (match.sum() + 20))
    return dict(
        key=k,
        op=op,
        family=family,
        state=regime,
        train=d["edge"],
        review=rv["edge"],
        last_block=blocks[-1],
        matched=int(match.sum()),
        conditional=local,
        robust=robust,
        shift=float(adjustment),
        prior=prior,
        plain=plain,
        read=count,
        last_read=last,
        cap=cap,
        veto="|".join(veto),
        risk=risk,
        turn=turn,
        series=x,
    )


def select(rows, method):
    state = method in ("State", "Memory", "Mix")
    memory = method in ("NoState", "Memory", "Mix")

    def value(r):
        return r["robust"] + state * r["shift"] + 0.6 * memory * (r["prior"] if state else r["plain"])

    left = SPEC["budget"]
    used = []
    for r in sorted(rows, key=lambda r: (-value(r), r["key"])):
        v = value(r)
        if r["veto"] or v <= 0:
            continue
        if any(s["family"] == r["family"] for s in used):
            continue
        corr = max((abs(np.corrcoef(s["series"], r["series"])[0, 1]) for s in used), default=0.0)
        if not corr <= SPEC["corr"]:
            continue
        w = min(left, r["cap"], 0.15 + 0.2 * min(1, v / 2))
        if w < 0.05:
            continue
        used.append(dict(r, weight=w, score=v, corr=corr))
        left -= w
        if method != "Mix" or len(used) >= SPEC["slots"]:
            break
    return used


def evaluate(sample, bank, folds, cal, market, plans, history, fees, code):
    p = bank.p
    state = regimes(market.fields["returns"], p.mask)
    raw = simulate(bank.data, p, p.target(None), START, p.stop)
    trend = (0.5 + 0.5 * raw.net_bp.shift(2).rolling(60).mean().gt(0).astype(float)).rolling(5).mean()
    memory = {arm: [] for arm in ("R", "RM", "LM")}
    queue = defaultdict(list)
    if sample == "test":
        prev = read(ROOT / "dev.json")
        check(prev["policy"] == code["policy57.py"])
        memory = prev["memory"]
        for rows in list(history.values())[-SPEC["carry"] :]:
            for arm, r in rows.items():
                queue[arm].append(list(r["stats"]))
    choices = []
    scores = []
    paths = defaultdict(list)
    cache = {}
    isolated = {}
    old_fold = None
    for t, f in folds.items():
        a, b = f["first"], f["stop"]
        cut, start, end = cal[f["fold"]]
        if f["fold"] != old_fold:
            old_fold = f["fold"]
            cache.clear()
        isolated.clear()

        def target(k, band=0.05, start=start, end=end, cut=cut, a=a, b=b):
            if (k, band) not in cache:
                node = bank.nodes[k]
                cache[k, band] = p.execute(node, cut, start, "dynamic", band)[0].iloc[start:end].copy()
                if node:
                    p.targets.pop(node["plan_id"], None)
            return cache[k, band].iloc[a - start : b - start]

        def account(k, a=a, b=b, target=target):
            if k not in isolated:
                isolated[k] = simulate(bank.data, p, target(k), a, b).net_bp
            return isolated[k]

        base = target("B0")
        ref = account("B0")
        scale = trend.loc[base.index]
        check((raw.valuation.shift(2).loc[base.index] <= base.index).all())
        paths["B0"].append(target("B0", 0))
        paths["Buffer"].append(base)
        paths["BufferTrend"].append(base.mul(scale, axis=0))
        for arm, r in plans[t].items():
            current = list(r["stats"])
            pool = list(
                dict.fromkeys(current + [z for row in queue[arm][-SPEC["carry"] :] for z in row])
            )
            rows = [score(bank, k, f, state, memory[arm]) for k in pool]
            for v in rows:
                check(v["last_read"] < a)
                scores.append(
                    dict(
                        period=t,
                        arm=arm,
                        current=v["key"] in current,
                        first=a,
                        **{k: x for k, x in v.items() if k != "series"},
                    )
                )
            best = r["best"]
            strict = base
            if best:
                w = weights(account(best) - ref, r["stats"][best]["audit"]["series"])
                strict = blend(base, target(best), [z["weight"] for z in w])
            orders = {
                "Strict": strict,
                "Terminal": target(current[-1]),
                "First": target(current[0]),
                "Fixed": blend(base, target(current[-1]), 0.35),
            }
            for method in ("Robust", "State", "NoState", "Memory", "Mix"):
                use = select(rows, method)
                total = sum(z["weight"] for z in use)
                order = base * (1 - total)
                for z in use:
                    order = order + z["weight"] * target(z["key"])
                orders[method] = order
                choices.append(
                    dict(
                        period=t,
                        arm=arm,
                        method=method,
                        state=int(state.iloc[a]),
                        total=total,
                        n=len(use),
                        old=sum(z["key"] not in current for z in use),
                        keys="|".join(z["key"] for z in use),
                        weights="|".join(str(z["weight"]) for z in use),
                        corr=max((z["corr"] for z in use), default=0),
                    )
                )
            for method, order in orders.items():
                name = method + "_" + arm
                paths[name].append(order)
                if method in ("Strict", "Terminal", "Mix"):
                    paths[name + "_Trend"].append(order.mul(scale, axis=0))
            # Record shadow outcomes after selection. A later lookup requires actual T+2 maturity.
            for v in rows[: len(current)]:
                k = v["key"]
                parent = k.rsplit("/", 1)[0]
                diff = account(k) - ref
                memory[arm].append(
                    dict(
                        period=t,
                        child=k,
                        op=v["op"],
                        family=v["family"],
                        state=v["state"],
                        train=v["train"],
                        review=v["review"],
                        forward=float(diff.mean()),
                        maturity=b + 1,
                        parent_bp=float((account(k) - account(parent)).sum()),
                        buffer_bp=float(diff.sum()),
                    )
                )
            queue[arm].append(current)
        print("Closed", t, flush=True)
    record = dict(memory=memory, policy=code["policy57.py"], spec=digest(SPEC))
    seal(ROOT / (sample + ".json"), record)
    from report57 import report

    report(sample, bank, folds, cal, paths, choices, scores, memory, fees, code)
