"""Fixed research budgets, nested allocation ablations and same-inventory accounting."""

from pathlib import Path

import numpy as np
import pandas as pd
from execution_d2 import smooth
from fit_d3 import dataset
from live_d3 import decoded, results
from protocol_d3 import hard
from run5d import save_daily
from study_d3 import PRIOR, ROOT, Engine, check, file_hash, files, read, seal

ARMS = {
    "Champion": ("Wide", "core", "split"),
    "Repeat": ("Conditional", "core", "split"),
    "Trial": ("Conditional", "trial", "split"),
    "Logit": ("Conditional", "logit", "split"),
    "Ridge": ("Conditional", "ridge", "split"),
    "Neighbors": ("Conditional", "knn", "split"),
    "Trees": ("Conditional", "tree", "split"),
    "Learned": ("Conditional", "mix", "split"),
    "WideLearned": ("Wide", "mix", "split"),
    "Scale": ("Conditional", "scale", "split"),
    "Instant": ("Conditional", "scale", "instant"),
    "Adaptive": ("Conditional", "scale", "adaptive"),
    "ChampionAdaptive": ("Wide", "core", "adaptive"),
    "Model": ("Conditional", "model", "adaptive"),
    "ModelSplit": ("Conditional", "model", "split"),
}


def design():
    files()
    return dict(
        phase="5D.3",
        primary="Model",
        fallback="Adaptive",
        reference="Champion",
        budget=108,
        seen=True,
        arms={k: list(v) for k, v in ARMS.items()},
        probes=6,
        minimum=18,
        fee=5,
        stress=10,
        input={k: file_hash(ROOT / (k + ".json")) for k in ["pools", "forecast", "trees"]},
        code={
            k: file_hash(Path(__file__).with_name(k + ".py"))
            for k in ["study_d3", "fit_d3", "trees_d3", "portfolio_d3", "protocol_d3", "live_d3"]
        },
    )


def pred():
    q = read(ROOT / "forecast.json")
    trees = read(ROOT / "trees.json")
    check(trees["data"] == q["data"] == file_hash(ROOT / "pools.json"))
    return {
        (r["pool"], r["t"], r["key"]): dict(r, tree=p)
        for r, p in zip(q["pred"], trees["pred"], strict=True)
    }


def merit(m, z, v):
    if m == "trial":
        return z["legacy"] / 4
    if m in ("logit", "knn", "tree"):
        return (v[m] - 0.5) * 4
    if m == "ridge":
        return v["ridge"] / 14
    return (
        (v["prob"] - 0.5) * 3
        + v["expected"] / 22
        - 0.02 * v["loss"]
        + 0.08 * np.clip(z["legacy"], -2, 2)
    )


def allowed(z, parts, items):
    if hard(z) or z["key"] in parts or len(parts) >= 3:
        return False
    for k in parts:
        s = items[k]
        if s["family"] == z["family"] or not abs(np.corrcoef(s["series"], z["series"])[0, 1]) <= 0.55:
            return False
    return True


def allocate(r, method, fc, history, vote=None):
    cand = r["candidates"]
    base = dict(r["base"])
    items = {**r["extras"], **{z["key"]: z for z in cand}}
    trace = dict(vote=vote, selected="", pilot=0.0, scaled=0, reason="core")
    if method == "core":
        return base, trace
    flexible = method in ("scale", "model")
    for k in list(base) if flexible else []:
        same = [x for x in history if x["key"] == k]
        if same and same[-1]["y"] < 0 and same[-1]["pilot_live"] < 0 and same[-1]["held"]:
            base[k] = max(0.05, base[k] * 0.5)
            trace["scaled"] += 1
    menu = []
    for z in cand:
        if not allowed(z, base, items):
            continue
        k = z["key"]
        v = fc[r["pool"], r["t"], k]
        check(v["last"] < r["first"])
        if v["n"] < 18 and method != "trial":
            continue
        score = merit(method, z, v)
        if method == "trial" and z["review"] <= 0 and z["direct"] <= 0:
            continue
        if method != "trial" and score < -0.15:
            continue
        if z["veto"] and (method == "trial" or score < 0.15):
            continue
        menu.append((vote == z["slot"], float(score), k, v))
    left = 0.5 - sum(base.values())
    if not menu or left < 0.05:
        trace["reason"] = "guard"
        return base, trace
    preferred, score, k, v = max(menu, key=lambda x: x[:3])
    weight = 0.075
    if flexible:
        # Scale only after a prior funded observation had a positive realized contribution.
        past = [x for x in history if x["key"] == k and x["held"]]
        confirmed = bool(past and past[-1]["pilot_live"] > 0 and past[-1]["y"] > 0)
        weight = (0.15 if confirmed else 0.075) + 0.05 * max(0, min(1, score))
        if items[k]["veto"]:
            weight = min(weight, 0.05)
        if v["loss"] > 15:
            weight = min(weight, 0.075)
    amount = min(float(weight), left, items[k]["cap"])
    if amount >= 0.05:
        base[k] = amount
        trace.update(selected=k, pilot=amount, reason="model" if preferred else "local")
    return base, trace


def execute(eng, r, alloc, state, speed):
    t = r["t"]
    fold = r["fold"]
    f = eng.folds[t]
    mask = eng.pack.p.mask.iloc[f["first"] : f["stop"]].fillna(False).to_numpy(dtype=bool)
    old, prior = state.get(fold, (eng.empty, None))
    keys = [z["key"] for z in r["candidates"]]

    def play(d):
        target = eng.orders(t, list(d.items()))
        if speed == "split":
            orders = smooth(target, target[0] if prior is None else prior, mask)
        else:
            orders = target
        return eng.play(t, orders, old), target[-1]

    y, tail = play(alloc)
    net = float(y["net"].sum())
    state[fold] = y["end"], tail

    def delta(removed):
        if not removed:
            return 0.0
        keep = play({k: w for k, w in alloc.items() if k not in removed})[0]
        return net - float(keep["net"].sum())

    oldkeys = set(alloc) - set(keys)
    lift = delta(set(alloc))
    reuse = delta(oldkeys)
    details = []
    for z in r["candidates"]:
        k = z["key"]
        details.append(
            dict(
                key=k,
                slot=z["slot"],
                y=z["y"],
                cost=z["cost"],
                maturity=r["maturity"],
                held=k in alloc,
                weight=alloc.get(k, 0.0),
                pilot_live=delta({k}) if k in alloc else 0.0,
            )
        )
    row = dict(
        net=net,
        traded=float(y["traded"].sum()),
        keys="|".join(alloc),
        weights="|".join(str(w) for w in alloc.values()),
        active=int(bool(alloc)),
        old=int(bool(oldkeys)),
        lift=lift,
        reuse=reuse,
        error=int(lift < -1e-7),
        loss=max(0.0, -lift),
        reuse_error=int(reuse < -1e-7),
        reuse_loss=max(0.0, -reuse),
    )
    return row, details, y


def speeds():
    # The trading speed decision uses only the last six settled benchmark periods.
    data = pd.read_csv(PRIOR / "decisions.csv")
    chosen = {}
    for r in dataset():
        if r["pool"] != "Wide":
            continue
        hist = data[(data.maturity < r["first"]) & data.arm.isin(["BufferTrend", "BufferTrend_X"])]
        wide = hist.pivot(index="i", columns="arm", values="net").tail(6)
        advantage = float((wide.BufferTrend_X - wide.BufferTrend).sum()) if len(wide) else 0.0
        chosen[r["t"]] = dict(
            tape="instant" if len(wide) >= 3 and advantage < -10 else "split",
            basis=advantage,
            asof=int(hist.maturity.max()) if len(hist) else -1,
        )
    return chosen


def run(kind):
    check(design() == read(ROOT / "design.json"))
    ids = []
    gate = False
    if kind == "model":
        ids, b = results()
        gate = b["gate"]
    names = [n for n, (p, m, s) in ARMS.items() if (m == "model") == (kind == "model")]
    pools = {(r["t"], r["pool"]): r for r in dataset()}
    fc = pred()
    policy = speeds()
    labels = {n: [] for n in names}
    books = {n: {} for n in names}
    daily = []
    decisions = []
    funding = []
    for sample in ["dev", "test"]:
        eng = Engine(sample)
        for t in eng.folds:
            for name in names:
                pool, method, schedule = ARMS[name]
                r = pools[t, pool]
                i = r["i"]
                evidence = [v for v in labels[name] if v["maturity"] < r["first"]]
                hint = decoded(ids, i) if gate else None
                positions, trace = allocate(r, method, fc, evidence, hint)
                check(
                    len(positions) <= 3
                    and sum(positions.values()) <= 0.500001
                    and all(0 < w <= 0.350001 for w in positions.values())
                )
                speed = schedule
                if schedule == "adaptive":
                    cost = sum(
                        w * z["turn"]
                        for z in r["candidates"]
                        for k, w in positions.items()
                        if k == z["key"]
                    )
                    fresh = sum(
                        w * (z["recent"] - z["review"])
                        for z in r["candidates"]
                        for k, w in positions.items()
                        if k == z["key"]
                    )
                    speed = "split" if cost > 0.01 else "instant" if fresh > 0.75 else policy[t]["tape"]
                row, details, y = execute(eng, r, positions, books[name], speed)
                save_daily(daily, eng, t, name, y)
                meta = dict(arm=name, t=t, i=i, pool=pool)
                decisions.append(
                    dict(
                        **meta,
                        **trace,
                        **row,
                        **policy[t],
                        speed=speed,
                        first=r["first"],
                        latest=max((v["maturity"] for v in evidence), default=-1),
                    )
                )
                labels[name].extend(details)
                funding.extend(dict(**meta, **v) for v in details)
        del eng
    if "Champion" in names:
        saved = pd.read_csv(PRIOR / "daily.csv")
        check(
            np.allclose(
                [v["net_bp"] for v in daily if v["arm"] == "Champion"],
                saved[saved.arm == "WideE_X"].net_bp,
                atol=1e-7,
                rtol=0,
            )
        )
    seal(ROOT / (kind + ".json"), dict(daily=daily, decisions=decisions, funding=funding))
    print(kind, len(daily))
