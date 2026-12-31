"""Registered same-slate decisions and daily restricted executions."""

from pathlib import Path

import numpy as np
import pandas as pd
from allocator_d5 import allocate, choose_horizon, cohorts, fixed_book, hedge
from book_d5 import IND, OUT, PRIOR, ROOT, Engine, arrays, check, file_hash, old, read
from fe_memory.base import seal
from run5d import save_daily


def arms():
    table = {}
    for name, src in [
        ("Base", "base"),
        ("Champion", "champ"),
        ("LM", "lm"),
        ("Edit", "g3"),
        ("Value", "value"),
    ]:
        for mode in ("none", "industry", "beta", "both", "half", "strength"):
            table[name + ("_" + mode if mode != "none" else "")] = [src, mode, "fixed"]
        for mode in ("none", "both"):
            key = name + ("_" + mode if mode != "none" else "")
            for hz in ["rolling", "cohort"]:
                table[key + "_" + hz] = [src, mode, hz]
    return table


def spec():
    paths = [Path(__file__).with_name(k + "_d5.py") for k in ["edit", "book", "policy", "allocator"]]
    return dict(
        phase="5D.5",
        seen=True,
        slots=108,
        primary="Value_both_cohort",
        references=["Champion", "LM"],
        plans=arms(),
        candidate_rule="reuse G1/G2; choose only one G3 before observing it",
        test="higher total net than both, 2025 positive, lower maximum DD and fees than both, ex-best positive",
        fees=[0, 5, 10],
        hashes={
            str(k): file_hash(k)
            for k in paths + [IND, ROOT / "tasks.json", PRIOR / "probe_manifest.json"]
        },
    )


def tasks():
    obj = read(ROOT / "tasks.json")
    check(obj["source"] == file_hash(Path(__file__).with_name("edit_d5.py")))
    check(len(obj["tasks"]) == 36)
    return {r["t"]: r for r in obj["tasks"]}


def readtape(r):
    file = ROOT / (r["t"] + ".npz")
    check(file_hash(file) == r["sha"])
    with np.load(file, allow_pickle=False) as f:
        return dict(f)


def blend(tape, w, pre):
    return (1 - w.sum()) * tape[pre + "base"] + sum(
        w[j] * tape[pre + "g" + str(j + 1)] for j in range(3)
    )


def history_inputs(e, p, r):
    start, cut = r["start"], r["cut"]
    check(cut + 1 < r["first"])
    growth = e.m.growth[start + 2 : cut + 2].copy()
    for d, seq in e.m.exchanges.items():
        if start + 2 <= d < cut + 2:
            for src, _, factor in seq:
                growth[d - start - 2, src] = factor
    return p["mask"][start:cut], growth


def run():
    rows = tasks()
    old()
    seal(OUT / "design.json", spec())
    states = {}
    shadow = {}
    past = []
    daily = []
    plans = []
    fit = []
    hzlog = []
    for sample in ("dev", "test"):
        e = Engine(sample)
        p = arrays(e)
        mom = e.pack.fields["returns"].rolling(60, min_periods=40).sum().shift(5)
        mom = (mom.where(e.pack.p.mask).rank(axis=1, pct=True) * 2 - 1).fillna(0.0).to_numpy()
        for t, f in e.folds.items():
            r = rows[t]
            tape = readtape(r)
            i, j = f["first"], f["stop"]
            check(i == r["first"] and j + 1 == r["maturity"])
            mask = p["mask"][i:j]
            train_mask, growth = history_inputs(e, p, r)
            view = {k: v for k, v in tape.items() if k.startswith("train_")}
            weights, forecasts = allocate(r, view, train_mask, growth, past)
            check(min(weights) >= 0 and weights.sum() <= 1.0000001)
            view["train_value"] = blend(view, weights, "train_")
            tape["value"] = blend(tape, weights, "")
            lengths = {}
            for src in ("base", "champ", "lm", "g3", "value"):
                n, stats = choose_horizon(view["train_" + src], train_mask, growth)
                lengths[src] = n
                hzlog.append(dict(t=t, source=src, first=i, last=r["cut"] + 1, n=n, **stats))
            cache = {}
            for a, (src, mode, hz) in arms().items():
                if (src, mode) not in cache:
                    cache[src, mode] = np.array(
                        [
                            hedge(
                                z, p["mask"][day], p["industry"][day], p["style"][day], mode, mom[day]
                            )
                            for day, z in enumerate(tape[src], i)
                        ]
                    )
                target = cache[src, mode]
                n = 5 if hz == "fixed" else lengths[src]
                key = a, f["fold"]
                before, tail = states.get(key, (e.empty, None))
                fun = cohorts if hz == "cohort" else fixed_book
                orders, tail = fun(target, tail, mask, n)
                y = e.play(t, orders, before)
                states[key] = (y["end"], tail)
                save_daily(daily, e, t, a, y)
                plans.append(
                    dict(
                        t=t,
                        arm=a,
                        source=src,
                        risk=mode,
                        horizon=hz,
                        n=n,
                        year=e.m.days[i].year,
                        first=i,
                        asof=r["cut"] + 1,
                        action=r["action"] if src in ("g3", "value") else "",
                        net=float(y["net"].sum()),
                        fee=float(y["traded"].sum() * 5),
                        active_weight=sum(
                            weights[l] * sum(w for k, w in r["alloc"]["g" + str(l + 1)])
                            for l in range(3)
                        )
                        if src == "value"
                        else sum(w for k, w in r["alloc"][src]),
                    )
                )
            # Standardized five-day counterfactuals share opening holdings and last B0 targets.
            before, tail = shadow.get(f["fold"], (e.empty, None))

            def trial(x, before=before, tail=tail, t=t, mask=mask, e=e):
                orders, last = fixed_book(x, tail, mask, 5)
                return e.play(t, orders, before), last

            base, tail2 = trial(tape["base"])
            shadow[f["fold"]] = base["end"], tail2
            for idx, h in enumerate(forecasts):
                outcome, _ = trial(tape["g" + str(idx + 1)])
                h.update(y=float((outcome["net"] - base["net"]).sum()), fraction=float(weights[idx]))
                if h["eligible"]:
                    past.append(h)
                fit.append(h)
            print(t, flush=True)
        del e
    df = pd.DataFrame(daily)
    d = pd.read_csv(PRIOR / "probe_daily.csv")
    for a, b in [("Champion", "Champion_5"), ("LM", "LM_cap_5"), ("Base", "CashCore_5")]:
        prev = d[d.arm == b].set_index("signal")
        now = df[df.arm == a].set_index("signal")
        cols = ["net_bp", "gross_bp", "traded"]
        check(prev.index.equals(now.index) and np.allclose(now[cols], prev[cols], atol=1e-7, rtol=0), a)
    seal(ROOT / "run.json", dict(spec=spec(), daily=daily, decisions=plans, forecast=fit, cycles=hzlog))
    print(len(daily), "matched three references")
