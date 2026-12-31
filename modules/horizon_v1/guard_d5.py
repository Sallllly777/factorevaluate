"""Exploratory risk controls applied identically to each research path."""

import sys

sys.path[:0] = ["tools", "modules/profit_v1"]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from pathlib import Path

import numpy as np
import pandas as pd
from allocator_d5 import choose_horizon, cohorts, fixed_book, hedge
from book_d5 import OUT, ROOT, Engine, arrays, check, file_hash, read
from policy_d5 import blend, history_inputs, readtape, save_daily, seal, spec, tasks


def context(e, p):
    ret = e.pack.fields["returns"].where(e.pack.p.mask)
    bench = ret.mean(axis=1)
    x = ret.rolling(60, min_periods=40).sum().shift(1)
    rank = x.where(e.pack.p.mask).rank(axis=1, pct=True).fillna(0.5).to_numpy()
    # 60-day and 120-day relative industry trends available before the signal.
    ind = p["industry"]
    sec = np.full(ind.shape, np.nan)
    for i in range(len(ind)):
        r = ret.iloc[i].to_numpy()
        good = np.isfinite(r)
        ids = ind[i] + 1
        count = np.bincount(ids[good], minlength=ids.max() + 1)
        rr = np.bincount(ids[good], weights=r[good], minlength=len(count))
        sec[i] = (rr / np.maximum(count, 1))[ids] - np.nan_to_num(bench.iloc[i])
    fast = pd.DataFrame(sec).rolling(60).sum().shift(1).fillna(0.0).to_numpy()
    slow = pd.DataFrame(sec).rolling(120).sum().shift(1).fillna(0.0).to_numpy()
    up = bench.rolling(120).sum().shift(1).gt(0).to_numpy()
    return rank, fast, slow, up


def balanced(w, budget):
    out = w.copy()
    limit = min(np.maximum(side * v, 0).sum() for side in [-1, 1] for v in (w, budget))
    for side in [-1, 1]:
        m = w * side > 0
        out[m] *= limit / max(1e-12, abs(w[m]).sum())
    return out


def control(w, mode, m, ind, style, rank, fast, slow, up):
    if mode == "none":
        return w
    if mode == "rally":
        return hedge(w, m, ind, style, "both", rank) if up else w
    if mode == "sector":
        return balanced(np.where((w < 0) & (fast > 0) & (slow > 0), 0.0, w), w)
    if mode == "leaders":
        return balanced(np.where((w < 0) & (rank > 0.8), 0.0, w), w)
    if mode == "persistent":
        return balanced(np.where((w < 0) & (fast > 0) & (slow > 0) & (rank > 0.5), 0.0, w), w)
    if mode == "gradual":
        a = np.maximum(0, np.minimum(fast, slow)) / 0.1
        return balanced(np.where(w < 0, w * (1 - np.minimum(a, 1)), w), w)
    raise ValueError(mode)


def sleeve(target, base, carry, mask, n):
    b, q = carry if carry is not None else (None, None)
    anchor, tail = fixed_book(base, b, mask, 5)
    # Hold the marginal sleeve at its selected age independently of the five-day core.
    delta, nextq = cohorts(target - base, q, mask, n)
    raw = anchor + delta
    return np.array([balanced(w, z) for w, z in zip(raw, target, strict=True)]), (tail, nextq)


def run():
    rows = tasks()
    result = read(ROOT / "run.json")
    check(result["spec"] == spec())
    modes = ["none", "rally", "sector", "leaders", "persistent", "gradual"]
    seal(
        OUT / "explore.json",
        dict(posthoc=True, slots=108, source=file_hash(Path(__file__)), modes=modes),
    )
    daily = []
    decisions = []
    states = {}
    for sample in ("dev", "test"):
        e = Engine(sample)
        p = arrays(e)
        features = context(e, p)
        for t, f in e.folds.items():
            r = rows[t]
            a, b = r["first"], f["stop"]
            tape = readtape(r)
            mask = p["mask"][a:b]
            w = np.array([x["fraction"] for x in result["forecast"] if x["t"] == t])
            tape["value"] = blend(tape, w, "")
            tape["train_value"] = blend(tape, w, "train_")
            tm, growth = history_inputs(e, p, r)
            for src in ["champ", "lm", "g3", "value"]:
                n, _ = choose_horizon(tape["train_" + src] - tape["train_base"], tm, growth)
                for mode in modes:

                    def transform(x, mode=mode, a=a, p=p, features=features):
                        return np.array(
                            [
                                control(
                                    z,
                                    mode,
                                    p["mask"][d],
                                    p["industry"][d],
                                    p["style"][d],
                                    *(s[d] for s in features),
                                )
                                for d, z in enumerate(x, a)
                            ]
                        )

                    target = transform(tape[src])
                    base = transform(tape["base"])
                    for dynamic in [False, True]:
                        arm = src + "_" + mode + ("_sleeve" if dynamic else "")
                        idx = arm, f["fold"]
                        before, prev = states.get(idx, (e.empty, None))
                        if dynamic:
                            orders, last = sleeve(target, base, prev, mask, n)
                        else:
                            orders, last = fixed_book(target, prev, mask, 5)
                        y = e.play(t, orders, before)
                        states[idx] = y["end"], last
                        save_daily(daily, e, t, arm, y)
                        decisions.append(
                            dict(
                                t=t,
                                arm=arm,
                                source=src,
                                risk=mode,
                                horizon="sleeve" if dynamic else "fixed",
                                n=n if dynamic else 5,
                                year=e.m.days[a].year,
                                first=a,
                                asof=r["cut"] + 1,
                                action=r["action"] if src in ("g3", "value") else "",
                                net=float(y["net"].sum()),
                                fee=float(y["traded"].sum() * 5),
                            )
                        )
        del e
    df = pd.DataFrame(daily)
    for src, ref in [("champ", "Champion"), ("lm", "LM"), ("value", "Value"), ("g3", "Edit")]:
        check(
            np.allclose(
                df[df.arm == src + "_none"].net_bp,
                [x["net_bp"] for x in result["daily"] if x["arm"] == ref],
                atol=1e-7,
                rtol=0,
            )
        )
    seal(
        ROOT / "explore.json", dict(design=read(OUT / "explore.json"), daily=daily, decisions=decisions)
    )
    print(df.groupby("arm").net_bp.sum().nlargest(8))


if __name__ == "__main__":
    run()
    check(not guard)
