"""Choose the third edit from the visible second generation. Never screen a fourth formula."""

from pathlib import Path

import numpy as np
import pandas as pd
from archive_d4 import POOLS, load
from bank56 import buffered, score_target
from book_d5 import ROOT, Engine, check, file_hash, old
from fe_memory.base import digest, seal
from protocol_d3 import hard

from factor_evolution.library.portfolios import plan_id, recipe
from factor_evolution.search.contracts import canonical


def choose(x):
    if x["coverage"] < 0.8 or "data" in x["veto"]:
        return "support"
    if x["risk"] > 0.08 or "dd" in x["veto"]:
        return "style"
    if x["turn"] > 0.055:
        return "smooth"
    if x["blocks"] <= 1 and x["direct"] < 0:
        return "relative"
    return "inherit"


def transform(x, op, momentum, mask, industry, styles):
    src = x.where(mask)
    if op == "smooth":
        out = src.ewm(span=5, adjust=False).mean().where(src.notna())
    elif op == "support":
        # Explicit dual input. Unsupported stocks use a separate observable score.
        out = src.where(src.notna(), momentum).where(mask)
    elif op == "relative":
        out = 0.6 * src + 0.4 * momentum
    else:
        check(op == "style")
        out = src.copy()
    v = out.to_numpy(copy=True)
    if op != "smooth":
        for i in range(len(v)):
            ok = np.isfinite(v[i])
            if ok.sum() < 12:
                continue
            _, ids = np.unique(industry[i, ok], return_inverse=True)

            def within(r, ids=ids):
                return r - (np.bincount(ids, weights=r) / np.bincount(ids))[ids]

            u = within(v[i, ok])
            a = np.column_stack([within(c) for c in styles[i, ok].T])
            resid = u - a @ np.linalg.solve(a.T @ a + 5 * np.eye(a.shape[1]), a.T @ u)
            v[i, ok] = resid
    return canonical(pd.DataFrame(v, index=x.index, columns=x.columns).rank(axis=1, pct=True))


def add(e, key, p, momentum, cut):
    parent, op = key.rsplit("/", 1)
    e.get(parent)
    b = e.bank
    src = b.nodes[parent]
    desc = dict(source=src["id"], operation=op, implementation="5D.5-v1", version=1)
    uid = digest(desc)
    plan = recipe([b.p.fixed, uid])

    def prefix(n):
        return transform(
            b.scores[parent].iloc[:n],
            op,
            momentum.iloc[:n],
            b.p.mask.iloc[:n],
            p["industry"][:n],
            p["style"][:n],
        )

    y = prefix(len(b.p.mask))
    check(y.iloc[:cut].equals(prefix(cut)))
    b.nodes[key] = dict(
        id=uid,
        alias=src["alias"],
        family=src["family"],
        plan=plan,
        plan_id=plan_id(plan),
        origin=src["plan_id"],
        depth=src["depth"] + 1,
        transform=desc,
    )
    b.scores[key] = b.p.scores[uid] = y
    e.get(key)


def train_target(e, k, start, stop):
    # Historical scores are published before the return label. No ex-post sign flips.
    e.get(k)
    p = e.bank.p
    x = p.score(e.bank.nodes[k]).where(p.mask)
    score = buffered(x, start, stop, 0.05)
    return score_target(score, p.mask).iloc[start:stop].to_numpy()


def prepare():
    from book_d5 import arrays

    rows = load()
    paths = old()
    ROOT.mkdir(exist_ok=True, parents=True)
    meta = []
    for sample in ("dev", "test"):
        e = Engine(sample)
        p = arrays(e)
        mom = canonical(
            e.pack.fields["returns"]
            .rolling(60, min_periods=40)
            .sum()
            .shift(5)
            .where(e.pack.p.mask)
            .rank(axis=1, pct=True)
        )
        for t, f in e.folds.items():
            r = next(u for u in rows if u["t"] == t)
            keys = r["paths"][POOLS["LM"]]
            parent = r["items"][keys[1]]
            action = choose(parent)
            child = keys[2] if action == "inherit" else keys[1] + "/" + action
            a = f["review"][0][0]
            b = f["cut"]
            check(b + 1 < f["first"] and a > 20)
            start = a - 16
            parts = {"base": [], "champ": paths["Champion", t], "lm": paths["LM_cap", t]}
            z = [r["items"][k] for k in keys[:2]]
            if action == "inherit":
                x = r["items"][child]
            else:
                if child not in e.bank.nodes:
                    add(e, child, p, mom, b)
                s = e.getscore(t, child)
                x = dict(
                    key=child,
                    coverage=float(e.bank.info(child, f["search"])["coverage"]),
                    risk=float(s["risk"]),
                    turn=float(s["turn"]),
                    cap=float(s["cap"]),
                    veto=s["veto"],
                    review=float(s["review"]),
                    direct=float(s["parent_review"]),
                    blocks=int(s["parent_blocks"]),
                )
            z.append(x)
            fields = "key coverage risk turn cap veto review direct blocks".split()
            items = [{k: c[k] for k in fields} for c in z]
            check(len(set(c["key"] for c in items)) == 3)
            for j, c in enumerate(items):
                parts["g" + str(j + 1)] = [(c["key"], min(0.35, c["cap"]))] if not hard(c) else []
            tape = {}
            trained = {}
            for name, alloc in parts.items():
                tape[name] = e.orders(t, alloc)
                for k in ["B0"] + [u[0] for u in alloc]:
                    if k not in trained:
                        trained[k] = train_target(e, k, start, b)
                review = (1 - sum(w for k, w in alloc)) * trained["B0"]
                for k, w in alloc:
                    review += w * trained[k]
                tape["train_" + name] = review * e.trend[start:b, None]
            check(
                all(
                    np.isfinite(v).all()
                    and (
                        len(v) == b - start
                        if k.startswith("train_")
                        else len(v) == f["stop"] - f["first"]
                    )
                    for k, v in tape.items()
                )
            )
            path = ROOT / (t + ".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    check(all(np.array_equal(saved[k], v) for k, v in tape.items()))
            else:
                np.savez_compressed(path, **tape)
            meta.append(
                dict(
                    i=r["i"],
                    t=t,
                    fold=r["fold"],
                    first=r["first"],
                    maturity=r["maturity"],
                    cut=b,
                    start=start,
                    action=action,
                    items=items,
                    original=keys[2],
                    alloc={k: [list(u) for u in v] for k, v in parts.items()},
                    sha=file_hash(path),
                )
            )
            print(t, action, x["veto"], flush=True)
        del e
    seal(ROOT / "tasks.json", dict(source=file_hash(Path(__file__)), tasks=meta))
