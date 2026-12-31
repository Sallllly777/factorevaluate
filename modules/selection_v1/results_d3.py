"""Rolling forecast calibration, same-book capture and paired daily path tests."""

from pathlib import Path

import numpy as np
import pandas as pd
from bank56 import drawdown
from live_d3 import decoded, jobs, results
from portfolio_d3 import dataset, design, pred
from protocol_d3 import jobs as generate
from protocol_d3 import permutations
from report57 import paired
from study_d3 import OUT, PRIOR, ROOT, check, file_hash, read, seal
from transfer_d3 import PLANS


def near(a, b):
    check(np.allclose(a, b, atol=1e-7, rtol=0))


def measure(a, b):
    y = (b > 1e-7).astype(int)
    ranks = a.rank()
    n = y.sum()
    auc = (ranks[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)) if n and n < len(y) else None
    return dict(rho=ranks.corr(b.rank()) if a.nunique() > 1 else None, auc=auc)


def predictions(data, fc):
    result = []
    for r in data:
        for z in r["candidates"]:
            a = fc[r["pool"], r["t"], z["key"]]
            check(a["last"] < r["first"] and r["latest"] < r["first"])
            expected = [h for h in data if h["pool"] == r["pool"] and h["maturity"] < r["first"]]
            check(
                a["n"] == 3 * len(expected)
                and a["last"] == max([q["maturity"] for q in expected], default=-1)
            )
            result.append(
                dict(
                    **a,
                    y=z["y"],
                    legacy=z["legacy"],
                    cost=z["cost"],
                    veto=z["veto"],
                    repeat=z["repeat"],
                )
            )
    table = pd.DataFrame(result)
    perf = []
    for pool, g in table[(table.slot > 1) & (table.n >= 18)].groupby("pool"):
        for sample, x in [("all", g), ("dev", g[g.i < 24]), ("late", g[g.i >= 24])]:
            for k in ["legacy", "base_p", "logit", "ridge", "knn", "tree", "prob", "expected", "loss"]:
                if k in ("ridge", "legacy", "expected", "loss"):
                    brier = None
                else:
                    brier = ((x[k] - (x.y > 1e-7).astype(float)) ** 2).mean()
                val = measure(x[k], x.y if k != "loss" else np.maximum(-x.y, 0))
                mae = (
                    (x[k] - x.y).abs().mean()
                    if k in ("ridge", "expected")
                    else (x[k] - np.maximum(-x.y, 0)).abs().mean()
                    if k == "loss"
                    else None
                )
                perf.append(
                    dict(pool=pool, sample=sample, method=k, n=len(x), brier=brier, mae=mae, **val)
                )
    return result, perf


def comparisons(y, d, x):
    metrics = []
    pairs = []
    prior = pd.read_csv(PRIOR / "daily.csv")
    benchmarks = [
        "Buffer",
        "BufferTrend",
        "WideFixed_X",
        "Mix_R_Trend",
        "Mix_RM_Trend",
        "Terminal_R_Trend",
        "Terminal_LM_Trend",
    ]
    near(y[y.arm == "Champion"].net_bp, prior[prior.arm == "WideE_X"].net_bp)
    daily = pd.concat([y, prior[prior.arm.isin(benchmarks)]])
    for sample, left, right in [("all", 0, 36), ("dev", 0, 24), ("late", 24, 36)]:
        sub = d[d.i.between(left, right - 1)]
        paths = {
            k: v.set_index("signal").sort_index()
            for k, v in daily[daily.period.isin(sub.t)].groupby("arm")
        }
        for name, z in paths.items():
            fee = z.traded.sum() * 5
            row = dict(
                sample=sample,
                arm=name,
                kind="archived"
                if name in benchmarks
                else "diagnostic"
                if name in PLANS
                else "registered",
                net=z.net_bp.sum(),
                gross=z.gross_bp.sum(),
                fees=fee,
                stress=z.net_bp.sum() - fee,
                dd=drawdown(z.net_bp),
                days=len(z),
                break_even=z.gross_bp.sum() / z.traded.sum(),
            )
            if name not in benchmarks:
                h = sub[sub.arm == name]
                trials = x[(x.arm == name) & (x.slot > 1) & x.i.between(left, right - 1)]
                check(len(trials) == 2 * len(h))
                good = trials.y > 1e-7
                admitted = trials.held
                hits = int((good & admitted).sum())
                row.update(
                    slots=len(h) * 3,
                    admitted=admitted.sum(),
                    positive=good.sum(),
                    captured=hits,
                    recall=hits / max(1, good.sum()),
                    precision=hits / admitted.sum() if admitted.sum() else None,
                    positive_live=(trials.pilot_live > 1e-7).sum(),
                    live=trials.pilot_live.sum(),
                    active=h.active.sum(),
                    errors=h.error.sum(),
                    loss=h.loss.sum(),
                    old=h.old.sum(),
                    reuse_errors=h.reuse_error.sum(),
                    reuse_loss=h.reuse_loss.sum(),
                    split=(h.speed == "split").sum(),
                )
            metrics.append(row)
        tests = (
            [(k, "Champion") for k in paths if k != "Champion"]
            + [("Model", k) for k in ["Adaptive", "ModelSplit", *benchmarks]]
            + [
                (k, "Repeat")
                for k in ["Trial", "Logit", "Ridge", "Neighbors", "Trees", "Learned", "Scale"]
            ]
            + [
                ("ModelSplit", "Scale"),
                ("Adaptive", "Scale"),
                ("PairOnly", "LocalOnly"),
                ("Scale", "Learned"),
            ]
        )
        for a, b in tests:
            check(paths[a].index.equals(paths[b].index))
            r = paired(paths[a], paths[b])
            pairs.append(dict(sample=sample, arm=a, ref=b, **r))
    return metrics, pairs


def export(action):
    OUT.mkdir(exist_ok=True, parents=True)
    check(design() == read(ROOT / "design.json") and jobs() == generate())
    ids, bill = results()
    check(bill["stop"] == "completed" and bill["gate"] and len(ids) == 78)
    data = dataset()
    fc = pred()
    sources = [read(ROOT / (k + ".json")) for k in ["controls", "model", "transfer"]]
    check(sources[2]["code"] == file_hash(Path(__file__).with_name("transfer_d3.py")))
    merged = {k: sum([p[k] for p in sources], []) for k in sources[0]}
    y, d, x = (pd.DataFrame(merged[k]) for k in ("daily", "decisions", "funding"))
    check(len(d) == 36 * 24 and len(y) == 696 * 24 and len(x) == 108 * 24)
    check((y.signal < y.entry).all() and (y.entry < y.valuation).all())
    check(
        not y.duplicated(["signal", "arm"]).any()
        and not d.duplicated(["t", "arm"]).any()
        and not x.duplicated(["arm", "t", "slot"]).any()
    )
    near(y.net_bp, y.gross_bp - 5 * y.traded)
    near(y.groupby(["arm", "period"]).net_bp.sum(), d.set_index(["arm", "t"]).sort_index().net)
    check((d.latest < d["first"]).all() and (d["asof"].fillna(-1) < d["first"]).all())
    near(d.loss, (-d.lift).clip(lower=0))
    near(d.reuse_loss, (-d.reuse).clip(lower=0))
    ref = {(v["pool"], v["t"], z["slot"]): z for v in data for z in v["candidates"]}
    for r in x.itertuples():
        z = ref[r.pool, r.t, r.slot]
        check(z["key"] == r.key and z["y"] == r.y and r.held == (r.weight > 0))
    paired_ids = []
    for i in range(36):
        u = d[(d.arm == "Model") & (d.i == i)].iloc[0]
        a, b = ids[6 + 2 * i : 8 + 2 * i]
        pick = decoded(ids, i)
        p, q = [o[k - 1] + 1 if k else None for k, o in zip([a, b], permutations(i), strict=True)]
        check(pick == (p if p == q else None))
        local = d[(d.arm == "Adaptive") & (d.i == i)].iloc[0]
        paired_ids.append(
            dict(
                i=i,
                t=u.t,
                response1=a,
                response2=b,
                slot1=p,
                slot2=q,
                consensus=pick,
                selected=u.selected,
                reason=u.reason,
                changed=(u["keys"], u.weights) != (local["keys"], local.weights),
                picked_gain=ref["Conditional", u.t, pick]["y"] if pick else None,
            )
        )
    forecast, performance = predictions(data, fc)
    summary, pair = comparisons(y, d, x)
    export = dict(
        **merged,
        forecast=forecast,
        accuracy=performance,
        summary=summary,
        pairs=pair,
        permutation=paired_ids,
        pool=[{k: v for k, v in r.items() if k not in ("extras", "candidates")} for r in data],
    )
    files = {}
    for k, rows in export.items():
        path = OUT / (k + ".csv")
        text = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
        if action == "report":
            path.write_text(text, encoding="utf-8-sig")
        else:
            check(path.read_text(encoding="utf-8-sig") == text)
        files[path.name] = file_hash(path)
    for k, v in [("design", design()), ("usage", bill)]:
        seal(OUT / (k + ".json"), v)
        files[k + ".json"] = file_hash(OUT / (k + ".json"))
    seal(OUT / "manifest.json", files)
    print("Verified", len(y), "daily rows,", len(x), "funding decisions,", len(ids), "receipts")
