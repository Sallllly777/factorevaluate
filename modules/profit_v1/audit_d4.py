"""Evaluation only. Paired blocks, fixed denominators, matched-volatility controls."""

import numpy as np
import pandas as pd
from archive_d4 import LOCAL, OUT, REPORT, check, file_hash, load, read, seal
from bank56 import drawdown
from experiment import panel, plans, spec
from report57 import paired
from results_d3 import measure
from value import predict


def score(predictions, rows):
    result = []
    archive = []
    for r in rows:
        for k, z in r["items"].items():
            sources = [a for a, g in r["paths"].items() if k in g]
            archive.append(
                dict(
                    t=r["t"],
                    key=k,
                    cluster=z["cluster"],
                    sources="|".join(sources),
                    uses=sum(g.count(k) for g in r["paths"].values()),
                    first=r["first"],
                    maturity=r["maturity"],
                    y=z["y"],
                    cost=z["cost"],
                )
            )
    fc = pd.DataFrame(predictions).merge(
        pd.DataFrame(archive), on=["t", "key", "first"], validate="many_to_one"
    )
    check(len(fc) == 648 and (fc["last"] < fc["first"]).all())
    old = pd.read_csv(OUT / "forecast.csv")
    old = old[old.pool == "Wide"][["t", "key", "tree", "ridge", "expected"]]
    eligible = set(fc[(~fc.expand) & (fc.n >= 18)].t)
    for (p, e), df in fc[(fc.slot > 1) & fc.t.isin(eligible)].groupby(["pool", "expand"]):
        if p == "Wide":
            df = df.merge(old, on=["t", "key"], validate="one_to_one")
        for sample, v in [("all", df), ("late", df[df.i >= 24]), ("terminal", df[df.slot == 3])]:
            for name, k, b in [
                ("EV", "net", "p"),
                ("prior", "mean", "frequency"),
                ("zero", None, None),
            ] + (
                [("ridge_tree", "ridge", "tree"), ("mix", "expected", None)]
                if p == "Wide" and not e
                else []
            ):
                y = v.y
                s = v[k] if k else pd.Series(0.0, index=v.index)
                result.append(
                    dict(
                        pool=p,
                        expand=e,
                        sample=sample,
                        method=name,
                        n=len(v),
                        mae=(s - y).abs().mean(),
                        rmse=np.sqrt(((s - y) ** 2).mean()),
                        bias=(s - y).mean(),
                        rho=measure(s, y)["rho"],
                        direction=((s > 1e-7) == (y > 1e-7)).mean(),
                        auc=measure(v[b], y)["auc"] if b else None,
                        brier=((v[b] - (y > 1e-7).astype(float)) ** 2).mean() if b else None,
                    )
                )
    return fc, pd.DataFrame(result), pd.DataFrame(archive)


def metrics(d, q, f):
    stats = []
    pairs = []
    for sample, frame in [("all", d), ("early", d[d.fold != "26"]), ("late", d[d.fold == "26"])]:
        by = {a: g.set_index("signal") for a, g in frame.groupby("arm")}
        for a, u in by.items():
            p, m, b, v = plans()[a]
            ref = "CashCore_vol" if v else "CashCore"
            periods = set(u.period)
            dec = q[(q.arm == a) & q.t.isin(periods)]
            h = f[(f.arm == a) & f.t.isin(periods) & (f.slot > 1)]
            pos = h.y > 1e-7
            net = u.net_bp.sum()
            lift = net - by[ref].net_bp.sum()
            capture = int((pos & h.held).sum())
            stats.append(
                dict(
                    arm=a,
                    sample=sample,
                    pool=p,
                    expand=b,
                    vol=v,
                    method=m,
                    days=len(u),
                    net=net,
                    gross=u.gross_bp.sum(),
                    fees=u.traded.sum() * 5,
                    stress=net - u.traded.sum() * 5,
                    dd=drawdown(u.net_bp.to_numpy()),
                    annual_vol=u.net_bp.std() * np.sqrt(252),
                    exposure=u.gross_position.mean(),
                    break_even=u.gross_bp.sum() / u.traded.sum(),
                    lift=lift,
                    retained=lift / (by[p + "_full"].net_bp.sum() - by["CashCore"].net_bp.sum())
                    if p != "Wide" and not v
                    else None,
                    captured=capture,
                    admitted=h.held.sum(),
                    positive=pos.sum(),
                    recall=capture / max(1, pos.sum()),
                    precision=capture / h.held.sum() if h.held.sum() else None,
                    errors=dec.error.sum(),
                    loss=dec.loss.sum(),
                    terminal_weight=dec.terminal.mean(),
                    terminal_used=(dec.terminal > 0).sum(),
                    pnl_worst=u.net_bp.groupby(u.period).sum().min(),
                )
            )
            if sample != "all":
                continue
            refs = ["Champion", "Wide_tree", ref]
            if v:
                refs += ["Champion_vol", "Wide_tree_vol", a.removesuffix("_vol")]
            if p != "Wide":
                refs += [p + "_cap" + ("_vol" if v else ""), p + "_full"]
            if b:
                refs += [p + "_own" + ("_vol" if v else "")]
            if m in ("ev", "risk", "cost", "confirm") and not v and b:
                refs += [
                    p
                    + "_"
                    + dict(
                        ev="fixed" if p == "Wide" else "cap", risk="ev", cost="risk", confirm="cost"
                    )[m]
                ]
            for base in dict.fromkeys(refs):
                if base != a:
                    pairs.append(dict(arm=a, base=base, **paired(u, by[base])))
    return pd.DataFrame(stats), pd.DataFrame(pairs)


def report(cmd):
    data = read(LOCAL / "results.json")
    check(data["design"] == spec() == read(REPORT / "design.json"))
    rows = load()
    preds = read(LOCAL / "forecast.json")
    check(preds == predict(rows))
    fc, accuracy, archive = score(preds, rows)
    daily, q, f = (pd.DataFrame(data[k]) for k in ("daily", "decisions", "funding"))
    daily["fold"] = daily.fold.astype(str)
    check(len(q) == 36 * len(plans()) and len(f) == 3 * len(q) and (q.latest < q["first"]).all())
    check((daily.groupby("arm").size() == 696).all() and not daily.duplicated(["arm", "signal"]).any())
    check(np.allclose(daily.net_bp, daily.gross_bp - 5 * daily.traded, rtol=0, atol=1e-8))
    check((daily.signal < daily.entry).all() and (daily.entry < daily.valuation).all())
    check(
        np.allclose(
            q.set_index(["arm", "t"]).net.sort_index(),
            daily.groupby(["arm", "period"]).net_bp.sum(),
            rtol=0,
            atol=1e-7,
        )
    )
    stats, pairs = metrics(daily, q, f)
    check(len(stats) == len(plans()) * 3)
    full = stats[stats["sample"] == "all"].set_index("arm")
    check(
        abs(full.loc["Champion", "net"] - 531.799464) < 1e-5
        and abs(full.loc["Wide_tree", "net"] - 538.745716) < 1e-5
    )
    audit = []
    late = stats[stats["sample"] == "late"].set_index("arm")
    for a, x in full.iterrows():
        refs = ["Champion", "Wide_tree"]
        if a in refs:
            continue
        u = pairs[(pairs.arm == a) & pairs.base.isin(refs)]
        check(len(u) == 2)
        tests = dict(
            net=x.net > full.loc[refs].net.max(),
            fees=x.fees <= full.loc[refs].fees.min(),
            dd=x.dd <= full.loc[refs].dd.min(),
            late=late.loc[a, "net"] > late.loc[refs].net.max(),
            exbest=u.without_best.min() > 0,
        )
        audit.append(dict(arm=a, **tests, passed=all(tests.values())))
    logs = dict(
        summary=stats,
        pairs=pairs,
        daily=daily,
        decisions=q,
        funding=f,
        accuracy=accuracy,
        forecast=fc,
        archive=archive,
        exposure=panel(),
        gates=pd.DataFrame(audit),
    )
    hashes = {"design.json": file_hash(REPORT / "design.json")}
    for name, df in logs.items():
        path = REPORT / (name + ".csv")
        blob = df.to_csv(index=False, lineterminator="\n").encode("utf8")
        if cmd == "report" and not path.exists():
            path.write_bytes(blob)
        check(path.read_bytes() == blob, name)
        hashes[path.name] = file_hash(path)
    if cmd == "report":
        seal(REPORT / "manifest.json", hashes)
    check(hashes == read(REPORT / "manifest.json"))
    print(cmd, len(daily), len(f), "audited", len(archive), "unique observations")
