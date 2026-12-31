"""Locked arms. Current-period access is restricted to one 3-key slate."""

from pathlib import Path

from archive_d4 import (
    LOCAL,
    OUT,
    POOLS,
    PRIOR,
    REPORT,
    Engine,
    check,
    dataset,
    file_hash,
    load,
    np,
    pd,
    seal,
)
from portfolio_d3 import allocate, execute, pred
from run5d import save_daily
from sizing import Budget, decide, lagged_scale
from value import predict


def plans():
    arms = {}
    for a, m in [("Champion", "core"), ("Wide_tree", "tree"), ("CashCore", "empty")]:
        for cap in (False, True):
            arms[a + ("_vol" if cap else "")] = ["Wide", m, False, cap]
    for pool in POOLS:
        methods = ["prob", "fixed"] if pool == "Wide" else ["small", "cap", "full"]
        for m in methods + ["ev", "risk", "cost", "confirm"]:
            arms[pool + "_" + m] = [pool, m, m not in ["small", "cap", "full"], False]
        for cap in (False, True):
            for broad in (False, True):
                a = pool + ("_all" if broad else "_own") + ("_vol" if cap else "")
                arms[a] = [pool, "confirm", broad, cap]
            if pool != "Wide":
                arms[pool + "_cap_vol"] = [pool, "cap", False, True]
    return {k: v for k, v in arms.items() if not k.endswith("_confirm")}


def spec():
    return dict(
        main="LM_all_vol",
        isolated="LM_own_vol",
        matched="Wide_all",
        reference=["Champion", "Wide_tree"],
        arms=plans(),
        slots=108,
        seen=True,
        process="only maturity < first; split; 5bp; no new API",
        gate="beat both on net with no worse drawdown and fees, late and ex-best lift positive",
        code={
            k: file_hash(Path(__file__).with_name(k + ".py"))
            for k in ["experiment", "archive_d4", "sizing", "value"]
        },
        archive=file_hash(LOCAL / "slates.json"),
    )


def panel():
    tape = pd.read_csv(PRIOR / "daily.csv")
    tape = tape[tape.arm == "BufferTrend_X"].sort_values("signal").reset_index(drop=True)
    check(len(tape) == tape.signal.nunique() == 696 and tape.valuation.is_monotonic_increasing)
    lag = lagged_scale(tape)
    tape["ratio"] = [lag[s][0] for s in tape.signal]
    tape["asof"] = [lag[s][1] for s in tape.signal]
    check((tape["asof"] < tape.signal).all())
    return tape


def run():
    rows = load()
    seal(REPORT / "design.json", spec())
    forecast = predict(rows)
    seal(LOCAL / "forecast.json", forecast)
    fc = {(x["pool"], x["t"], x["expand"], x["key"]): x for x in forecast}
    baseline = {x["t"]: x for x in dataset() if x["pool"] == "Wide"}
    tape = panel()
    scale = {t: g.ratio.to_numpy() for t, g in tape.groupby("period")}
    trees = pred()
    arms = plans()
    books = {k: {} for k in arms}
    labels = {k: [] for k in arms}
    daily, decisions, funding = [], [], []
    for sample in ("dev", "test"):
        eng = Engine(sample)
        controlled = Budget(eng, scale)
        for t in eng.folds:
            row = next(r for r in rows if r["t"] == t)
            b = baseline[t]
            for a, (pool, method, broad, cap) in arms.items():
                keys = row["paths"][POOLS[pool]]
                selected = [dict(row["items"][k], slot=j) for j, k in enumerate(keys, 1)]
                r = (
                    b
                    if pool == "Wide"
                    else dict(
                        t=t,
                        i=b["i"],
                        first=b["first"],
                        maturity=b["maturity"],
                        fold=b["fold"],
                        base=[],
                        extras={},
                        pool=pool,
                        candidates=selected,
                    )
                )
                observed = [x for x in labels[a] if x["maturity"] < r["first"]]
                model = {k: fc[pool, t, broad, k] for k in keys}
                # Hide the current target and incremental cost even in delegated decision functions.
                view = dict(
                    r,
                    candidates=[
                        {k: v for k, v in z.items() if k not in ("y", "cost")} for z in r["candidates"]
                    ],
                )
                if method in ("core", "tree"):
                    pos, trace = allocate(view, method, trees, observed)
                elif method in ("empty", "full"):
                    pos = {} if method == "empty" else {keys[-1]: 1.0}
                    trace = dict(reason=method)
                else:
                    pos, trace = decide(view, model, observed, method)
                if method != "full":
                    check(
                        sum(pos.values()) <= 0.500001
                        and len(pos) <= 3
                        and all(0 < w <= 0.350001 for w in pos.values())
                    )
                check(set(pos) <= set(keys) | set(dict(r["base"])))
                engine = controlled if cap else eng
                outcome, detail, y = execute(engine, r, pos, books[a], "split")
                save_daily(daily, engine, t, a, y)
                meta = dict(arm=a, t=t, i=r["i"], pool=pool, first=r["first"], expand=broad, vol=cap)
                decisions.append(
                    dict(
                        **meta,
                        **trace,
                        **outcome,
                        latest=max([x["maturity"] for x in observed], default=-1),
                        terminal=pos.get(keys[-1], 0.0),
                        risk_ratio=float(scale[t].mean()) if cap else 1.0,
                    )
                )
                labels[a].extend(detail)
                funding.extend(dict(**meta, **v) for v in detail)
            print(t, flush=True)
        del eng
    df = pd.DataFrame(daily)
    for a, old, data in [
        ("Champion", "Champion", OUT),
        ("Wide_tree", "Wide_tree", OUT),
        ("LM_full", "Terminal_LM_Trend_X", PRIOR),
        ("R_full", "Terminal_R_Trend_X", PRIOR),
        ("CashCore", "BufferTrend_X", PRIOR),
    ]:
        old_df = pd.read_csv(data / "daily.csv")
        prev = old_df[old_df.arm == old].set_index("signal")
        new = df[df.arm == a].set_index("signal")
        cols = ["net_bp", "gross_bp", "traded"]
        check(new.index.equals(prev.index) and np.allclose(new[cols], prev[cols], rtol=0, atol=1e-7), a)
    seal(LOCAL / "results.json", dict(design=spec(), daily=daily, decisions=decisions, funding=funding))
    print("Verified", len(arms), len(daily))


def main(cmd):
    if cmd == "run":
        run()
    elif cmd in ["report", "verify"]:
        from audit_d4 import report

        report(cmd)
    else:
        raise ValueError(cmd)
