"""Paired evaluation of locked orders. Reset only at a fold boundary."""

import numpy as np
import pandas as pd
from bank56 import OUT as PREV
from bank56 import drawdown
from expand52 import simulate
from fe_memory.base import check, file_hash, seal
from market57 import OUT

from factor_evolution.library.study import panel_hash


def paired(a, b):
    d = a.net_bp - b.net_bp
    s = d.groupby(a.period).sum()
    rng = np.random.default_rng(5705)
    boot = np.zeros(5000)
    for _, block in d.groupby(a.fold):
        x = block.to_numpy()
        n = len(x)
        chunks = rng.integers(0, n, (len(boot), (n + 19) // 20))
        idx = ((chunks[:, :, None] + np.arange(20)) % n).reshape(len(boot), -1)[:, :n]
        boot += x[idx].sum(axis=1)
    return dict(
        delta=d.sum(),
        gross=(a.gross_bp - b.gross_bp).sum(),
        cost=5 * (a.traded - b.traded).sum(),
        low=np.quantile(boot, 0.025),
        high=np.quantile(boot, 0.975),
        wins=int((s > 1e-7).sum()),
        losses=int((s < -1e-7).sum()),
        best=s.idxmax(),
        worst=s.idxmin(),
        without_best=d.sum() - s.max(),
        periods=len(s),
        changed=int((d.abs() > 1e-7).sum()),
    )


def report(sample, bank, folds, cal, paths, choices, scores, memory, fees, code):
    out = OUT / sample
    out.mkdir(parents=True, exist_ok=True)
    series = {}
    cache = {}
    p = bank.p
    meta = pd.concat(
        [pd.Series(t, index=p.mask.index[f["first"] : f["stop"]]) for t, f in folds.items()]
    )
    old = pd.read_csv(PREV / "daily.csv") if sample == "dev" else None
    stats = []
    for arm, parts in paths.items():
        orders = pd.concat(parts)
        check(
            meta.index.equals(orders.index)
            and meta.index.is_unique
            and (orders.abs().sum(axis=1) <= 2.000001).all()
        )
        uid = panel_hash(orders)
        if uid not in cache:
            a1 = []
            for fold in dict.fromkeys(f["fold"] for f in folds.values()):
                _, a, b = cal[fold]
                x = simulate(bank.data, p, orders.loc[p.mask.index[a:b]], a, b)
                a1.append(x.assign(fold=fold))
            cache[uid] = pd.concat(a1).assign(period=meta)
        x = cache[uid]
        if old is not None and (
            arm in ("Buffer", "B0", "BufferTrend")
            or arm.startswith(("Strict_", "Terminal_"))
            and not arm.startswith("Terminal_")
            or arm.startswith("Terminal_")
            and not arm.endswith("_Trend")
        ):
            y = old[old.arm == arm.removeprefix("Strict_")]
            check(
                y.signal.tolist() == list(x.index.strftime("%Y-%m-%d"))
                and np.allclose(y.net_bp, x.net_bp, atol=1e-7, rtol=0),
                "Drift " + arm,
            )
        series[arm] = x
        stats.append(
            dict(
                arm=arm,
                orders=uid,
                n=len(x),
                net=x.net_bp.sum(),
                gross=x.gross_bp.sum(),
                traded=x.traded.sum(),
                cost=5 * x.traded.sum(),
                stress=x.gross_bp.sum() - 10 * x.traded.sum(),
                maxdd=drawdown(x.net_bp.to_numpy()),
                **{k: float(x[k].mean()) for k in x if k.endswith("_abs") or k == "industry_l1"},
            )
        )
        print(arm, round(x.net_bp.sum(), 3), flush=True)
    tables = dict(
        daily=pd.concat(
            [z.assign(arm=k).rename_axis("signal").reset_index() for k, z in series.items()]
        ),
        summary=pd.DataFrame(stats),
        choices=pd.DataFrame(choices),
        scores=pd.DataFrame(scores),
        memory=pd.DataFrame(
            [dict(arm=k, **r) for k, lst in memory.items() for r in lst if r["period"] in folds]
        ),
    )
    tables["periods"] = (
        tables["daily"]
        .pivot_table(index="period", columns="arm", values="net_bp", aggfunc="sum")
        .reset_index()
    )
    tables["pairs"] = pd.DataFrame(
        [
            dict(arm=k, control=j, **paired(x, series[j]))
            for k, x in series.items()
            for j in (
                "Buffer",
                "BufferTrend",
                "Mix_R",
                "Mix_RM",
                "Strict_LM",
                "Terminal_LM",
                "Memory_LM",
                "State_LM",
                "Robust_LM",
                "NoState_LM",
            )
            if k != j
        ]
    )
    files = {}
    for k, z in tables.items():
        path = out / (k + ".csv")
        z.to_csv(path, index=False, float_format="%.12g")
        files[path.name] = file_hash(path)
    seal(out / "manifest.json", dict(sample=sample, files=files, code=code, folds=folds, fees=fees))
