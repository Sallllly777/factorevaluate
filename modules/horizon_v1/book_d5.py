"""Prior replay, attribution and the causal risk panel."""

from pathlib import Path

import numpy as np
import pandas as pd
from archive_d4 import REPORT as PRIOR
from archive_d4 import Engine, check, file_hash, read
from execution_d4 import stagger

from factor_evolution.evaluation.replay import rebalance
from factor_evolution.search.generations.engine import STYLES

ROOT = Path(".local/horizon_v1")
OUT = Path("reports/horizon_v1")
IND = Path(".local/runs/hs300-20261225-204332/industry.parquet")


def old():
    for k, h in read(PRIOR / "probe_manifest.json").items():
        check(file_hash(PRIOR / k) == h)
    df = pd.read_csv(PRIOR / "probe_decisions.csv", keep_default_na=False)
    return {
        (z.arm, z.t): list(zip(z.keys.split("|"), map(float, z.weights.split("|")), strict=True))
        if z.keys
        else []
        for z in df.itertuples()
    }


def arrays(e):
    p = e.pack.p
    return dict(
        mask=p.mask.fillna(False).to_numpy(bool),
        industry=p.risk["industry"].fillna(-1).to_numpy(int),
        style=np.stack([p.z[k].fillna(0.0).to_numpy() for k in STYLES], axis=2),
    )


def sector_names(e, p):
    src = pd.read_parquet(IND).reindex(columns=e.m.names).iloc[: len(p["industry"])]
    m = {}
    for i, name in enumerate(e.m.names):
        ids = set(p["industry"][:, i]) - {-1}
        words = set(src[name].dropna())
        if len(ids) == len(words) == 1:
            m.setdefault(next(iter(ids)), set()).add(next(iter(words)))
    return {k: next(iter(v)) for k, v in m.items() if len(v) == 1}


def regress(w, r, mask, industry, x):
    # Equal-weight cross-sectional style premia after industry fixed effects.
    idx = mask & np.isfinite(r)
    ind = industry[idx]
    _, ic = np.unique(ind, return_inverse=True)
    count = np.bincount(ic)
    matrix = np.column_stack([x[idx], r[idx]])
    mean = np.column_stack([np.bincount(ic, weights=col) / count for col in matrix.T])[ic]
    centered = matrix - mean
    beta = np.linalg.lstsq(centered[:, :-1], centered[:, -1], rcond=1e-7)[0]
    style = (w[idx] @ x[idx]) * beta
    industry_return = mean[:, -1] - mean[:, :-1] @ beta
    market = industry_return.mean()
    common = market * w[idx].sum()
    effect = w[idx] @ (industry_return - market)
    return dict(
        zip(STYLES, style, strict=True),
        common=common,
        industry=effect,
        residual=w @ r - common - effect - sum(style),
    )


def explain(e, p, t, orders, old_pos, name, names):
    f = e.folds[t]
    rows = []
    sectors = []
    before = old_pos
    for i, z in enumerate(orders, f["first"]):
        d = i + 1
        pos, _, _ = rebalance(before, np.where(e.m.st[d], 0.0, z), e.buy[d], e.sell[d])
        close = pos * e.m.growth[d + 1]
        growth = e.m.growth[d + 1].copy()
        for src, dst, mul in e.m.exchanges.get(d + 1, []):
            close[dst] += pos[src] * mul
            close[src] = 0
            growth[src] = mul
        r = (growth - 1) * 10000
        pnl = pos * r
        fee = abs(pos - before) * 5
        ind = p["industry"][i]
        meta = dict(
            arm=name,
            t=t,
            signal=str(e.m.days[i].date()),
            year=e.m.days[i].year,
            state=int(e.pack.state.iloc[i]),
        )
        rows.append(
            dict(
                **meta,
                long=pnl[pos > 0].sum(),
                short=pnl[pos < 0].sum(),
                gross=pnl.sum(),
                fees=fee.sum(),
                net=pnl.sum() - fee.sum(),
                **regress(pos, r, p["mask"][i], ind, p["style"][i]),
            )
        )
        if meta["year"] == 2025:
            for k in np.unique(ind[(pos != 0) | (fee > 0)]):
                ok = ind == k
                sectors.append(
                    dict(
                        **meta,
                        sector=names.get(k, "id" + str(k)),
                        exposure=pos[ok].sum(),
                        net=(pnl - fee)[ok].sum(),
                        gross=pnl[ok].sum(),
                    )
                )
        before = close
    return rows, sectors, before


def write(df, name):
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / (name + ".csv")
    blob = df.to_csv(index=False, lineterminator="\n").encode("utf8")
    if not path.exists():
        path.write_bytes(blob)
    check(path.read_bytes() == blob, name)


def diagnose():
    paths = old()
    daily = pd.read_csv(PRIOR / "probe_daily.csv")
    rows = []
    sectors = []
    for sample in ["dev", "test"]:
        e = Engine(sample)
        p = arrays(e)
        names = sector_names(e, p) if sample == "dev" else {}
        state = {}
        for t, f in e.folds.items():
            for a in ("Champion", "LM_cap", "CashCore"):
                target = e.orders(t, paths[a, t])
                idx = a, f["fold"]
                before, tail = state.get(idx, (e.empty, None))
                o, tail = stagger(target, tail, p["mask"][f["first"] : f["stop"]], 5)
                obs, sec, after = explain(e, p, t, o, before, a, names)
                state[idx] = after, tail
                rows += obs
                sectors += sec
        del e
    df = pd.DataFrame(rows)
    for a, x in df.groupby("arm"):
        ref = daily[daily.arm == a + "_5"]
        check(list(x.signal) == list(ref.signal) and np.allclose(x.net, ref.net_bp, atol=1e-7, rtol=0))
    check(np.allclose(df.gross, df[["common", "industry", *STYLES, "residual"]].sum(axis=1)))
    sector = (
        pd.DataFrame(sectors)
        .groupby(["arm", "sector"], as_index=False)[["net", "gross", "exposure"]]
        .sum()
    )
    sector["exposure"] /= df.loc[df.year == 2025, "signal"].nunique()
    write(sector, "sectors25")
    write(df, "attribution")
    print(df[df.year == 2025].groupby("arm").sum(numeric_only=True).round(2).to_string())
    print(sector[sector.arm == "LM_cap"].nsmallest(7, "net").to_string())
