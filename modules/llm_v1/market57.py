"""Join new sessions onto frozen scores, never rewrite prior bars or past eligibility."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from fe_memory.base import check, file_hash, seal
from prefix import schedule

from factor_evolution.data import store
from factor_evolution.data.adjustments import reference_chain
from factor_evolution.data.limits import screen_limits
from factor_evolution.data.quality import daily_quality, selection
from factor_evolution.data.supplements import turnover_proxy
from factor_evolution.data.vendor_limits import combine_limits
from factor_evolution.evaluation.replay import Market, permissions, prepare_market
from factor_evolution.evaluation.scores import size_controls
from factor_evolution.expression.derived import RECIPES, materialize
from factor_evolution.expression.dynamic import dynamic_evaluate
from factor_evolution.expression.operators.exposure import rank
from factor_evolution.expression.research import exposure_panels
from factor_evolution.library.cn_fields import supplement
from factor_evolution.library.hs300 import BANDS, CAP, POOL
from factor_evolution.search.contracts import canonical

SRC = Path(".local/llm_v1/holdout26")
ROOT = SRC.parent / "study5c5"
OUT = Path("reports/llm_v1/study5c5")
END = "2026-11-30"


def symbol(c):
    return c.upper().replace(".", "")


def periods26(a, b):
    x = np.linspace(a, b, 13, dtype=int).tolist()
    result = {}
    for i, (u, v) in enumerate(zip(x[:-1], x[1:], strict=True), 1):
        n, w = schedule(u - 2)
        result[f"26-{i:02d}"] = dict(fold="26", first=u, stop=v, cut=u - 2, review=w, search=n)
    return result


def frames():
    index = pd.read_csv(SRC / "index.csv", parse_dates=["date"]).set_index("date").loc[:END]
    days = index.index
    check(days.is_unique and days.is_monotonic_increasing and str(days[-1].date()) == END)
    new = days[days.year == 2026]
    snapshots = {}
    for file in sorted((SRC / "members").glob("*.csv")):
        df = pd.read_csv(file)
        stamp = pd.Timestamp(df.updateDate.max())
        check(
            stamp <= pd.Timestamp(file.stem)
            and df.updateDate.nunique() == 1
            and df.code.nunique() == len(df) == 300
        )
        if stamp <= new[-1]:
            snapshots[stamp] = set(df.code.map(symbol))
    pool = pd.DataFrame([dict.fromkeys(v, True) for v in snapshots.values()], index=list(snapshots)).eq(
        True
    )
    pool = pool.sort_index().reindex(new, method="ffill").sort_index(axis=1)
    check(pool.sum(axis=1).eq(300).all())
    names = pool.columns.rename("symbol")
    bars = pd.concat([pd.read_csv(p) for p in sorted((SRC / "bars").glob("*.csv"))], ignore_index=True)
    bars["symbol"] = bars.code.map(symbol)
    bars = bars[bars.symbol.isin(names) & bars.date.le(END)].copy()
    check(bars.adjustflag.eq(3).all() and set(bars.symbol) == set(names))
    bars.date = pd.to_datetime(bars.date)
    b = (
        bars.rename(columns=dict(tradestatus="trading", isST="is_st"))
        .set_index(["symbol", "date"])
        .sort_index()
    )
    b["adj_factor"] = reference_chain(b, days)
    cap = turnover_proxy(b, bars)
    rq = pd.read_csv(SRC / "limits.csv")
    rq.date = pd.to_datetime(rq.date, format="%Y%m%d")
    rules = screen_limits(b, days)
    # In 2026 allow only verified provider bands. Never extend the historical rate table.
    rules.loc[rules.reason.eq("unsupported_date"), "reason"] = "history_unverified"
    limits = combine_limits(b, rules, rq.set_index(["symbol", "date"]))
    live = b.trading.eq(1) & b.volume.gt(0)
    inputs = {
        k: b[k].where(live).unstack("symbol")
        for k in ("open", "high", "low", "close", "volume", "amount", "preclose")
    }
    industry = {}
    for file in sorted((SRC / "industry").glob("*.csv")):
        stamp = pd.Timestamp(file.stem)
        if stamp != new[0]:
            continue
        fr = pd.read_csv(file)
        check(pd.to_datetime(fr.updateDate).max() <= stamp and fr.code.is_unique)
        industry[stamp] = fr.set_index(fr.code.map(symbol)).industry.reindex(names)
    check(len(industry) >= 1 and min(industry) <= new[0], "industry snapshot missing")
    labels = pd.DataFrame(industry).T.sort_index().reindex(days, method="ffill")
    mv = cap.float_mv_est_cny.unstack("symbol")
    risk = exposure_panels(inputs, index, mv, labels)
    eligible = pool & selection(daily_quality(b, days, names), "no_st").loc[new]
    mask = eligible.copy()
    for z in risk.values():
        mask &= z.loc[new].notna()
    mask = rank(mv.loc[new].where(mask), labels.loc[new]).notna()
    _, size, _ = size_controls({"fixed": mv.where(mask)}, mv)
    event = dict(
        symbol="SH601059",
        last_active="2026-09-14",
        record_date="2026-10-16",
        listed="2026-10-29",
        into="SH601995",
        ratio=0.5210,
        type="exchange",
    )
    last = b.reset_index().groupby("symbol").date.max()
    check(set(last[last < new[-1]].index) == {event["symbol"]})
    market = prepare_market(b, days, names, [event])
    permits = permissions(market, limits)
    q = limits.loc[limits.index.get_level_values("date") >= new[0]]
    holes = int((pool & b.close.unstack("symbol").loc[new].isna()).sum().sum())
    facts = dict(
        sessions=len(new),
        begin=str(new[0].date()),
        end=END,
        names=len(names),
        versions=len(snapshots),
        pools=len(pool.drop_duplicates()),
        industry=len(industry),
        missing=holes,
        min_eligible=int(mask.sum(axis=1).min()),
        avg_eligible=float(mask.sum(axis=1).mean()),
        source=q.source.value_counts().to_dict(),
        last_day=int(pool.iloc[-1].sum()),
    )
    print(facts, flush=True)
    facts.update(exchange=event, buy_blocks=int(q.at_upper.sum()), sell_blocks=int(q.at_lower.sum()))
    check(holes == 0 and facts["min_eligible"] >= 230 and not q.source.eq("rule_only").any())
    check(q.source.eq("supplement").mean() > 0.99 and (q.buy_allowed | q.sell_allowed).mean() > 0.99)
    check((q.loc[q.buy_allowed | q.sell_allowed, "quote_match"]).all())
    return (
        inputs,
        b.adj_factor.unstack("symbol"),
        cap,
        limits,
        risk,
        eligible,
        mask,
        size,
        market,
        permits,
        facts,
        pool,
    )


def extend(data, cal, seeds):
    quotes, factors, capital, bands, risk, eligible, mask, size, mkt, flags, facts, pool = frames()
    old = data["mask"]
    new = mask.index
    names = old.columns.append(mask.columns.difference(old.columns))
    a = len(old)
    stop = a + len(new) - 2
    check(str(old.index[-1].date()) == "2025-12-31" and old.index.max() < new.min())

    def join(left, right, fill=np.nan):
        return pd.concat([x.reindex(columns=names, fill_value=fill) for x in (left, right.loc[new])])

    def wide(left, right, fill):
        return join(
            pd.DataFrame(left, *old.axes), pd.DataFrame(right, mkt.days, mkt.names), fill
        ).to_numpy()

    before = data["market"]
    data["mask"] = join(old, mask, False)
    data["raw"] = join(data["raw"], eligible, False)
    data["size"] = join(data["size"], size)
    data["risk"] = {k: join(x, risk[k]) for k, x in data["risk"].items()}

    def mapped(book, items, exchange):
        result = dict(book)
        for day, entries in items.items():
            target = data["mask"].index.get_loc(mkt.days[day])
            for i, *parts in entries:
                if exchange:
                    parts[0] = int(names.get_loc(mkt.names[parts[0]]))
                result.setdefault(target, []).append((int(names.get_loc(mkt.names[i])), *parts))
        return result

    data["market"] = Market(
        data["mask"].index,
        names,
        wide(before.growth, mkt.growth, 1.0),
        wide(before.st, mkt.st, False),
        wide(before.active, mkt.active, False),
        mapped(before.exchanges, mkt.exchanges, True),
        mapped(before.records, mkt.records, False),
    )
    data["permits"] = tuple(wide(x, y, False) for x, y in zip(data["permits"], flags, strict=True))
    path = Path(".local/snapshots") / data["task"].snapshot
    past = store.panels(path, ["open", "high", "low", "close", "volume", "amount"], "parquet")
    oldf = store.factor_panel(path)
    # Anchor each chain to the same observed overlap. Additional symbols have warmup only.
    extra = names.difference(old.columns)
    anchor = old.index[-1]
    both = old.columns.intersection(mask.columns)
    overlap = past["close"].loc[anchor, both]
    check(np.allclose(overlap, quotes["close"].loc[anchor, both], equal_nan=True))
    ratio = (oldf.loc[anchor, both] / factors.loc[anchor, both]).reindex(mask.columns, fill_value=1.0)

    def history(x, y):
        z = join(x, y)
        if len(extra):
            z.loc[:anchor, extra] = y.loc[:anchor, extra].reindex(old.index)
        return z

    fac = history(oldf, factors.mul(ratio, axis=1))
    px = {k: history(v, quotes[k]) for k, v in past.items()}

    # Derived close-time fields use original archived capital/bands through 2025.
    def combine(old_path, other):
        x = pd.read_parquet(old_path)
        return pd.concat(
            [
                x,
                other[
                    other.index.get_level_values("date").isin(new)
                    | other.index.get_level_values("symbol").isin(extra)
                ],
            ]
        ).sort_index()

    cn, diag = supplement(px, fac, combine(CAP, capital), combine(BANDS, bands))
    fields, _ = materialize(px, fac, RECIPES)
    fields.update(cn)
    keys = sorted(set(seeds) | {"cap02"})
    plans = {k: data["task"].compile(data["formulas"][k]) for k in keys}
    member = join(pd.read_parquet(POOL), pool, False)
    st = pd.DataFrame(data["market"].st, index=member.index, columns=member.columns)
    keep = member & ~st & (data["raw"] | px["close"].isna())
    batch = dynamic_evaluate(plans, fields, fac, eligible=data["raw"], member=keep)
    scores = {}
    for k, x in batch.signals.items():
        z = x.where(data["mask"]).rank(axis=1, pct=True)
        original = data["scores"][k]
        if k == "cap02":
            check(
                np.allclose(original.iloc[-1], z.loc[anchor, old.columns], equal_nan=True),
                "cap02 state drift",
            )
        scores[k] = canonical(join(original, z))
        check(z.loc[new].notna().sum(axis=1).mean() > 130, "new signal coverage " + k)
    data["scores"] = scores
    data["ids"] = {k: data["ids"][k] for k in keys}
    data["panels"] = {}
    cal["26"] = (a - 2, a, stop)
    facts.update(extra=len(extra), end_signal=str(new[-3].date()), size=len(names), signals=stop - a)
    seal(
        ROOT / "data.json",
        dict(
            facts=facts,
            files={
                p.relative_to(SRC).as_posix(): file_hash(p)
                for p in sorted(SRC.rglob("*.csv"))
                if not (p.parent.name == "industry" and p.stem != "2026-01-05")
            },
        ),
    )
    return SimpleNamespace(fields={"returns": fields["returns"].iloc[:stop]}), periods26(a, stop)
