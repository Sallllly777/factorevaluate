"""New panels, independent of 5D.5. No replacement of frozen panel files."""

from pathlib import Path
from types import SimpleNamespace

import market57 as m
import numpy as np
import pandas as pd
from bank56 import transform
from book_d5 import Engine
from fe_memory.base import digest, inputs
from fourth.portfolio import Panel
from inputs_e import ROOT, check, file_hash, read, seal

from factor_evolution.library.portfolios import plan_id, recipe


def bars(name):
    dec = name == "dec"
    folder = m.SRC if dec else ROOT / "csi500"
    index = pd.read_csv(folder / "index.csv", parse_dates=["date"]).set_index("date")
    days = index.index
    start = "2026-01-05" if dec else "2025-01-02"
    snapshots = {}
    for f in sorted((folder / "members").glob("*.csv")):
        x = pd.read_csv(f)
        stamp = pd.Timestamp(x.updateDate.max())
        check(
            stamp <= pd.Timestamp(f.stem)
            and x.updateDate.nunique() == 1
            and x.code.nunique() == (300 if dec else 500)
        )
        snapshots[stamp] = set(x.code.map(m.symbol))
    check(min(snapshots) <= pd.Timestamp(start))
    pool = (
        pd.DataFrame([dict.fromkeys(a, True) for a in snapshots.values()], index=list(snapshots))
        .eq(True)
        .sort_index()
        .sort_index(axis=1)
    )
    pool = pool.reindex(days, method="ffill").eq(True)
    pool.loc[pool.index < start] = False
    names = pool.columns.rename("symbol")
    if dec:
        prior = pd.read_parquet(m.POOL).reindex(columns=names, fill_value=False)
        ix = prior.index.intersection(days)
        pool.loc[ix] = prior.loc[ix].to_numpy()
    check(pool.loc[start:].sum(axis=1).eq(300 if dec else 500).all())
    files = sorted((folder / "bars").glob("*.csv"))
    universe = len(names)
    if not dec:
        # Freeze the available names before opening any performance report.
        # No imputation of missing turnover or ST from an OHLCV-only source.
        subset = ROOT / "available.json"
        if not subset.exists():
            seal(subset, sorted(m.symbol(f.stem) for f in files))
        names = names.intersection(read(subset)).rename("symbol")
        check(len(names) == 185)
        pool = pool[names]
        files = [f for f in files if m.symbol(f.stem) in names]
    check(set(names) <= set(m.symbol(f.stem) for f in files), "missing component files")
    raw = pd.concat([pd.read_csv(f) for f in files if m.symbol(f.stem) in names], ignore_index=True)
    raw["symbol"] = raw.code.map(m.symbol)
    check(raw.adjustflag.eq(3).all())
    raw.date = pd.to_datetime(raw.date)
    b = (
        raw.rename(columns=dict(tradestatus="trading", isST="is_st"))
        .set_index(["symbol", "date"])
        .sort_index()
    )
    b["adj_factor"] = m.reference_chain(b, days)
    cap = m.turnover_proxy(b, raw)
    vendor = pd.read_csv(folder / "limits.csv")
    vendor.date = pd.to_datetime(vendor.date, format="%Y%m%d")
    rules = m.screen_limits(b, days)
    rules.loc[rules.reason.eq("unsupported_date"), "reason"] = "history_unverified"
    bands = m.combine_limits(b, rules, vendor.set_index(["symbol", "date"]))
    if dec:
        # No inferred official bands. A separate open-only proxy in December.
        valid = (
            (b.index.get_level_values("date") > pd.Timestamp("2026-11-30"))
            & b.trading.eq(1)
            & b.open.gt(0)
            & b.preclose.gt(0)
        )
        delta = b.open / b.preclose - 1
        bands.loc[valid, "buy_allowed"] = delta[valid] < 0.045
        bands.loc[valid, "sell_allowed"] = delta[valid] > -0.045
        bands.loc[valid, "source"] = "open_proxy"
    live = b.trading.eq(1) & b.volume.gt(0)
    px = {
        k: b[k].where(live).unstack("symbol").reindex(index=days, columns=names)
        for k in ("open", "high", "low", "close", "volume", "amount", "preclose")
    }
    check(px["close"].columns.equals(names))
    ind = pd.read_csv(m.SRC / "industry/2026-01-05.csv")
    industry = ind.set_index(ind.code.map(m.symbol)).industry.reindex(names)
    labels = pd.DataFrame(np.broadcast_to(industry.to_numpy(), pool.shape), index=days, columns=names)
    if not dec:
        hist = {pd.Timestamp("2026-01-05"): industry}
        for file in sorted(Path(".local/bao-2022/supplement/industry").glob("*.csv")):
            frame = pd.read_csv(file)
            stamp = pd.Timestamp(file.stem)
            check(pd.to_datetime(frame.updateDate).max() <= stamp and frame.code.is_unique)
            hist[stamp] = frame.set_index(frame.code.map(m.symbol)).industry.reindex(names)
        labels = pd.DataFrame(hist).T.sort_index().reindex(days, method="ffill")
    mv = cap.float_mv_est_cny.unstack("symbol").reindex_like(pool)
    risk = m.exposure_panels(px, index, mv, labels)
    eligible = pool & m.selection(m.daily_quality(b, days, names), "no_st")
    mask = eligible.copy()
    for x in risk.values():
        mask &= x.notna()
    mask = m.rank(mv.where(mask), labels).notna()
    _, size, _ = m.size_controls({"fixed": mv.where(mask)}, mv)
    facts = dict(
        names=len(names),
        min_eligible=int(mask.loc[start:].sum(axis=1).min()),
        mean_eligible=float(mask.loc[start:].sum(axis=1).mean()),
        holes=int((px["close"].isna() & pool).loc[start:].sum().sum()),
        pools=len(pool.loc[start:].drop_duplicates()),
        start=start,
        end=str(days[-1].date()),
        quotes=bands.source.value_counts().to_dict(),
        labels="2026-01-05 snapshot" if dec else "as-of snapshots through 2026-01-05",
        universe=universe,
        member_min=int(pool.loc[start:].sum(axis=1).min()),
        member_max=int(pool.loc[start:].sum(axis=1).max()),
        source=digest({f.name: file_hash(f) for f in files}),
        versions=digest({str(k): sorted(v) for k, v in snapshots.items()}),
    )
    print(facts, flush=True)
    check(facts["min_eligible"] > (230 if dec else 75))
    events = [read(m.ROOT / "data.json")["facts"]["exchange"]] if dec else []
    market = m.prepare_market(b, days, names, events)
    permit = m.permissions(market, bands)
    return (
        px,
        b.adj_factor.unstack("symbol"),
        cap,
        bands,
        risk,
        eligible,
        mask,
        size,
        market,
        permit,
        facts,
        pool,
    )


def generate(name):
    check(name in ("dec", "csi500"))
    source, _, _ = inputs()
    meta = read(Path(".local/outer_v1/test/meta.json"))
    plans = {k: source["task"].compile(source["formulas"][k]) for k in meta["ids"]}
    del source
    px, fac, cap, bands, risk, eligible, mask, size, market, permit, facts, pool = bars(name)
    cn, _ = m.supplement(px, fac, cap, bands)
    fields, _ = m.materialize(px, fac, m.RECIPES)
    fields.update(cn)
    member = (
        pool
        & ~pd.DataFrame(market.st, index=pool.index, columns=pool.columns)
        & (eligible | px["close"].isna())
    )
    batch = m.dynamic_evaluate(plans, fields, fac, eligible=eligible, member=member)
    ix = mask.index >= facts["start"]
    scores = {
        k: x.where(mask).rank(axis=1, pct=True).loc[ix].to_numpy() for k, x in batch.signals.items()
    }
    shifts = int(np.argmax(ix))
    # Corporate action coordinates become local indices on the new panel.
    ex = {str(k - shifts): v for k, v in market.exchanges.items() if k >= shifts}
    mat = dict(
        days=market.days[ix].to_numpy(),
        names=np.asarray(market.names, dtype=str),
        mask=mask.loc[ix].to_numpy(bool),
        size=size.loc[ix].to_numpy(),
        growth=market.growth[ix],
        st=market.st[ix],
        active=market.active[ix],
        buy=permit[0][ix],
        sell=permit[1][ix],
        returns=fields["returns"].loc[ix].to_numpy(),
        **scores,
    )
    for k, v in risk.items():
        z = v.loc[ix].to_numpy()
        if k == "industry":
            codes = pd.factorize(z.ravel())[0].reshape(z.shape)
            z = np.where(codes < 0, np.nan, codes.astype(float))
        mat[k] = z
    path = ROOT / (name + ".npz")
    if not path.exists():
        np.savez_compressed(path, **mat)
    with np.load(path, allow_pickle=False) as cached:
        for k, v in mat.items():
            check(np.array_equal(cached[k], v, equal_nan=v.dtype.kind == "f"), k)
    seal(
        ROOT / (name + ".json"),
        dict(facts=facts, exchanges=ex, sha=file_hash(path), script=file_hash(Path(__file__))),
    )
    print("prepared", name, flush=True)


def external(name):
    data = read(ROOT / (name + ".json"))
    path = ROOT / (name + ".npz")
    check(file_hash(path) == data["sha"])
    with np.load(path, allow_pickle=False) as f:
        z = dict(f)
    days = pd.DatetimeIndex(z["days"], name="date")
    names = pd.Index(z["names"], name="symbol")

    def frame(k):
        return pd.DataFrame(z[k], index=days, columns=names)

    meta = read(Path(".local/outer_v1/test/meta.json"))
    d = dict(
        mask=frame("mask"),
        label=pd.DataFrame(),
        task=None,
        raw=frame("mask"),
        ids=meta["ids"],
        scores={k: frame(k) for k in meta["ids"]},
        risk={k: frame(k) for k in meta["risk"]},
        panels={},
    )
    e = SimpleNamespace(
        m=m.Market(
            days,
            names,
            z["growth"],
            z["st"],
            z["active"],
            {int(k): v for k, v in data["exchanges"].items()},
            {},
        ),
        empty=np.zeros(len(names)),
        size=z["size"],
        buy=z["buy"],
        sell=z["sell"],
        folds={},
    )
    e.play = lambda *args: Engine.play(e, *args)
    stop = len(days) - 2
    panel = Panel(d, stop)
    ret = frame("returns").iloc[:stop]
    e.pack = SimpleNamespace(p=panel, fields={"returns": ret})
    rev = m.canonical((-ret.rolling(5).sum()).where(panel.mask).rank(axis=1, pct=True))
    cache = {}

    def get(k):
        if k not in cache:
            parent, op = k.rsplit("/", 1)
            x = get(parent) if "/" in parent else panel.scores[meta["ids"][parent]]
            cache[k] = transform(x, op, panel.risk, rev)
        return cache[k]

    def target(k, cut, start):
        node = None
        if k != "B0":
            uid = digest(["5E-transfer", k])
            panel.scores[uid] = get(k)
            plan = recipe([panel.fixed, uid])
            node = dict(id=uid, alias=k.split("/")[0], plan=plan, plan_id=plan_id(plan))
        return panel.execute(node, cut, start, "dynamic", 0.05)[0].to_numpy()

    e.compute = target
    e.folds["reference"] = dict(first=0, stop=stop)
    y = e.play("reference", panel.target(None).to_numpy(), e.empty)
    e.trend = (
        (0.5 + 0.5 * pd.Series(y["net"]).shift(2).rolling(60).mean().gt(0).astype(float))
        .rolling(5, min_periods=1)
        .mean()
        .to_numpy()
    )
    return e
