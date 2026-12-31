"""Historical membership as supplied, not official effective dates. No pre-first backfill."""
from pathlib import Path
from hashlib import sha256
import pandas as pd
from .feeds import baostock, _cn, Feed


def membership_calendar(versions, sessions):
    keys = sorted(versions)
    if not keys or keys[0] > sessions[0]:
        raise ValueError("Missing opening universe")
    symbols = sorted(set.union(*(set(v) for v in versions.values())))
    x = pd.DataFrame([[s in versions[k] for s in symbols] for k in keys], index=keys, columns=symbols)
    return x.reindex(sessions, method="ffill").rename_axis(index="date", columns="symbol")


def reconcile_membership(provider, events, *, historical_audit=False):
    """Apply reviewed deltas for exactly their declared intervals. Never alter the archive.

    The default permits corrections starting after all required evidence was public.
    Historical mode may use later evidence and must be kept out of backtest inputs.
    """
    if (not provider.index.is_unique or not provider.index.is_monotonic_increasing
            or not provider.columns.is_unique or not provider.dtypes.eq(bool).all()):
        raise ValueError("Expected a unique date-by-symbol membership matrix")
    result = provider.copy()
    log = []
    for e in events:
        if e.get("status") != "verified":
            continue
        begin, end = pd.Timestamp(e["effective"]), pd.Timestamp(e["until"])
        plus, minus = e["add"], e["remove"]
        if (not begin < end or not plus or len(plus) != len(minus) or
                len(set(plus+minus)) != len(plus+minus) or not set(plus+minus) <= set(provider.columns)):
            raise ValueError("Invalid member change")
        day = provider.index
        use = (day >= begin) & (day < end)
        if not historical_audit:
            proof = e.get("evidence_date")
            if not proof:
                continue
            known = max(pd.Timestamp(proof), pd.Timestamp(e.get("announcement") or proof))
            use &= (day > known)
        if not use.any():
            continue
        if result.loc[use,plus].to_numpy().any() or not result.loc[use,minus].to_numpy().all():
            raise ValueError("Delta no longer matches supplier data: " + e["id"])
        result.loc[use,plus] = True
        result.loc[use,minus] = False
        log.append(dict(id=e["id"],days=int(use.sum()),positions=int(use.sum())*len(plus)))
    if not provider.sum(axis=1).equals(result.sum(axis=1)):
        raise ValueError("Change in member count")
    return result, log


def hs300_archive(root: Path):
    base = baostock(root)
    dest = root / "supplement"
    days = base.sessions
    index = pd.read_csv(dest / "index/sh.000300.csv", parse_dates=["date"]).set_index("date")
    if (not index.index.equals(days) or not index.code.eq("sh.000300").all() or
            not index[["open","high","low","close","preclose"]].gt(0).all().all()
            or not index.high.ge(index[["open","close"]].max(axis=1)).all()
            or not index.low.le(index[["open","close"]].min(axis=1)).all()):
        raise ValueError("Invalid benchmark daily data")
    versions = {}
    lookup = {}
    for path in sorted((dest/"members").glob("*.csv")):
        day = pd.Timestamp(path.stem)
        x = pd.read_csv(path)
        if x.updateDate.nunique(dropna=False) != 1:
            raise ValueError("Multiple member versions in " + path.name)
        date = pd.Timestamp(x.updateDate.iloc[0])
        names = {_cn(s) for s in x.code}
        if not date <= day or len(x) != 300 or len(names) != 300:
            raise ValueError("Bad constituents " + path.name)
        if versions.setdefault(date, names) != names:
            raise ValueError("Disagreement at " + str(date))
        lookup[day] = date
    day = days[-1]
    while day >= days[0]:
        if day not in lookup:
            raise ValueError("Missing reverse lookup " + str(day))
        earlier = days[days < lookup[day]]
        if earlier.empty:
            break
        day = earlier[-1]
    membership = membership_calendar(versions, days)
    if set(base.symbols) != set(membership.columns[membership.iloc[0]]):
        raise ValueError("Starting list inconsistent")
    extras = sorted(set(membership.columns) - set(base.symbols))
    parts = [base.bars]
    for sym in extras:
        code = sym[:2].lower()+"."+sym[2:]
        x = pd.read_csv(dest/"additional"/"bars"/(code+".csv"))
        if x.empty or not x.code.eq(code).all() or not x.adjustflag.eq(3).all():
            raise ValueError("Invalid extra bars " + code)
        x = x.drop(columns=["code","adjustflag"]).rename(columns={"tradestatus":"trading","isST":"is_st"})
        x["symbol"] = sym
        x.date = pd.to_datetime(x.date)
        parts.append(x)
    meta = dict(base.metadata, universe="hs300_bao_reported_union", member_versions=len(versions),
                membership_semantics="BaoStock updateDate as proxy, not verified exchange-effective dates",
                membership_hash=sha256(membership.to_numpy().tobytes()).hexdigest())
    meta.pop("membership_reported", None)
    union = Feed(pd.concat(parts, ignore_index=True), days, list(membership.columns), meta)
    return base, union, membership, index, lookup


def industry_archive(root, sessions, symbols):
    # Assign classifications only at/after the sampled date, not retroactively.
    sampled = {}
    for p in sorted((root/"supplement"/"industry").glob("*.csv")):
        stamp = pd.Timestamp(p.stem)
        x = pd.read_csv(p)
        if stamp not in sessions or not (pd.to_datetime(x.updateDate) <= stamp).all() or x.code.duplicated().any():
            raise ValueError("Invalid industry snapshot " + p.name)
        if len(symbols) >= 300 and (len(x) <= 4000 or not x.code.str.startswith("sz.").any()):
            raise ValueError("Truncated industry snapshot " + p.name)
        x.index = x.code.map(_cn)
        sampled[stamp] = x.industry.reindex(symbols)
    if not sampled:
        raise ValueError("No industry snapshots")
    window = pd.DataFrame(sampled).T.sort_index()
    return window.reindex(sessions, method="ffill").rename_axis(index="date", columns="symbol"), window.index
