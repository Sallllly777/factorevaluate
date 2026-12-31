"""Optional frozen-snapshot companion. Only allowlisted filed facts and EOD exposures."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

RISK = {
    "industry": "group",
    "log_size": "ratio",
    "beta60": "ratio",
    "vol20": "ratio",
    "log_amount20": "ratio",
}
FACTS = (
    "revenue_ytd_cny",
    "attributable_profit_cny",
    "net_operating_cashflow_ytd_cny",
    "total_assets_cny",
    "cash_and_bank_balances_cny",
)
TYPES = {
    **RISK,
    **dict.fromkeys(FACTS, "pit_money"),
    "holder_ratios": "vector",
    "filing_flags": "vector",
}


def file_hash(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def exposure_panels(bars, index_bars, size, industry):
    days, names = size.axes
    if (
        not industry.index.equals(days)
        or not industry.columns.equals(names)
        or not index_bars.index.equals(days)
    ):
        raise ValueError("Exposure axes disagree")
    for x in bars.values():
        if not x.index.equals(days) or not x.columns.equals(names):
            raise ValueError("Bar axes disagree")
    ret = (bars["close"] / bars["preclose"].where(bars["preclose"] > 0) - 1).where(
        bars["close"].shift().notna()
    )
    market = index_bars.close / index_bars.preclose - 1
    variance = market.rolling(60).var()
    adv = bars["amount"].rolling(20).mean()
    return {
        "industry": industry.replace("", np.nan),
        "log_size": np.log(size.where(size > 0)),
        "beta60": ret.rolling(60).cov(market, pairwise=False).div(variance.where(variance > 0), axis=0),
        "vol20": ret.rolling(20).std(),
        "log_amount20": np.log(adv.where(adv > 0)),
    }


def validate(rows):
    required = ["period", "published", "symbol", "field", "version", "source", "unit", "value"]
    if not set(required).issubset(rows.columns):
        raise ValueError("Incomplete filing schema")
    x = rows.copy()
    if x[required].isna().any().any() or any(
        x[k].astype(str).str.strip().eq("").any() for k in required
    ):
        raise ValueError("Missing observation or provenance")
    for k in ["period", "published"]:
        x[k] = pd.to_datetime(x[k], errors="raise")
    keys = ["symbol", "period", "published", "field"]
    if (
        x[keys + ["version", "source", "unit"]].isna().any().any()
        or (x.period > x.published).any()
        or x.duplicated(keys).any()
        or not set(x.field) <= set(TYPES) - set(RISK)
    ):
        raise ValueError("Invalid, ambiguous or duplicate observation")
    for row in x.itertuples():
        if row.field in FACTS:
            if row.unit != "CNY" or not np.isfinite(float(row.value)):
                raise ValueError("Expected a consolidated CNY fact")
        else:
            v = np.asarray(json.loads(row.value), dtype=float)
            if v.ndim != 1 or not np.isfinite(v).all() or row.unit != "ratio":
                raise ValueError("Expected a finite list of ratios")
            if row.field == "filing_flags" and (not len(v) or not np.isin(v, [0, 1]).all()):
                raise ValueError("Expected binary filing flags")
            if row.field == "holder_ratios" and (len(v) != 10 or (v < 0).any() or v.sum() > 1.001):
                raise ValueError("Incomplete or invalid top ten")
    return x.sort_values(["published", "period"])


def asof(rows, field, days, symbols, *, period=None, max_vector_days=150):
    """Only use filings strictly before the signal date. Choose period first, version second."""
    if field not in TYPES or field in RISK or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("Invalid filing query")
    x = validate(rows)
    x = x[x.field == field]
    if period is not None:
        x = x[x.period == pd.Timestamp(period)]
    out = pd.DataFrame(index=days, columns=symbols, dtype=object)
    for symbol, sub in x.groupby("symbol"):
        if symbol not in symbols:
            raise ValueError("Unknown issuer")
        versions = list(sub.itertuples())
        i = 0
        last = None
        values = []
        for day in days:
            news = []
            while i < len(versions) and versions[i].published < day:
                row = versions[i]
                i += 1
                if field == "filing_flags":
                    if (
                        days.searchsorted(row.published, side="right") == days.get_loc(day)
                        and row.published >= days[0]
                    ):
                        news.extend(json.loads(row.value))
                elif last is None or row.period >= last.period:
                    last = row
            v = None
            if field == "filing_flags":
                v = tuple(news) if news else None
            elif last is not None:
                age = (day - last.published).days
                if field in FACTS:
                    v = (float(last.value), age)
                elif age <= max_vector_days:
                    v = tuple(json.loads(last.value))
            values.append(v)
        out[symbol] = values
    return out


def load_companion(folder, snapshot, fields, close):
    root = Path(folder)
    meta = json.loads((root / "manifest.json").read_bytes())
    if meta["snapshot"] != snapshot or meta["format"] != "research@1":
        raise ValueError("Research snapshot mismatch")
    inputs = {}
    files = {}
    ledger = None
    for name in sorted(set(fields) & TYPES.keys()):
        key = name + ".parquet" if name in RISK else "filings.csv"
        path = root / key
        if key not in files:
            files[key] = file_hash(path)
            if files[key] != meta["files"][key]:
                raise ValueError("Research artifact changed")
        if name in RISK:
            panel = pd.read_parquet(path)
        else:
            if ledger is None:
                ledger = pd.read_csv(path, dtype=str)
            panel = asof(ledger, name, close.index, close.columns)
        if not panel.index.equals(close.index) or not panel.columns.equals(close.columns):
            raise ValueError("Companion panel alignment")
        inputs[name] = panel
    return inputs, files
