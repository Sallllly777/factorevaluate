"""Read-only supplementary evidence. Diagnostics and proxies never enter the formula whitelist."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .feeds import _cn


def read_responses(folder: Path, api, *, expected=None):
    """Validate identifiers and request boundaries before using separate snapshots."""
    frames, seen = [], set()
    for path in sorted(folder.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf8"))
        params = payload["params"]
        if payload["api"] != api:
            raise ValueError(f"Unexpected API: {path.name}")
        code = params.get("code")
        if expected is not None:
            if path.stem != code or params["start_date"] != "2022-01-04" or params["end_date"] != "2025-12-31":
                raise ValueError("Request identity mismatch")
            seen.add(_cn(code))
        if payload["rows"]:
            frame = pd.DataFrame(payload["rows"], columns=payload["columns"])
            if code and not frame.code.eq(code).all():
                raise ValueError("Response identity mismatch")
            if "quarter" in params:
                period = pd.to_datetime(frame.statDate)
                if not ((period.dt.year == params["year"]) & (period.dt.quarter == params["quarter"])).all():
                    raise ValueError("Unexpected report period")
            if "adjustflag" in params and (params["adjustflag"] != "3" or not frame.adjustflag.eq("3").all()):
                raise ValueError("Turnover reference needs unadjusted data")
            frame["retrieved_at"] = payload["retrieved_at"]
            frames.append(frame)
    if expected is not None and set(expected) != seen:
        raise ValueError(f"Expected {len(expected)} tickers, got {len(seen)}")
    if not frames:
        raise ValueError("No response data")
    records = pd.concat(frames, ignore_index=True)
    records["symbol"] = records.code.map(_cn)
    return records


def include_previous_codes(current, history, changes):
    """Re-key pre-change records for reconciliation only. Preserve original provider codes."""
    old = history.copy()
    if set(old.symbol) != {e["previous"] for e in changes}:
        raise ValueError("Unreviewed legacy codes")
    for event in changes:
        prev, now = event["previous"], event["canonical"]
        day = pd.Timestamp(event["effective"])
        if pd.Timestamp(event["announced"]) >= day or not event.get("source"):
            raise ValueError("Missing prior public evidence")
        changed = old.symbol.eq(prev)
        if not (pd.to_datetime(old.loc[changed,"dividOperateDate"]) < day).all():
            raise ValueError("Old ticker used after the change")
        if not (pd.to_datetime(current.loc[current.symbol.eq(now),"dividOperateDate"]) >= day).all():
            raise ValueError("Potential duplicate history")
        old.loc[changed,"symbol"] = now
    return pd.concat([current,old],ignore_index=True)


def adjustment_check(bars, rows):
    """Reconcile effective dates and consecutive provider factors, without inventing the initial base."""
    prior = bars.close.groupby(level="symbol").shift()
    raw = (prior / bars.preclose.where(bars.preclose.gt(0))).rename("reference_ratio")
    raw = raw[raw.notna() & raw.ne(1)]
    source = rows.assign(date=pd.to_datetime(rows.dividOperateDate))
    levels = pd.to_numeric(source.set_index(["symbol", "date"]).backAdjustFactor).sort_index()
    if not levels.index.is_unique or not (levels.gt(0) & np.isfinite(levels)).all():
        raise ValueError("Invalid provider adjustment factors")
    # Levels may restart when the provider changes ticker. Do not bridge the reset.
    group = (source.set_index(["symbol","date"]).code.reindex(levels.index)
             if "code" in source else levels.index.get_level_values("symbol"))
    previous = levels.groupby(group).shift()
    df = pd.concat([raw, levels.rename("factor"), previous.rename("previous")], axis=1).sort_index()
    df["provider_ratio"] = df.factor / df.previous
    has_quote = df.reference_ratio.notna()
    duplicate = df.factor.eq(df.previous)
    df["status"] = np.select(
        [df.factor.isna(), ~has_quote & duplicate, ~has_quote, df.previous.isna(),
         np.isclose(df.reference_ratio, df.provider_ratio, atol=2e-6, rtol=0)],
        ["quote_only", "unchanged_level", "provider_only", "first_date_only", "ratio_match"],
        default="ratio_review")
    return df


def turnover_proxy(bars, rows):
    """Estimate outstanding tradable shares from daily turnover in percent, not total market cap."""
    x = rows.assign(date=pd.to_datetime(rows.date)).set_index(["symbol","date"]).sort_index()
    if not bars.index.equals(x.index):
        raise ValueError("Turnover dates differ from the raw archive")
    if not pd.to_numeric(x.tradestatus).eq(bars.trading).all():
        raise ValueError("Trading states differ")
    for field in ["close", "volume"]:
        other = pd.to_numeric(x[field].replace("", None))
        if not np.allclose(bars[field], other, rtol=0, atol=1e-8, equal_nan=True):
            raise ValueError(f"Turnover source disagrees on {field}")
    pct = pd.to_numeric(x.turn.replace("", None))
    if (pct < 0).any() or np.isinf(pct).any():
        raise ValueError("Invalid turnover rate")
    live = bars.trading.eq(1) & bars.volume.gt(0) & bars.close.gt(0)
    denom = pct.where(live & pct.gt(0))
    shares = bars.volume * 100 / denom
    return pd.DataFrame({"turn_pct":pct, "float_shares_est":shares,
                         "float_mv_est_cny":shares * bars.close, "active":live,
                         "small_denominator":denom.lt(.01)},index=x.index)


def report_versions(rows, sessions, *, use_publication_proxy=False):
    """Dates only. Apply strict next-session lag per version. Never overwrite a report history.

    Default also waits for first observation of each exact version. A historical
    application must provide the original first-seen time for that vintage. In
    publication-proxy mode the latest vendor download may already include revisions.
    """
    days = pd.DatetimeIndex(sessions)
    if days.empty or not days.is_unique or not days.is_monotonic_increasing or days.tz is not None:
        raise ValueError("Expected exchange-local sessions")
    x = rows.copy()
    x["period"] = pd.to_datetime(x.statDate)
    x["published"] = pd.to_datetime(x.pubDate)
    if x[["symbol","period","published"]].isna().any().any() or (x.published < x.period).any():
        raise ValueError("Bad publication date")
    known = x.published
    if not use_publication_proxy:
        observed = pd.to_datetime(x.retrieved_at, utc=True,format="mixed").dt.tz_convert("Asia/Shanghai")
        if observed.isna().any():
            raise ValueError("Missing observation timestamp")
        known = pd.concat([known,observed.dt.tz_localize(None).dt.normalize()],axis=1).max(axis=1)
    x["known_day"] = known
    if x.duplicated(["symbol","period","known_day"]).any():
        raise ValueError("Ambiguous same-day revisions")
    x["eligible_from"] = days.append(pd.DatetimeIndex([pd.NaT])).take(days.searchsorted(known,side="right"))
    x["basis"] = "publication_proxy" if use_publication_proxy else "observed_version"
    return x.sort_values(["symbol","eligible_from","period","known_day"]).reset_index(drop=True)


def filing_versions(disclosures, sessions):
    """Publication-date reconstruction from individually checked issuer documents only."""
    x = pd.DataFrame(disclosures)
    if not {"source", "version", "attributable_profit_cny"}.issubset(x.columns):
        raise ValueError("Original disclosure evidence required")
    if not x.source.str.startswith("https://",na=False).all() or x.version.isna().any():
        raise ValueError("Unknown source or version")
    result = report_versions(x,sessions,use_publication_proxy=True)
    result["basis"] = "issuer_document_next_session"
    return result


def reports_asof(versions, as_of):
    """Most recent available version per period, retaining all distinct periods."""
    available = versions.loc[versions.eligible_from.le(pd.Timestamp(as_of))]
    return available.sort_values(["symbol","period","known_day"]).drop_duplicates(["symbol","period"],keep="last")
