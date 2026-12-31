"""Current release diagnostics for the four-issuer sample. No daily factor publication."""

from decimal import Decimal

import pandas as pd

from factor_evolution.expression.research import FACTS, validate


def release_table(ledger, days, supplement):
    """Use the latest visible vintage of each input at each original release."""
    x = validate(ledger)
    x = x[x.field.isin(FACTS[:4]) & x.period.ge("2023-01-01")]
    checks = 0
    printed = {}
    for row in supplement.itertuples():
        for name, field in zip(["q3_revenue", "q3_profit", "q3_cfo"], FACTS[:3], strict=True):
            if pd.notna(getattr(row, name)):
                printed[row.symbol, pd.Timestamp(row.period), field] = Decimal(getattr(row, name))
    output = []
    for symbol, subset in x.groupby("symbol"):
        periods = pd.date_range("2023-03-31", "2025-09-30", freq="QE-DEC")
        if set(subset.period) != set(periods):
            raise ValueError("Incomplete reporting periods")
        for date in periods:
            orig = subset[(subset.period == date) & (subset.version == "original")]
            if len(orig) != 4 or orig.published.nunique() != 1 or orig.field.nunique() != 4:
                raise ValueError("Expected a single original release of four fields")
            stamp = orig.published.iloc[0]
            eligible = days.searchsorted(stamp, side="right")
            if eligible == len(days) or stamp < days[0]:
                raise ValueError("Release outside calendar")
            visible = subset[(subset.published <= stamp) & (subset.period <= date)]
            known = {(r.period, r.field): Decimal(str(r.value)) for r in visible.itertuples()}
            result = {
                "symbol": symbol,
                "period": date.date(),
                "published": stamp.date(),
                "eligible_from": days[eligible].date(),
                "total_assets_cny": known[date, FACTS[3]],
            }
            quarter = date.to_period("Q")

            def at(offset, field, known=known, quarter=quarter):
                return known[(quarter - offset).end_time.normalize(), field]

            for label, field in zip(["revenue", "profit", "cfo"], FACTS[:3], strict=True):

                def single(i, field=field, quarter=quarter, at=at):
                    return (
                        at(i, field) if (quarter - i).quarter == 1 else at(i, field) - at(i + 1, field)
                    )

                result[label + "_single_cny"] = single(0)
                key = symbol, date, field
                if key in printed:
                    if printed[key] != single(0):
                        raise ValueError(f"Reported single-quarter number differs: {key}")
                    checks += 1
                if date >= pd.Timestamp("2023-12-31"):
                    trailing = sum(single(i) for i in range(4))
                    bridge = (
                        at(0, field)
                        if date.quarter == 4
                        else at(0, field) + at(date.quarter, field) - at(4, field)
                    )
                    if trailing != bridge:
                        raise ValueError("Rolling four quarters disagree with YTD bridge")
                    result[label + "_ttm_cny"] = trailing
                if date.year >= 2024:
                    prior = single(4)
                    if prior > 0:
                        result[label + "_single_yoy"] = round(single(0) / prior - 1, 8)
            output.append(result)
    if checks != len(printed) or checks < 24:
        raise ValueError("Missing reported Q3 tie-out")
    frame = pd.DataFrame(output)
    return frame, {
        "releases": len(frame),
        "q3_checks": checks,
        "ttm_checks": int(frame.filter(like="_ttm_").count().sum()),
        "yoy_available": int(frame.filter(like="_single_yoy").count().sum()),
    }
