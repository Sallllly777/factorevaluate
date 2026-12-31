"""Derive an offline companion from the m1 snapshot, public reports and audited inputs."""

import json
from datetime import datetime
from pathlib import Path

from offline_guard import install

SUPPLEMENT = Path("contracts/public_quarters_2023_2025.csv")


def filings(extended=False):
    import pandas as pd

    from factor_evolution.expression.research import FACTS, validate

    seen = {}

    def add(symbol, period, published, field, value, src, version="original"):
        key = (symbol, period, published, field)
        if key in seen:
            if float(seen[key]["value"]) != float(value):
                raise ValueError("Conflicting financial observations")
            return
        unit = "CNY" if field in FACTS else "ratio"
        seen[key] = {
            "symbol": symbol,
            "period": period,
            "published": published,
            "field": field,
            "value": json.dumps(value) if isinstance(value, list) else str(value),
            "version": version,
            "unit": unit,
            "source": src,
        }

    for row in json.loads(Path("contracts/disclosure_sample.json").read_bytes()):
        add(
            row["symbol"],
            row["statDate"],
            row["pubDate"],
            "attributable_profit_cny",
            row["attributable_profit_cny"],
            row["source"],
            row["version"],
        )
    for row in pd.read_csv("contracts/public_q1_2024_2025.csv", dtype=str).to_dict("records"):
        for field in FACTS[:4]:
            add(row["symbol"], row["period"], row["published"], field, row[field], row["source"])
        add(
            row["symbol"],
            row["period"],
            row["published"],
            "holder_ratios",
            [float(row[f"holder_pct_{i}"]) / 100 for i in range(1, 11)],
            row["source"],
        )
    annual = pd.read_csv("reports/public_disclosure_sample_600519.csv", dtype=str)
    for row in annual.itertuples():
        if row.field != "top10_holder_share_pct":
            if row.unit != "CNY" or row.scope != "consolidated":
                raise ValueError("Unexpected annual unit or scope")
            add(
                row.symbol,
                row.period_end,
                row.disclosure_date,
                row.field + "_cny",
                row.value,
                row.source,
            )
    h = annual[annual.field == "top10_holder_share_pct"]
    assert h.element_rank.astype(int).tolist() == list(range(1, 11))
    add(
        "SH600519",
        "2024-12-31",
        "2025-04-03",
        "holder_ratios",
        (h.value.astype(float) / 100).tolist(),
        h.source.iloc[0],
    )
    # The sample comprises one annual report, a board resolution and a related-party disclosure.
    add(
        "SH600519",
        "2025-04-03",
        "2025-04-03",
        "filing_flags",
        [1, 0, 0],
        "|".join(
            [
                h.source.iloc[0],
                "https://static.cninfo.com.cn/finalpage/2025-04-03/1222993924.PDF",
                "https://static.cninfo.com.cn/finalpage/2025-04-03/1222993914.PDF",
            ]
        ),
    )
    if extended:
        for row in pd.read_csv(SUPPLEMENT, dtype=str).to_dict("records"):
            for field in FACTS[:4]:
                add(row["symbol"], row["period"], row["published"], field, row[field], row["source"])
    return validate(pd.DataFrame(seen.values()))


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true", help="Add verified quarterly samples")
    args = parser.parse_args()
    install()
    import numpy as np
    import pandas as pd
    from freeze_module1 import verify

    from factor_evolution.data import store
    from factor_evolution.data.hs300 import industry_archive
    from factor_evolution.data.quality import daily_quality, selection
    from factor_evolution.expression.research import FACTS, asof, exposure_panels, file_hash
    from factor_evolution.runner import run

    verify()
    sid = json.loads(Path("reports/unified_hs300.json").read_bytes())["snapshot"]
    root = Path(".local/snapshots") / sid
    s = Path(".local/runs/supplements-20261226-194324")
    bao = Path(".local/bao-2022")
    dest = Path(".local/runs") / datetime.now().strftime("research-%Y%m%d-%H%M%S")
    print(dest, flush=True)
    dest.mkdir(exist_ok=False)
    pool = pd.read_parquet(s / "members_research.parquet")
    industry, stamps = industry_archive(bao, pool.index, pool.columns)
    if len(stamps) != 49 or (pool & industry.isna()).any().any():
        raise ValueError("Missing historical classifications")
    market = bao / "supplement/index/sh.000300.csv"
    index = pd.read_csv(market, index_col="date", parse_dates=True)
    size = pd.read_parquet(s / "estimated_float_mv.parquet").float_mv_est_cny.unstack("symbol")
    active = pool & selection(
        daily_quality(pd.read_parquet(root / "bars.parquet"), pool.index, pool.columns), "no_st"
    )
    bars = store.panels(root, ["close", "preclose", "amount"], "parquet")
    risk = exposure_panels(bars, index, size, industry)
    common = active.copy()
    coverage = {}
    for k, v in risk.items():
        v.to_parquet(dest / (k + ".parquet"))
        m = v.notna() if k == "industry" else np.isfinite(v)
        coverage[k] = int((m & active).sum().sum())
        common &= m
    ledger = filings(extended=args.extended)
    checks = {}
    if args.extended:
        from quarter_checks import release_table

        table, checks = release_table(ledger, pool.index, pd.read_csv(SUPPLEMENT, dtype=str))
        table.to_csv(dest / "quarterly.csv", index=False)
        print(checks, flush=True)
    ledger.to_csv(dest / "filings.csv", index=False)
    files = {p.name: file_hash(p) for p in sorted(dest.iterdir())}
    inputs = [
        market,
        s / "estimated_float_mv.parquet",
        s / "members_research.parquet",
        Path("contracts/public_q1_2024_2025.csv"),
        Path("contracts/disclosure_sample.json"),
        Path("reports/public_disclosure_sample_600519.csv"),
        *sorted((bao / "supplement/industry").glob("*.csv")),
    ]
    if args.extended:
        inputs.extend([SUPPLEMENT, Path("tools/quarter_checks.py")])
    manifest = {
        "format": "research@1",
        "snapshot": sid,
        "files": files,
        "inputs": {str(f): file_hash(f) for f in inputs},
        "coverage": coverage,
        "common_after_60": int(common.iloc[60:].sum().sum()),
        "eligible_after_60": int(active.iloc[60:].sum().sum()),
        "industry_snapshots": len(stamps),
        "issuers": int(ledger.symbol.nunique()),
        "financial_versions": int(ledger.field.isin(FACTS).sum()),
        "holder_lists": int(ledger.field.eq("holder_ratios").sum()),
        "disclosure_sample_only": True,
        **({"quarter_checks": checks} if args.extended else {}),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    # Test the restated value for the same fiscal period independently of newer periods.
    raw = asof(ledger, "attributable_profit_cny", pool.index, pool.columns, period="2022-12-31")
    assert raw.at[pd.Timestamp("2024-04-03"), "SH600519"][0] == 62716443738.27
    assert raw.at[pd.Timestamp("2024-04-08"), "SH600519"][0] == 62717467870.12
    formulas = json.loads(Path("examples/research.json").read_bytes())
    out, info = run(root, formulas, research=dest, policy="no_st", membership=pool)

    def value(name, day):
        return out[name].loc[day, "SH600519"]

    assert np.isclose(value("top10", "2025-04-07"), 0.7131)
    assert pd.isna(value("top10", "2025-04-03"))
    assert value("notices", "2025-04-07") == 3 and value("report_share", "2025-04-07") == 1 / 3
    assert value("cfo", "2025-04-07") == 92463692168.43
    assert value("cfo", "2025-04-30") == 92463692168.43
    assert value("cfo", "2025-05-06") == 8809195646.38
    if args.extended:
        checks.update(verified_publication_days=0, joint_publications=0)
        for symbol, group in table.groupby("symbol"):
            for day, rows in group.groupby("eligible_from"):
                last = rows.sort_values("period").iloc[-1]
                date = pd.Timestamp(day)
                if not active.at[date, symbol]:
                    continue
                expected = ledger[
                    (ledger.symbol == symbol)
                    & (ledger.period == pd.Timestamp(last.period))
                    & (ledger.field == "net_operating_cashflow_ytd_cny")
                    & (ledger.published < date)
                ]
                if out["cfo"].at[date, symbol] != float(expected.value.iloc[-1]):
                    raise ValueError("Incorrect release-day selection")
                checks["verified_publication_days"] += 1
                checks["joint_publications"] += int(len(rows) > 1)
        if not checks["joint_publications"]:
            raise ValueError("No joint reporting date checked")
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    proof = {
        "manifest": manifest,
        "causal_checks": "passed",
        "formulas": {k: v["valid"] for k, v in info["formulas"].items()},
    }
    (dest / "checked.json").write_text(json.dumps(proof, indent=2), encoding="utf8")
    print(coverage, proof["formulas"], flush=True)


if __name__ == "__main__":
    main()
