"""Replay the pinned 217-stock development set. No downloads and no raw-file edits."""
from datetime import datetime
import json
from pathlib import Path

from offline_guard import install

STORE = Path(".local/snapshots")


def source_feed():
    from factor_evolution.data import feeds, store

    old = json.loads(Path("reports/cn_daily_validation.json").read_text(encoding="utf8"))
    old_path = STORE / old["samples"]["bao_subset"]["id"]
    symbols = store.manifest(old_path)["symbols"]
    if len(symbols) != 217:
        raise ValueError("The reference universe has changed")
    chosen = [s[:2].lower() + "." + s[2:] for s in symbols]
    return feeds.baostock(Path(".local/bao-2022"), subset=chosen), old_path, old["formulas"]


def compare_legacy():
    import pandas as pd
    from factor_evolution.data import feeds
    from factor_evolution.data.adjustments import reference_chain
    from factor_evolution.data.schema import validate

    raw_feed = feeds.baostock(Path(".local/bao-check"))
    daily, _, _ = validate(raw_feed)
    legacy = feeds.cn_csv(Path("../factor_backtest/data/baostock_hs300_daily.csv"), "legacy-bao-qfq")
    qfq, _, _ = validate(legacy)
    if not raw_feed.sessions.equals(legacy.sessions):
        raise ValueError("Legacy calendar mismatch")
    chain = reference_chain(daily, raw_feed.sessions)
    comparison = {}
    for symbol in sorted(set(raw_feed.symbols) & set(legacy.symbols)):
        ref = daily.loc[symbol, "close"]
        price = qfq.loc[symbol, "close"]
        assert ref.index.equals(price.index)
        expected = price * (ref.iloc[-1] / price.iloc[-1])
        actual = ref * (chain.loc[symbol] / chain.loc[symbol].iloc[-1])
        diff = (expected - actual).abs()
        assert len(diff) == 974 and diff.max() < 0.0001
        comparison[symbol] = {"days": len(diff), "max_abs_yuan": float(diff.max())}
    assert len(comparison) == 2
    return comparison


def quality(bars, days):
    one = bars.is_st.eq(1)
    live = bars.trading.eq(1) & bars.volume.gt(0)
    ratio = bars.close / bars.preclose - 1
    last = bars.reset_index().groupby("symbol").date.max()
    return {
        "st_rows": int(one.sum()), "st_symbols": int(one.groupby(level="symbol").any().sum()),
        "st_active": int((live & one).sum()), "inactive": int((~live).sum()),
        "flat_active": int((live & bars.high.eq(bars.low)).sum()),
        "abs_reference_move_gt_15pct": int((live & ratio.abs().gt(0.15)).sum()),
        "early_end": {k: str(v.date()) for k, v in last[last < days[-1]].items()},
    }


def verify_chain(bars, data, factors):
    import numpy as np
    from factor_evolution.data.adjustments import adjusted_open_label, price_window

    previous = bars.close.groupby(level="symbol").shift()
    f = bars.adj_factor
    daily = f.groupby(level="symbol").shift() / f
    valid = previous.notna()
    actual = previous[valid] * daily[valid]
    error = (actual - bars.preclose[valid]).abs()
    np.testing.assert_allclose(error, 0, atol=1e-10)
    opens = data["open"]
    linked = (data["close"].shift(-1) / opens.shift(-1)) * (
        opens.shift(-2) / data["preclose"].shift(-2)
    ) - 1
    adjusted = adjusted_open_label(opens, factors)
    np.testing.assert_allclose(adjusted, linked, rtol=0, atol=1e-12, equal_nan=True)
    sample = price_window(data, factors, "2022-07-21", history=1)
    np.testing.assert_allclose(sample["close"]["SH600000"], [7.38, 7.33])
    return {"reference_pairs": int(valid.sum()), "max_preclose_error": float(error.max()),
            "label_checks": int(adjusted.notna().sum().sum()),
            "max_label_error": float((adjusted - linked).abs().max().max())}


def main():
    refused = install()
    import numpy as np
    import pandas as pd
    from factor_evolution.data import store
    from factor_evolution.data.adjustments import adjusted_open_label, reference_chain
    from factor_evolution.expression.compiler import compile_formula
    from factor_evolution.expression.dynamic import dynamic_evaluate
    from factor_evolution.runner import run, save
    from cn_diagnostics import diagnostic, signal_diff

    dest = Path(".local/runs") / datetime.now().strftime("qfq-%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    feed, old_path, formulas = source_feed()
    path = store.build(feed, STORE)
    meta = store.manifest(path)
    bars = pd.read_parquet(path / "bars.parquet")
    pd.testing.assert_frame_equal(bars.drop(columns="adj_factor"), pd.read_parquet(old_path/"bars.parquet"),
                                  check_exact=True)
    assert meta["provider_sha256"] == store.manifest(old_path)["provider_sha256"]
    print("Verified original bars and Qlib layout", path, flush=True)
    factors = store.factor_panel(path)
    data = store.panels(path, backend="parquet")
    result = {
        "snapshot": path.name, "original_snapshot": old_path.name, "date_range": meta["session_range"],
        "rows": len(bars), "universe": len(feed.symbols), "calendar": len(feed.sessions),
        "method": meta["adjustment"], "quality": quality(bars, feed.sessions),
        "checks": verify_chain(bars, data, factors), "overlap": compare_legacy(),
    }
    adjusted, report = run(path, formulas)
    raw, old = run(path, formulas, price_mode="source")
    via_qlib, qr = run(path, formulas, "qlib")
    save(adjusted, report, dest / "parquet")
    save(via_qlib, qr, dest / "qlib")
    for backend, batch, stats in (("parquet", adjusted, report), ("qlib", via_qlib, qr)):
        for key, entry in stats["formulas"].items():
            frame = pd.read_parquet(dest / backend / entry["file"])
            pd.testing.assert_frame_equal(frame, batch[key], check_exact=True)
            assert entry["cache_key"] != old["formulas"][key]["cache_key"]
    result["source_vs_adjusted"] = signal_diff(raw, adjusted)
    result["qlib_vs_parquet"] = signal_diff(adjusted, via_qlib)

    # Independent direct step products, with no stored cumprod or future anchor.
    ratios = (bars.preclose / bars.close.groupby(level="symbol").shift()).unstack("symbol")
    delta = data["close"] - data["close"].shift(3) * (ratios * ratios.shift(1) * ratios.shift(2))
    actual = run(path, {"delta":"delta(close,3)"})[0]["delta"]
    np.testing.assert_allclose(delta, actual, atol=1e-10, rtol=0, equal_nan=True)
    result["checks"]["delta_checks"] = int(actual.notna().sum().sum())
    result["checks"]["max_delta_error"] = float((actual - delta).abs().max().max())
    # Recompute the first half from a genuinely truncated raw input, including the chain.
    dates = feed.sessions[:len(feed.sessions)//2].rename("date")
    head = bars[bars.index.get_level_values("date").isin(dates)].drop(columns="adj_factor")
    prefix = reference_chain(head, dates).unstack("symbol")
    pd.testing.assert_frame_equal(prefix, factors.loc[dates], check_exact=True)
    plans = {k: compile_formula(v, {f: meta["units"][f] for f in meta["fields"]})
             for k, v in formulas.items()}
    short = dynamic_evaluate(plans, {k: v.loc[dates] for k, v in data.items()}, prefix)
    for k, v in short.signals.items():
        pd.testing.assert_frame_equal(v, adjusted[k].loc[dates], check_exact=True)
    result["checks"]["prefix_days"] = len(dates)
    # Qlib reads float32 quotes and rounds native Mean(volume). Keep the factor chain float64.
    rounded = {k: v.astype("float32").astype(float) for k, v in data.items()}
    native = {}
    for p in plans.values():
        for n in p.order:
            if n.op and n.op.native and n.args[0].field == "volume":
                native[n.digest] = n.op.function(rounded["volume"], n.args[1].value).astype("float32").astype(float)
    replay = dynamic_evaluate(plans, rounded, factors, native)
    for k, v in replay.signals.items():
        pd.testing.assert_frame_equal(v, via_qlib[k], check_exact=True)
    result["checks"]["qlib_same_precision_exact"] = True
    raw_label = store.open_to_open_label(data["open"])
    linked = adjusted_open_label(data["open"], factors)
    result["comparison"] = {}
    for price_name, batch in [("source",raw), ("qfq",adjusted)]:
        for target_name, target in [("raw",raw_label), ("linked",linked)]:
            stats, series = diagnostic(batch, target)
            key = price_name + "_" + target_name
            result["comparison"][key] = stats
            series.to_csv(dest / (key + ".csv"))
            print(key, {k: round(v["rank_ic"], 6) for k, v in stats["stats"].items()}, flush=True)
    print(result["checks"], result["quality"], flush=True)
    result["audit_refusals"] = dict(refused)
    if any(k != "subprocess.Popen" and v for k, v in refused.items()):
        raise RuntimeError(f"Unexpected operations blocked: {refused}")
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print("Verified", dest / "summary.json", flush=True)


if __name__ == "__main__":
    main()
