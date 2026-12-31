"""Replay the two modules on local A-share data. Run in the project directory."""
import json
from pathlib import Path
from datetime import datetime

from offline_guard import install


def process(name, feed, folder, formulas):
    import pandas as pd

    from factor_evolution.data import store
    from factor_evolution.expression.compiler import compile_formula
    from factor_evolution.expression.engine import evaluate
    from factor_evolution.runner import run, save
    from cn_diagnostics import diagnostic, daily_rank_ic, signal_diff

    path = store.build(feed, Path(".local/snapshots"))
    meta = store.manifest(path)
    print(name, len(meta["symbols"]), meta["rows"], path.name, flush=True)
    dest = folder / name
    dest.mkdir()
    batches = {}
    reports = {}
    for backend in ("parquet", "qlib"):
        signals, report = run(path, formulas, backend, price_mode="source")
        save(signals, report, dest / backend)
        on_disk = json.loads((dest / backend / "report.json").read_text(encoding="utf8"))
        for key, info in on_disk["formulas"].items():
            restored = pd.read_parquet(dest / backend / info["file"])
            pd.testing.assert_frame_equal(restored, signals[key], check_exact=True)
        batches[backend] = signals
        reports[backend] = report
    data = store.panels(path, backend="parquet")
    units = {k: meta["units"][k] for k in meta["fields"]}
    plans = {k: compile_formula(v, units) for k, v in formulas.items()}
    cut = min(len(feed.sessions) // 2, 500)
    prefix = {k: v.iloc[:cut] for k, v in data.items()}
    early = evaluate(plans, prefix, prefix["close"].notna()).signals
    reference = batches["parquet"]
    for key, panel in early.items():
        pd.testing.assert_frame_equal(panel, reference[key].iloc[:cut], check_exact=True)
        replay = compile_formula(reports["parquet"]["formulas"][key]["tree"], units)
        assert replay.root.digest == plans[key].root.digest
    quantized = {k: v.astype("float32").astype(float) for k, v in data.items()}
    control = evaluate(plans, quantized, quantized["close"].notna()).signals
    # Match Qlib's separate float32 conversion of each direct rolling output.
    rounded = {}
    for plan in plans.values():
        for node in plan.order:
            if node.op and node.op.native and node.args[0].field:
                x = quantized[node.args[0].field]
                value = node.op.function(x, node.args[1].value)
                rounded[node.digest] = value.astype("float32").astype(float)
    same_precision = evaluate(plans, quantized, quantized["close"].notna(), native=rounded).signals
    for key, panel in same_precision.items():
        pd.testing.assert_frame_equal(panel, batches["qlib"][key], check_exact=True)
    label = store.open_to_open_label(data["open"])
    summary, daily = diagnostic(reference, label)
    daily.to_csv(dest / "daily.csv")
    q_ic, _ = daily_rank_ic(batches["qlib"], label)
    summary.update({
        "id": meta["id"], "basis": meta["basis"], "universe": meta["universe"],
        "symbols": len(meta["symbols"]), "rows": meta["rows"], "days": meta["sessions"],
        "active": meta["active"], "absent": meta["absent"], "inactive": meta["inactive"],
        "date_range": meta["session_range"], "prefix_days": cut,
        "computed_ops": reports["qlib"]["ops_computed"],
        "native_ops": reports["qlib"]["native_nodes"],
        "valid": {k: info["valid"] for k, info in reports["parquet"]["formulas"].items()},
        "qlib_ic": q_ic.mean().to_dict(),
        "precision_loss": meta["qlib_max_abs_error"],
        "parquet_qlib": signal_diff(reference, batches["qlib"]),
        "quantized_qlib": signal_diff(control, batches["qlib"]),
        "same_precision_qlib": signal_diff(same_precision, batches["qlib"]),
    })
    if "preclose" in data:
        # Sensitivity only. Vendor reference price may reset around corporate actions.
        second_open = data["open"].shift(-2)
        second_ref = data["preclose"].shift(-2)
        held = data["close"].shift(-1) / data["open"].shift(-1)
        linked = held * (second_open / second_ref.where(second_ref > 0)) - 1
        linked_summary, _ = diagnostic(reference, linked)
        summary["reference_ic"] = {k: v["rank_ic"] for k, v in linked_summary["stats"].items()}
        summary["reference_net_bp"] = {k: v["net_proxy_bp"] for k, v in linked_summary["stats"].items()}
        summary["reference_changed"] = int((label - linked).abs().gt(1e-8).sum().sum())
    print(name, "rank IC", {k: round(v["rank_ic"], 5) for k, v in summary["stats"].items()}, flush=True)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    return summary


def main():
    refused = install()
    from factor_evolution.data import feeds
    from factor_evolution.data.audit import compare

    folder = Path(".local/runs") / datetime.now().strftime("cn-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    formulas = json.loads(Path("examples/factors.json").read_text(encoding="utf8"))
    data = Path("../factor_backtest/data")
    # Extending the archive must not change the source experiment.
    from verify_qfq import source_feed
    frozen, _, _ = source_feed()
    chosen = [s[:2].lower() + "." + s[2:] for s in sorted(frozen.symbols)]
    (folder / "subset.txt").write_text("\n".join(chosen) + "\n", encoding="ascii")
    samples = {
        "bao_subset": frozen,
        "bao50": feeds.cn_csv(data / "baostock_hs300_daily.csv", "legacy-bao-qfq"),
        "bao8": feeds.baostock(Path(".local/bao-check")),
        "ts8": feeds.cn_csv(data / "tushare_daily.csv", "tushare"),
    }
    checks = compare(samples["bao8"], samples["ts8"])
    output = {"audit": checks, "formulas": formulas, "samples": {}}
    for key, feed in samples.items():
        output["samples"][key] = process(key, feed, folder, formulas)
    output["audit_refusals"] = dict(refused)
    if any(refused[k] for k in ("os.link", "os.symlink", "socket.connect", "socket.sendto")):
        raise RuntimeError(f"Unexpected operations blocked: {refused}")
    (folder / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf8")
    print("Verified", folder / "summary.json", "Python audit events refused", dict(refused), flush=True)


if __name__ == "__main__":
    main()
