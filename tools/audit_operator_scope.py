"""Offline planning evidence only. Never evaluate or submit BRAIN source text."""

import csv
import hashlib
import json
import re
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from offline_guard import install

ROOT = Path("../../worldquant-brain/mining")
# Function-spelling coverage only. Infix, binding, unit, domain and parameter checks
# are deliberately outside this upper bound. This is not a compatibility table.
BASIC = "rank if_else ts_delay ts_delta ts_rank ts_mean ts_sum ts_std_dev"
FIRST = "abs sign log max min is_nan ts_min ts_max ts_corr ts_covariance ts_decay_linear ts_zscore zscore winsorize"
STATE = "trade_when ts_decay_exp_window"
EXTENDED = (
    "signed_power power ts_arg_max ts_arg_min ts_percentage ts_product ts_step ts_regression scale or"
)
DERIVED = {"returns", "vwap"}


def features(expr):
    text = re.sub(r'"[^"]*"', " ", expr)
    funcs = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", text))
    ids = set(re.findall(r"\b[A-Za-z_]\w*\b", text))
    bound = set(re.findall(r"\b([A-Za-z_]\w*)\s*=(?!=)", text))
    return funcs, ids - funcs - bound - {"NaN"}


def load(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(exprs, fields):
    from factor_evolution.expression.compiler import compile_formula

    uses = [features(e) for e in exprs]
    original = 0
    for e in exprs:
        try:
            compile_formula(e, fields)
        except ValueError:
            continue
        original += 1
    stages = {}
    ops = set()
    for stage, names in [("alias", BASIC), ("core", FIRST), ("state", STATE), ("additional", EXTENDED)]:
        ops.update(names.split())
        stages[stage] = {
            "function_names": sum(f <= ops for f, _ in uses),
            "names_and_raw": sum(f <= ops and x <= fields.keys() for f, x in uses),
            "names_and_raw_plus_derived": sum(
                f <= ops and x <= fields.keys() | DERIVED for f, x in uses
            ),
        }
    return {
        "expressions": len(exprs),
        "raw_compile_only": original,
        "assignments": sum(";" in e for e in exprs),
        "functions": dict(sorted(Counter(k for f, _ in uses for k in f).items())),
        "fields": dict(sorted(Counter(k for _, x in uses for k in x).items())),
        "raw_fields_only": sum(x <= fields.keys() for _, x in uses),
        "raw_plus_derived": sum(x <= fields.keys() | DERIVED for _, x in uses),
        "lexical_bounds": stages,
    }


def main():
    denied = install()
    import numpy as np
    import pandas as pd
    from qlib.data import ops

    lock = json.loads(Path("contracts/m1-hs300-v1.json").read_bytes())
    root = Path(".local/snapshots") / lock["snapshot"]
    meta = json.loads((root / "manifest.json").read_bytes())
    fields = {key: meta["units"][key] for key in meta["fields"]}
    hist = load("history.csv")
    lib = load("library.csv")
    groups = {"history": sorted({r["expression"] for r in hist})}
    for family in ("Alpha101", "Alpha158"):
        groups[family] = [r["expression"] for r in lib if r["source"] == family]
    result = {
        "baseline": lock["release"],
        "snapshot": lock["snapshot"],
        "inputs": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ["history.csv", "library.csv"]
        },
        "environment": {k: version(k) for k in ["numpy", "pandas", "pyqlib"]},
        "history_rows": len(hist),
        "available": fields,
        "proposed_derived": sorted(DERIVED),
        "caveat": "Lexical planning only. No translation, formula equivalence, execution, or remote simulation.",
        "groups": {family: audit(group, fields) for family, group in groups.items()},
    }
    # Use a synthetic field, run the installed Qlib operator itself, no disk provider.
    checks = {}
    for name, values in [
        ("ascending", [1.0, 2.0, 3.0]),
        ("tie", [3.0, 1.0, 3.0]),
        ("gap", [1.0, np.nan, 3.0]),
    ]:
        series = pd.Series(values)
        field = SimpleNamespace(load=lambda *args, v=series: v)
        row = {}
        for cls in (ops.WMA, ops.IdxMax, ops.Mean, ops.EMA, ops.Rank):
            actual = cls(field, 3)._load_internal("TEST", 0, 2)
            row[cls.__name__] = [None if pd.isna(x) else float(x) for x in actual]
        row["reference_linear"] = (
            None if series.isna().any() else float(np.average(series, weights=[1, 2, 3]))
        )
        checks[name] = row
    result["qlib_probes"] = checks
    bars = pd.read_parquet(root / "bars.parquet")
    active = bars.loc[bars.trading.eq(1) & bars.volume.gt(0)]
    avg = active.amount / active.volume
    result["vwap_candidate"] = {
        "rows": len(active),
        "missing": int(avg.isna().sum()),
        "beyond_one_cent": int(((avg < active.low - 0.01) | (avg > active.high + 0.01)).sum()),
        "outside_range": int(((avg < active.low - 1e-8) | (avg > active.high + 1e-8)).sum()),
    }
    if set(denied) - {"subprocess.Popen"}:
        raise RuntimeError("Unexpected audit event")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
