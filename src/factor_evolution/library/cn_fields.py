"""Versioned CN close-time field pack. No order permissions or later quotes are signal fields."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import store
from ..expression.contracts import digest
from ..expression.derived import RECIPES, materialize
from ..expression.dynamic import dynamic_evaluate
from ..expression.research import file_hash
from .hs300 import BANDS, CAP, HERE, fixture, read, write

SPEC = Path("design/cn12_v1.json")
DEST = HERE.parent / "cn36"
VERSION = "hs300-close@1"
UNITS = {
    "turnover": "ratio",
    "log_volume": "ratio",
    "float_shares_est": "shares",
    "close_at_upper": "ratio",
    "close_at_lower": "ratio",
    "upper_distance": "ratio",
    "lower_distance": "ratio",
    "overnight_return": "ratio",
    "intraday_return": "ratio",
}
EXTRA = {"overnight_return": 1}


def supplement(raw, factors, capital, bands):
    close = raw["close"]

    def wide(frame, name):
        return frame[name].unstack("symbol").reindex(index=close.index, columns=close.columns)

    if not factors.index.equals(close.index) or not factors.columns.equals(close.columns):
        raise ValueError("Adjustment axes mismatch")
    active = close.notna() & wide(capital, "active").eq(True)
    turn = wide(capital, "turn_pct") / 100
    shares = wide(capital, "float_shares_est")
    ok = active & turn.gt(0) & shares.gt(0) & wide(capital, "small_denominator").eq(False)
    if (ok & ~np.isclose(turn * shares, raw["volume"], rtol=1e-6)).values.any():
        raise ValueError("Turnover and shares units disagree")
    upper, lower = wide(bands, "upper"), wide(bands, "lower")
    usable = (
        close.notna()
        & wide(bands, "unknown").eq(False)
        & wide(bands, "suspended").eq(False)
        & lower.gt(0)
        & upper.gt(lower)
    )
    # Compare unadjusted CNY closes with that day's bands at cent precision.
    actual = (close * 100).round()
    hi = (upper * 100).round()
    lo = (lower * 100).round()
    outside = usable & (actual.gt(hi) | actual.lt(lo))
    usable &= ~outside
    prior = close.shift(1) * factors.shift(1) / factors
    opening = raw["open"].where(raw["open"].gt(0))
    extra = {
        "turnover": turn.where(ok),
        "log_volume": np.log(raw["volume"].where(raw["volume"].gt(0))),
        "float_shares_est": shares.where(ok),
        "close_at_upper": actual.eq(hi).astype(float).where(usable),
        "close_at_lower": actual.eq(lo).astype(float).where(usable),
        "upper_distance": (upper / close - 1).where(usable),
        "lower_distance": (close / lower - 1).where(usable),
        "overnight_return": opening / prior.where(prior > 0) - 1,
        "intraday_return": (close - opening) / opening,
    }
    return extra, {
        "outside_bounds": int(outside.to_numpy().sum()),
        "unknown": int(bands.unknown.sum()),
        "upper_events": int(extra["close_at_upper"].sum().sum()),
        "lower_events": int(extra["close_at_lower"].sum().sum()),
        "valid": {k: int(x.count().sum()) for k, x in extra.items()},
    }


def task_for(task):
    return replace(
        task,
        fields={**task.fields, **UNITS},
        universe=task.universe + "/" + VERSION,
        split="historical-2022-2025-cn36@1",
        baseline="matched-raw-cap02@1",
        budget={
            "screen": 36,
            "standalone": 36,
            "joint": 36,
            "blends": 12,
            "model_calls": 0,
            "tokens": 0,
        },
    )


def evaluate(data, formulas, *, check=True):
    task = task_for(data["task"])
    path = Path(".local/snapshots") / task.snapshot
    raw = store.panels(path, ["open", "high", "low", "close", "volume", "amount"], "parquet")
    factors = store.factor_panel(path)
    fields, diagnostics = supplement(raw, factors, pd.read_parquet(CAP), pd.read_parquet(BANDS))
    inputs, _ = materialize(raw, factors, RECIPES)
    inputs.update(fields)
    inputs.update(data["risk"])
    plans = {k: task.compile(f) for k, f in formulas.items()}
    batch = dynamic_evaluate(plans, inputs, factors, eligible=data["raw"])
    if check:
        # Independent vector reference for GTJA 1/2. Never import or execute external code.
        volume = np.log(raw["volume"]).diff().where(data["raw"]).rank(axis=1, pct=True)
        candle = ((raw["close"] - raw["open"]) / raw["open"]).where(data["raw"]).rank(axis=1, pct=True)
        gt1 = -volume.rolling(6).corr(candle)
        span = raw["high"] - raw["low"]
        gt2 = -(2 * (raw["close"] - raw["low"]) / span.where(span > 0) - 1).diff()
        for name, y in (("CN11", gt1), ("CN12", gt2)):
            x = batch.signals[name]
            valid = x.notna() & y.notna()
            diff = (x - y).abs().where(valid)
            diagnostics[name] = {
                "common": int(valid.to_numpy().sum()),
                "max_abs_error": float(diff.max().max()),
                "over_1e_7": int((diff > 1e-7).to_numpy().sum()),
                "support_diff": int((x.notna() != y.where(data["raw"]).notna()).to_numpy().sum()),
            }
            if diagnostics[name]["over_1e_7"] or diagnostics[name]["support_diff"]:
                raise ValueError(f"{name} reference mismatch {diagnostics[name]}")
    return batch.signals, diagnostics


def prepare36():
    data = fixture()
    catalog = read(SPEC)
    formulas = {k: v["formula"] for k, v in catalog.items()}
    task = task_for(data["task"])
    hashes = {str(p): file_hash(p) for p in (Path(__file__), CAP, BANDS, SPEC)}
    key = digest([task.id, hashes, data["meta"]["key"], data["meta"]["files"]])
    folder = DEST / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "fields.json"
    if not manifest.exists():
        signals, audit = evaluate(data, formulas)
        files = {}
        for k, v in signals.items():
            path = folder / (k + ".parquet")
            v.to_parquet(path)
            files[k] = file_hash(path)
        write(manifest, {"key": key, "inputs": hashes, "files": files, "audit": audit})
    meta = read(manifest)
    if meta["key"] != key or set(meta["files"]) != set(formulas):
        raise ValueError("Unexpected input version")
    for k, sha in meta["files"].items():
        path = folder / (k + ".parquet")
        if file_hash(path) != sha:
            raise ValueError("Signal cache changed")
        x = pd.read_parquet(path)
        data["panels"][k] = x
        data["scores"][k] = x.where(data["mask"]).rank(axis=1, pct=True)
    data["task"] = task
    data["formulas"].update(formulas)
    data["ids"] = {k: task.compile(v).root.digest for k, v in data["formulas"].items()}
    if len(set(data["ids"].values())) != 36:
        raise ValueError("Exact duplicate or missing formula")
    return data, folder, meta
