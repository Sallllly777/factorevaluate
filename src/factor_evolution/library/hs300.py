"""Frozen research fixture for the third factor-library batch, run from project root."""

import json
import time
from pathlib import Path

import pandas as pd

from ..expression.contracts import build_record, digest
from ..expression.research import file_hash
from ..runner import run

HERE = Path(".local/library/m3")
REF = Path("reports/neutral_v1.json")
FORM = Path("design/m3_candidates.json")
SUPP = Path(".local/runs/supplements-20261226-194324")
POOL = SUPP / "members_research.parquet"
CAP = SUPP / "estimated_float_mv.parquet"
BANDS = Path(".local/runs/unified-20261226-200755/verified_limits.parquet")
EXITS = Path("contracts/cn_exits_2025.json")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def prepare():
    ref, formulas = read(REF), read(FORM)
    root = Path(".local/snapshots") / ref["snapshot"]
    companion = Path(ref["companion"])
    inputs = {str(p): file_hash(p) for p in (REF, FORM, POOL, root / "bars.parquet")}
    key = digest([inputs, build_record(), "hs300-screen@1"])
    dest = HERE / "signals" / key
    manifest = dest / "index.json"
    if not manifest.exists():
        start = time.perf_counter()
        panels, info = run(
            root, formulas, policy="no_st", membership=pd.read_parquet(POOL), research=companion
        )
        dest.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name, panel in panels.items():
            path = dest / (name + ".parquet")
            panel.to_parquet(path)
            hashes[name] = file_hash(path)
        write(
            manifest,
            {
                "key": key,
                "inputs": inputs,
                "files": hashes,
                "info": info,
                "seconds": time.perf_counter() - start,
            },
        )
    meta = read(manifest)
    if meta["key"] != key or set(meta["files"]) != set(formulas):
        raise ValueError("Stale cache")
    for name, expected in meta["files"].items():
        if file_hash(dest / (name + ".parquet")) != expected:
            raise ValueError("Changed signal " + name)
    return dest, meta


def fixture():
    from dataclasses import replace

    from ..data.quality import daily_quality, selection
    from ..evaluation.replay import permissions, prepare_market
    from ..evaluation.scores import size_controls
    from ..expression.operators.exposure import rank
    from ..expression.research import RISK, load_companion
    from .archive import _artifacts, seed_task
    from .models import recipe_spec

    ref = read(REF)
    artifacts = _artifacts(Path("."), ref)
    dest, meta = prepare()
    task = seed_task()
    task = replace(
        task,
        fields={**task.fields, **{k: recipe_spec(k) for k in ("returns", "daily_vwap_proxy")}},
        baseline="cap02@1",
        universe="hs300-frozen-exposure@2",
        split="purged-expanding-24H1-24H2-25@1",
        budget={
            "screen": 24,
            "validation_accounts": 6,
            "expression_per_arm": 24,
            "accounts_per_arm": 6,
            "model_calls": 0,
            "tokens": 0,
        },
    )
    formulas = read(FORM)
    if task.snapshot != ref["snapshot"] or meta["info"]["snapshot"] != task.snapshot:
        raise ValueError("Snapshot mismatch")
    ids = {k: task.compile(v).root.digest for k, v in formulas.items()}
    if ids != {k: v["formula_id"] for k, v in meta["info"]["formulas"].items()}:
        raise ValueError("Signal compiler mismatch")
    panels = {k: pd.read_parquet(dest / (k + ".parquet")) for k in formulas}
    pool = pd.read_parquet(POOL)
    bars = pd.read_parquet(Path(".local/snapshots") / task.snapshot / "bars.parquet")
    risk, hashes = load_companion(Path(ref["companion"]), task.snapshot, RISK, pool)
    if hashes != ref["files"]:
        raise ValueError("Unpinned exposures")
    cap = pd.read_parquet(CAP).float_mv_est_cny.unstack("symbol")
    raw = pool & selection(daily_quality(bars, pool.index, pool.columns), "no_st")
    mask = raw.copy()
    for x in risk.values():
        mask &= x.notna()
    mask = rank(cap.where(mask), risk["industry"]).notna()
    _, size, _ = size_controls({"fixed": cap.where(mask)}, cap)
    market = prepare_market(bars, pool.index, pool.columns, read(EXITS))
    permits = permissions(market, pd.read_parquet(BANDS))
    label = pd.DataFrame(market.growth - 1, index=pool.index, columns=pool.columns).shift(-2)
    active = pd.DataFrame(market.active, index=pool.index, columns=pool.columns)
    label = label.where(active.shift(-1, fill_value=False) & active.shift(-2, fill_value=False) & mask)
    scores = {k: x.where(mask).rank(axis=1, pct=True) for k, x in panels.items()}
    return {
        "task": task,
        "ids": ids,
        "formulas": formulas,
        "market": market,
        "permits": permits,
        "mask": mask,
        "raw": raw,
        "risk": risk,
        "size": size,
        "scores": scores,
        "panels": panels,
        "label": label,
        "meta": meta,
        "artifacts": artifacts,
    }
