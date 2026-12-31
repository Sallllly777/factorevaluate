"""Publish an isolated CN36 research catalogue with replay and source fingerprints."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import store
from ..expression.contracts import digest
from ..expression.research import file_hash
from .batch3 import load_records, register, save_records
from .cn_eval import stage36
from .cn_fields import EXTRA, SPEC, supplement
from .cn_pairs import study_pairs
from .experiments import import_results
from .hs300 import BANDS, CAP, read, write
from .registry import Library
from .study import panel_hash

REPORT = Path("reports/cn36_v1.json")
PAIRS = Path("reports/cn36_pairs.json")


def event_notes(data, out):
    path = Path(".local/snapshots") / data["task"].snapshot
    raw = store.panels(path, ["open", "close", "volume"], "parquet")
    extra, _ = supplement(raw, store.factor_panel(path), pd.read_parquet(CAP), pd.read_parquet(BANDS))
    m = data["mask"]
    dates = m.index[60:-2]
    buy, sell = [
        pd.DataFrame(x, index=m.index, columns=m.columns).shift(-1, fill_value=False)
        for x in data["permits"]
    ]
    result = {}
    for name, field in (("CN05", "close_at_upper"), ("CN06", "close_at_lower")):
        event = extra[field].eq(1)
        obs = (event & m).loc[dates]
        sector = data["risk"]["industry"].loc[dates].where(obs).stack()
        signal = data["panels"][name].where(m).loc[dates]
        nonzero = signal.ne(0) & signal.notna()
        clock = pd.DataFrame(
            np.broadcast_to(np.arange(len(m))[:, None], m.shape), index=m.index, columns=m.columns
        )
        lag = clock - clock.where(event).ffill()
        age = lag.loc[dates].where(nonzero).stack()
        p = out / "raw" / name
        target = pd.read_parquet(p / "target.parquet")
        count = int(obs.values.sum())
        result[name] = {
            "events": count,
            "days": int(obs.any(axis=1).sum()),
            "by_year": {str(k): int(v) for k, v in obs.sum(axis=1).groupby(dates.year).sum().items()},
            "by_industry": {str(k): int(v) for k, v in sector.value_counts().items()},
            "next_buy_denied": int((obs & ~buy.loc[dates]).values.sum()),
            "next_sell_denied": int((obs & ~sell.loc[dates]).values.sum()),
            "nonzero_stock_days": int(nonzero.values.sum()),
            "flat_days": int((signal.nunique(axis=1) < 2).sum()),
            "median_sessions_since_hit": float(age.median()) if len(age) else None,
            "mean_target_long": float(target.clip(lower=0).sum(axis=1).mean()),
        }
    return result


def archive(data, out, meta, r, groups):
    task = data["task"]
    mask = panel_hash(data["mask"])
    manifest = {
        "context": r["context"],
        "task": task.id,
        "mask": mask,
        "fields": meta["key"],
        "inputs": r["inputs"],
        "signals": {**data["meta"]["files"], **meta["files"]},
        "code": {
            p.name: file_hash(p) for p in (Path(__file__), Path(__file__).with_name("cn_pairs.py"))
        },
        "evidence": digest(groups),
    }
    uid = digest(manifest)
    catalog = read(SPEC)
    doc = {
        "format": "factor-results@1",
        "task_id": task.id,
        "snapshot": task.snapshot,
        "start": task.start,
        "end": task.end,
        "days": len(data["mask"]) - 62,
        "experiment": uid,
        "evaluator_version": "cn36@1",
        "cost_bp": task.cost_bp,
        "source": str(out),
        "evaluations": [
            {
                "formula_id": data["ids"][k],
                "stage": mode,
                "mask": mask,
                "transform": "fractional_quintile"
                if catalog.get(k, {}).get("channel") == "event"
                else "rank_quintile",
                "metrics": v,
            }
            for mode in ("raw", "joint")
            for k, v in r[mode].items()
        ],
    }
    db = out / "factors.sqlite3"
    results = out / f"{uid}.json"
    if results.exists() and read(results) != doc:
        raise ValueError("Changed result")
    write(results, doc)
    with Library(db, task) as lib:
        register(lib, {**data, "ids": {k: v for k, v in data["ids"].items() if k not in catalog}})
        for k, v in catalog.items():
            row = lib.register(
                request_id="cn36@1-" + k,
                alias=k,
                family=v["family"],
                formula=v["formula"],
                origin="rule",
                policy="cn36@1",
                reason=v["source"],
            )
            if row["child"] != data["ids"][k]:
                raise ValueError("Identity mismatch")
        import_results(lib, results)
        save_records(lib, uid, manifest, groups)
        if digest(load_records(lib, uid)) != digest(groups) or len(lib.list()) != 36:
            raise ValueError("Archive mismatch")
        audit = lib.audit()
    return {"study_id": uid, "db": str(db), "artifacts": str(out), "manifest": manifest, "audit": audit}


def publish():
    data, out, meta, r = stage36()
    catalog = read(SPEC)
    dedup, pairs = study_pairs(data, out, catalog)
    if len(pairs) != 630:
        raise ValueError("Incomplete neighbourhoods")
    events = event_notes(data, out)
    recipes = {}
    for k, f in data["formulas"].items():
        plan = data["task"].compile(f)
        lag = max((EXTRA.get(x.field, 0) for x in plan.order), default=0)
        recipes[k] = dict(
            catalog.get(k, {}),
            formula=f,
            id=data["ids"][k],
            history=plan.root.history,
            external_history=60 if k == "LOWBETA" else lag,
            full_history=bool(plan.stateful),
        )
    groups = {
        "neighbours": pairs,
        "selectors": dedup,
        "events": events,
        "blends": r["blends"],
        "catalog": recipes,
    }
    packet = archive(data, out, meta, r, groups)
    report = dict(
        **packet,
        task=asdict(data["task"]),
        status="historical_only",
        admissions=[],
        matched=int(data["mask"].iloc[60:-2].values.sum()),
        days=len(data["mask"]) - 62,
        audit_fields=meta["audit"],
        events=events,
        catalog=recipes,
        dedup=dedup,
        raw=r["raw"],
        joint=r["joint"],
        blends=r["blends"],
    )
    write(PAIRS, pairs)
    write(REPORT, report)
    verify()
    return report


def verify():
    from .models import TaskSpec

    r = read(REPORT)
    with Library(Path(r["db"]), TaskSpec(**r["task"])) as lib:
        rows = load_records(lib, r["study_id"])
        if (
            rows
            != {
                "neighbours": read(PAIRS),
                "selectors": r["dedup"],
                "events": r["events"],
                "blends": r["blends"],
                "catalog": r["catalog"],
            }
            or digest(rows) != r["manifest"]["evidence"]
        ):
            raise ValueError("Evidence mismatch")
        for k, recipe in r["catalog"].items():
            if lib.resolve(k) != recipe["id"]:
                raise ValueError("Alias mismatch")
            for mode in ("raw", "joint"):
                daily = pd.read_parquet(Path(r["artifacts"]) / mode / k / "daily.parquet")
                if abs(daily.net_bp.mean() - r[mode][k]["net_bp"]) > 1e-9:
                    raise ValueError("Daily replay mismatch")
        return lib.audit()
