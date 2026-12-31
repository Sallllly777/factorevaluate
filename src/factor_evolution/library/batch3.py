"""Publish a reproducible study to a task-scoped, append-only sibling database."""

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from ..expression.contracts import digest
from ..expression.research import file_hash
from .experiments import import_results
from .hs300 import HERE, fixture, read, write
from .models import TaskSpec, encode
from .population import LANES
from .race import race
from .registry import Library
from .schema import writer
from .similarity import fingerprint
from .study import panel_hash, stage

DB = HERE / "studies.sqlite3"
REPORT = Path("reports/m3_batch3.json")
TASK = Path("reports/m3_task.json")
FAMILIES = ("reversal", "trend", "timing", "candle", "volume", "risk_liquidity")


def register(lib, data):
    families = {k: f for f, lane in zip(FAMILIES, LANES, strict=True) for k in lane}
    parents = {"R": ["A", "B"], "AV": ["A", "V"], "cap02": ["AV"]}
    for k in sorted(data["ids"], key=lambda k: (k in parents, k == "cap02")):
        row = lib.register(
            request_id="catalog-v1-" + k,
            alias=k,
            family=families.get(k, "interaction" if k == "R" else "reversal_volume"),
            formula=data["formulas"][k],
            origin="rule",
            policy="m3-library@1",
            reason="Local catalog construction. Dependencies describe formula structure only.",
            parents=parents.get(k, []),
            edit="compose" if k in parents else "seed",
        )
        if row["child"] != data["ids"][k]:
            raise ValueError("Registration conflict: " + k)


def save_records(lib, uid, manifest, groups):
    with writer(lib.db):
        lib._freeze()
        prior = lib.db.execute("SELECT task,manifest FROM studies WHERE id=?", (uid,)).fetchone()
        if prior:
            if tuple(prior) != (lib.task_id, encode(manifest)):
                raise ValueError("Changed study")
            if digest(load_records(lib, uid)) != digest(groups):
                raise ValueError("Changed evidence")
            return False
        lib.db.execute(
            "INSERT INTO studies VALUES(?,?,?,?)",
            (uid, lib.task_id, encode(manifest), datetime.now(UTC).isoformat()),
        )
        for kind, records in groups.items():
            for name, value in records.items():
                lib.db.execute(
                    "INSERT INTO evidence VALUES(?,?,?,?,?)",
                    (uid, kind, name, encode(value), digest(value)),
                )
        return True


def load_records(lib, uid):
    import json

    result = {}
    for kind, name, value, checksum in lib.db.execute(
        """SELECT kind,label,record,checksum FROM evidence
          JOIN studies ON study=id WHERE study=? AND task=?""",
        (uid, lib.task_id),
    ):
        obj = json.loads(value)
        if digest(obj) != checksum:
            raise ValueError("Evidence mismatch")
        result.setdefault(kind, {})[name] = obj
    if not result:
        raise KeyError(uid)
    return result


def publish():
    data = fixture()
    folder, stage_data = stage(data)
    task = data["task"]
    uid = stage_data["key"]
    cached = folder / "race.json"
    contest = read(cached) if cached.exists() else race(data, folder)
    choices = read(folder / "choices.json")
    mask = panel_hash(data["mask"])
    info = data["meta"]["info"]["formulas"]
    inputs = {
        "task": task.id,
        "files": data["artifacts"],
        "signal_hashes": data["meta"]["files"],
        "mask": mask,
        "sources": stage_data["sources"],
        "root": str(folder),
        "signals": data["meta"]["key"],
        "state": data["meta"]["info"]["state_member_sha256"],
        "phase": "historical_replay_only",
    }
    groups = {
        "neighbours": stage_data["neighbours"],
        "experiments": stage_data["experiments"],
        "coverage": stage_data["coverage"],
        "cohorts": choices,
        "race": contest["arms"],
        "comparison": contest["rollup"],
        "random": contest["s1_sensitivity"],
        "random_picks": contest["random_picks"],
        "annual": stage_data["annual_coverage"],
        "candidates": {
            k: {
                "id": v,
                "shape": fingerprint(info[k]["tree"]),
                "history": info[k]["history"],
                "requires_full_history": info[k]["full_history"],
                "cache_key": info[k]["cache_key"],
                "formula": data["formulas"][k],
                "direction": "as_written",
                "external_warmup": 60 if k == "LOWBETA" else 0,
            }
            for k, v in data["ids"].items()
        },
    }
    doc = {
        "format": "factor-results@1",
        "task_id": task.id,
        "snapshot": task.snapshot,
        "start": task.start,
        "end": task.end,
        "days": len(data["mask"]) - 62,
        "experiment": uid,
        "evaluator_version": "raw@batch3",
        "cost_bp": task.cost_bp,
        "source": str(folder),
        "evaluations": [
            {
                "formula_id": data["ids"][k],
                "stage": "raw",
                "mask": mask,
                "transform": "rank_quintile",
                "metrics": v,
            }
            for k, v in stage_data["raw"].items()
        ],
    }
    results = folder / "results.json"
    if results.exists() and read(results) != doc:
        raise ValueError("Evaluation artifact drift")
    if not results.exists():
        write(results, doc)
    inputs["outputs"] = {
        str(p.relative_to(folder)): file_hash(p) for p in folder.rglob("*") if p.is_file()
    }
    inputs["evidence"] = digest(groups)
    with Library(DB, task) as lib:
        register(lib, data)
        import_results(lib, results)
        fresh = save_records(lib, uid, inputs, groups)
        audit = lib.audit()
        if len(lib.list()) != 24 or len(groups["neighbours"]) != 276:
            raise ValueError("Incomplete study")
    report = {
        "study_id": uid,
        "task_id": task.id,
        "db": str(DB),
        "artifacts": str(folder),
        "signal_days": doc["days"],
        "matched": int(data["mask"].iloc[60:-2].values.sum()),
        "fee_bp": task.cost_bp,
        "status": "exploratory_only",
        "admissions": [],
        "seconds": {
            "signals": data["meta"]["seconds"],
            "stage": stage_data["stage_seconds"],
            "race": contest["time"],
        },
        "race_executions": contest["account_executions"],
        "experiments": groups["experiments"],
        "decisions": {
            k: {p: {"members": v["members"], **v["development"]} for p, v in x["policies"].items()}
            for k, x in choices.items()
        },
        "comparison": groups["comparison"],
        "arms": groups["race"],
        "random": groups["random"],
        "standalone": stage_data["raw"],
        "audit": audit,
    }
    write(TASK, asdict(task))
    write(REPORT, report)
    return {"study_id": uid, "new": fresh, "report": str(REPORT), "audit": audit}


def fetch(action, ref=None, fold=None):
    import json

    report = read(REPORT)
    uid = report["study_id"]
    task = TaskSpec(**read(TASK))
    if report["task_id"] != task.id or not DB.exists():
        raise ValueError("No matching study")
    with Library(DB, task) as lib:
        records = load_records(lib, uid)
        manifest = json.loads(
            lib.db.execute("SELECT manifest FROM studies WHERE id=?", (uid,)).fetchone()[0]
        )
        if digest(records) != manifest["evidence"]:
            raise ValueError("Incomplete evidence")
        if action == "verify":
            from .study import sources

            if manifest["sources"] != {k.name: file_hash(k) for k in sources()}:
                raise ValueError("Study code version changed")
            for report_key, stored in (
                ("experiments", "experiments"),
                ("comparison", "comparison"),
                ("arms", "race"),
                ("random", "random"),
            ):
                if report[report_key] != records[stored]:
                    raise ValueError("Summary mismatch: " + report_key)
            if report["standalone"] != read(Path(manifest["root"]) / "stage.json")["raw"]:
                raise ValueError("Standalone metrics mismatch")
            for root, files in (
                (Path("."), manifest["files"]),
                (Path(manifest["root"]), manifest["outputs"]),
                (
                    HERE / "signals" / manifest["signals"],
                    {k + ".parquet": v for k, v in manifest["signal_hashes"].items()},
                ),
            ):
                for name, expected in files.items():
                    if file_hash(root / name) != expected:
                        raise ValueError("Changed artifact " + name)
            return lib.audit()
        if action == "neighbours":
            lib.resolve(ref)
            rows = records["cohorts"][fold]["pairs"] if fold else records["neighbours"]
            return sorted(
                [{"pair": k, **v} for k, v in rows.items() if ref in k.split("|")],
                key=lambda v: v["abs"] if v["abs"] is not None else -1,
                reverse=True,
            )
        if action == "cohort":
            return records["cohorts"][fold]
        if action == "contrast":
            return records["experiments"][ref]
        if action == "compare":
            return records["comparison"]
        if action == "screen":
            return {"metrics": records["coverage"], "catalog": records["candidates"]}
        if action == "export":
            return {"manifest": manifest, **records}
        raise ValueError("Unknown batch command")
