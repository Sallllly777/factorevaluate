"""One reviewed archive adapter. Archived structures never imply past research decisions."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from ..data.store import manifest
from ..expression.contracts import build_record, digest
from ..expression.research import RISK, file_hash
from .models import TaskSpec, encode
from .parts import install_seed_parts
from .schema import writer

ARCHIVE = "hs300-neutral@1"
PREVIEW = "reports/library_preview_v1.json"
LOCK = "185263602fcb5e163cc6271acfb9d67c11badc6501f0c26e3c0f4421f9798072"
STAGES = {"unrestricted", "complete", "raw", "industry", "size", "styles", "joint"}
ORDER = ("A", "B", "V", "R", "AV", "cap02")
EXTRA = {
    ".local/runs/neutral-20261227-092332/daily.csv": "9d17fba5427c389c235fe9e5ca2d7edbeab63bb3a1213e32e375e098b25bd7cc",
    "contracts/cn_exits_2025.json": "9eb2fa9d773fd08f7a5095a2aea501fadfbff369fb6cfa5badb5725b9f62c3ec",
    ".local/runs/unified-20261226-200755/verified_limits.parquet": "6627446f7dfb75df86692de71f8f818b6fe42f5966e100d94a7a8e85278ea0d4",
    ".local/runs/supplements-20261226-194324/members_research.parquet": "afee70abd7f5776a7ed60404cc777c493b1b3ba31da707b7f24e5c0f7c882b1c",
    ".local/runs/supplements-20261226-194324/estimated_float_mv.parquet": "a5ac87b513c0d896337fa5db23b0d9bf569936cd4cc5d3f011940e81fed1b9ae",
}


def _read(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Archive file changed: {path.name}")
    return json.loads(raw)


def seed_task(root=Path(".")):
    index = _read(Path(root) / PREVIEW, LOCK)
    return TaskSpec(
        snapshot=index["snapshot"],
        fields={
            "open": "price",
            "high": "price",
            "low": "price",
            "close": "price",
            "volume": "shares",
            "amount": "money",
            **RISK,
        },
        start=index["calendar"][0],
        end=index["calendar"][1],
        data_cutoff="2025-12-31",
        budget={"additional_evaluations": 0, "model_calls": 0, "tokens": 0},
        cost_bp=5,
        universe="hs300-research@1",
        baseline="same_formula/matched/raw",
        split="development_only",
        profile=index["profile"],
    )


def _artifacts(root, report):
    snap = Path(".local/snapshots") / report["snapshot"]
    meta = manifest(root / snap)
    paths = {
        **EXTRA,
        "tools/experiment_neutral.py": report["script"],
        **{(Path(report["companion"]) / k).as_posix(): v for k, v in report["files"].items()},
    }
    for name, expected in paths.items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Input changed: {name}")
    return {
        **paths,
        (snap / "bars.parquet").as_posix(): meta["parquet_sha256"],
        (snap / "manifest.json").as_posix(): file_hash(root / snap / "manifest.json"),
    }


def import_seed(lib, root=Path(".")):
    root = Path(root)
    index = _read(root / PREVIEW, LOCK)
    report = _read(root / index["source"], index["source_sha256"])
    if lib.task_id != seed_task(root).id or report["build"] != build_record():
        raise ValueError("Historical task or expression engine mismatch")
    if (
        report["snapshot"] != lib.task.snapshot
        or [report["first"], report["last"], report["days"]] != index["calendar"]
    ):
        raise ValueError("Source calendar or snapshot mismatch")
    files = {PREVIEW: LOCK, index["source"]: index["source_sha256"], **_artifacts(root, report)}
    content = encode(
        {
            "id": ARCHIVE,
            "task": asdict(lib.task),
            "files": files,
            "build": report["build"],
            "calendar": index["calendar"],
            "coverage": report["coverage"],
            "source_time": None,
        }
    )
    with writer(lib.db):
        lib._freeze()
        old = lib.db.execute("SELECT manifest FROM archives WHERE id=?", (ARCHIVE,)).fetchone()
        if old:
            if old[0] != content:
                raise ValueError("Archive ID conflict")
            install_seed_parts(lib)
            return False
        lib.db.execute("INSERT INTO archives VALUES(?,?,?)", (ARCHIVE, lib.task_id, content))
        _insert(lib, index, report)
        install_seed_parts(lib)
    return True


def _insert(lib, index, report):
    relations = {r["child"]: r for r in index["relations"]}
    runs = {}
    for alias in ORDER:
        key = index["aliases"][alias]
        entry = index["factors"][key]
        plan = lib.task.compile(report["formulas"][alias])
        if key != plan.root.digest or plan.root.tree() != entry["tree"]:
            raise ValueError("Seed compilation mismatch")
        lib._register(alias, plan, entry["family"])
        nodes = lib.components(key)
        for uid, node in nodes.items():
            if node["contract"] != index["nodes"][uid].get("contract"):
                raise ValueError("Operator contract mismatch")
        rel = relations.get(key, {})
        parents = rel.get("parents", [])
        if parents and (
            parents != [a.digest for a in plan.root.args if a.value is None]
            or rel["op"] != plan.root.op.name
        ):
            raise ValueError("Structure mismatch")
        request = {
            "origin": "archive",
            "archive": ARCHIVE,
            "alias": alias,
            "formula": entry["formula"],
            "edit": rel.get("op"),
            "chronology_known": False,
            "reason": None,
            "policy": None,
        }
        lib._event(
            digest([ARCHIVE, key]),
            request,
            "inferred",
            key,
            {"basis": "structural" if parents else "seed", "source_time": None},
            parents,
        )
        rid = digest([ARCHIVE, lib.task_id, key])
        runs[key] = rid
        spec = {
            "status": "archived",
            "days": report["days"],
            "alias": alias,
            "source": index["source"],
            "cost_bp": lib.task.cost_bp,
            "start": report["first"],
            "end": report["last"],
            "score_order": ["published_signal", "mask", "transform", "quintiles"],
            "selection": "long_short_20pct_each_unit",
            "research_cost": None,
        }
        lib.db.execute(
            "INSERT INTO runs VALUES(?,?,?,?,?)", (rid, lib.task_id, ARCHIVE, key, encode(spec))
        )
    seen = set()
    for item in index["evaluations"]:
        key = item["formula_id"]
        alias = index["factors"][key]["alias"]
        rid = runs[key]
        stage = item["stage"]
        values = report["metrics"][alias][stage]
        mask = stage if stage in {"unrestricted", "complete"} else "matched"
        transform = report["stages"].get(stage, "s")
        if (
            item["metrics_digest"] != digest(values)
            or item["mask"] != mask
            or item["transform"] != transform
            or item["source_pointer"] != f"/metrics/{alias}/{stage}"
        ):
            raise ValueError("Invalid evaluation")
        uid = digest(["evaluation@1", rid, stage, mask, transform])
        lib.db.execute(
            "INSERT INTO evaluations VALUES(?,?,?,?,?,?,?,?)",
            (uid, rid, stage, mask, transform, encode(values), item["source_pointer"], digest(values)),
        )
        seen.add((alias, stage))
    if seen != {(name, stage) for name in ORDER for stage in STAGES}:
        raise ValueError("Incomplete evaluation matrix")
