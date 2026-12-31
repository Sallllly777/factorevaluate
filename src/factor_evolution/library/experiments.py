"""Additional completed experiments, one immutable, task-specific JSON document per import."""

import json
from datetime import date
from hashlib import sha256
from pathlib import Path

from ..expression.contracts import digest
from .models import encode, require_text
from .schema import writer


def import_results(lib, path):
    """Store external observations without treating them as verified calculations."""
    path = Path(path)
    raw = path.read_bytes()
    doc = json.loads(raw)
    if not isinstance(doc, dict) or doc.get("format") != "factor-results@1":
        raise ValueError("Unknown results format")
    task = lib.task
    if doc["task_id"] != task.id or doc["snapshot"] != task.snapshot or doc["cost_bp"] != task.cost_bp:
        raise ValueError("Result task, snapshot or fee mismatch")
    start, end = date.fromisoformat(doc["start"]), date.fromisoformat(doc["end"])
    if not date.fromisoformat(task.start) <= start <= end <= date.fromisoformat(task.end):
        raise ValueError("Result outside task window")
    if type(doc["days"]) is not int or not 1 <= doc["days"] <= (end - start).days + 1:
        raise ValueError("Invalid result days")
    require_text(doc["experiment"], doc["evaluator_version"], doc["source"])
    archive = digest(["factor-results@1", task.id, doc["experiment"]])
    meta = encode(
        {
            "file": path.name,
            "sha256": sha256(raw).hexdigest(),
            "status": "reported",
            "source": doc["source"],
            "source_time": doc.get("available_at"),
        }
    )
    items = doc["evaluations"]
    if not isinstance(items, list) or not items:
        raise ValueError("Expected evaluations")
    with writer(lib.db):
        existing = lib.db.execute("SELECT manifest FROM archives WHERE id=?", (archive,)).fetchone()
        if existing:
            if meta != existing[0]:
                raise ValueError("Experiment changed. Create a new experiment version.")
            return False
        lib._freeze()
        lib.db.execute("INSERT INTO archives VALUES(?,?,?)", (archive, task.id, meta))
        runs = {}
        for i, item in enumerate(items):
            key = lib.resolve(item["formula_id"])
            if key != item["formula_id"]:
                raise ValueError("Use a full formula ID, not an alias")
            if key not in runs:
                spec = {k: v for k, v in doc.items() if k != "evaluations"}
                spec["status"] = "reported"
                runs[key] = digest([archive, task.id, key])
                lib.db.execute(
                    "INSERT INTO runs VALUES(?,?,?,?,?)",
                    (runs[key], task.id, archive, key, encode(spec)),
                )
            stage, mask, transform = (item[k] for k in ("stage", "mask", "transform"))
            require_text(stage, mask, transform)
            metrics = item["metrics"]
            if not isinstance(metrics, dict) or not metrics:
                raise ValueError("Missing metrics")
            uid = digest(["evaluation@1", runs[key], stage, mask, transform])
            lib.db.execute(
                "INSERT INTO evaluations VALUES(?,?,?,?,?,?,?,?)",
                (
                    uid,
                    runs[key],
                    stage,
                    mask,
                    transform,
                    encode(metrics),
                    f"/evaluations/{i}/metrics",
                    digest(metrics),
                ),
            )
    return True
