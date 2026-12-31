"""Append-only, task-specific evidence. Audit data never doubles as decision memory."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from ..expression.contracts import digest
from .models import encode, require_text
from .schema import writer

CLOCKS = ("disclosed", "valued", "observed", "published")
SOURCES = {"local", "brain"}
KINDS = {
    "formula",
    "recipe",
    "neighbour",
    "pair",
    "result",
    "policy",
    "lineage",
    "note",
    "cohort",
    "decision",
}
CATEGORIES = {"fact", "hypothesis", "counterexample"}
APP_ID = 0x46453431


def utc():
    return datetime.now(UTC)


def stamp(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Expected a timezone-aware cutoff")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, isolation_level=None, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        with writer(db):
            version = db.execute("PRAGMA user_version").fetchone()[0]
            app = db.execute("PRAGMA application_id").fetchone()[0]
            if version == 0 and not app and not db.execute("select 1 from sqlite_master").fetchone():
                db.execute("""CREATE TABLE records(id TEXT PRIMARY KEY, task TEXT NOT NULL,
                    key TEXT NOT NULL, spec TEXT NOT NULL, inserted TEXT NOT NULL,
                    supersedes TEXT UNIQUE REFERENCES records(id), UNIQUE(task,key))""")
                db.execute("""CREATE TABLE budgets(id TEXT PRIMARY KEY, spec TEXT NOT NULL)""")
                db.execute("""CREATE TABLE journal(seq INTEGER PRIMARY KEY, scope TEXT REFERENCES budgets NOT NULL,
                    request TEXT NOT NULL, attempt INTEGER NOT NULL, state TEXT NOT NULL,
                    occurred TEXT NOT NULL, detail TEXT NOT NULL, UNIQUE(scope,request,attempt,state))""")
                db.execute("CREATE INDEX task_records ON records(task,inserted)")
                for table in ("records", "budgets", "journal"):
                    for op in ("UPDATE", "DELETE"):
                        db.execute(f"""CREATE TRIGGER lock_{table}_{op} BEFORE {op} ON {table}
                        BEGIN SELECT RAISE(ABORT,'Immutable research log'); END""")
                db.execute(f"PRAGMA application_id={APP_ID}")
                db.execute("PRAGMA user_version=1")
            elif version != 1 or app != APP_ID:
                raise ValueError("Not a fourth-batch store")
        return db
    except BaseException:
        db.close()
        raise


class Records:
    def __init__(self, path, task, *, sources=("local",), clock=utc):
        require_text(task)
        self.sources = frozenset(sources)
        if not self.sources or self.sources - SOURCES:
            raise ValueError("Unknown source permission")
        self.task = task
        self.db = connect(path)
        self.clock = clock

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def put(self, **item):
        return self.ingest([item])[0]

    def ingest(self, items):
        with writer(self.db):
            now = stamp(self.clock())
            return [self._add(now, **item) for item in items]

    def _add(
        self,
        now,
        *,
        key,
        kind,
        body,
        times,
        source="local",
        category="fact",
        parents=(),
        supersedes=None,
        sealed=False,
        inferred=False,
    ):
        require_text(key, kind, category, source)
        if source not in self.sources or kind not in KINDS or category not in CATEGORIES:
            raise ValueError("Invalid kind, source or category")
        if type(sealed) is not bool or type(inferred) is not bool or not isinstance(body, dict):
            raise ValueError("Malformed record")
        if set(times) != set(CLOCKS):
            raise ValueError("Declare every clock, use null for unknown")
        times = {k: stamp(v) if v is not None else None for k, v in times.items()}
        if not isinstance(parents, (tuple, list)):
            raise TypeError("Expected ordered parent ids")
        for uid in list(parents) + ([supersedes] if supersedes is not None else []):
            dep = self.db.execute(
                "SELECT spec FROM records WHERE task=? AND id=?", (self.task, uid)
            ).fetchone()
            if not dep:
                raise ValueError("Missing or cross-task reference")
            prior = json.loads(dep[0])
            if prior["source"] != source or (uid == supersedes and prior["kind"] != kind):
                raise ValueError("Incompatible provenance")
        spec = {
            "key": key,
            "kind": kind,
            "category": category,
            "source": source,
            "times": times,
            "parents": parents,
            "body": body,
            "sealed": sealed,
            "inferred": inferred,
            "supersedes": supersedes,
        }
        uid = digest(["record@1", self.task, spec])
        existing = self.db.execute(
            "SELECT id FROM records WHERE task=? AND key=?", (self.task, key)
        ).fetchone()
        if existing:
            if existing[0] != uid:
                raise ValueError("Frozen record changed")
            return uid
        self.db.execute(
            "INSERT INTO records VALUES(?,?,?,?,?,?)",
            (uid, self.task, key, encode(spec), now, supersedes),
        )
        return uid

    def view(self, as_of, *, kind=None, ref=None, family=None, category=None, fee_bp=None):
        limit = stamp(as_of)
        if limit > stamp(self.clock()):
            raise ValueError("Future cutoff")
        visible = {}
        for row in self.db.execute(
            "SELECT * FROM records WHERE task=? AND inserted<=? ORDER BY rowid", (self.task, limit)
        ):
            s = json.loads(row["spec"])
            if s["source"] not in self.sources or s["sealed"] or s["inferred"]:
                continue
            if any(v is None or v > limit for v in s["times"].values()):
                continue
            if digest(["record@1", self.task, s]) != row["id"]:
                raise ValueError("Record hash mismatch")
            visible[row["id"]] = {**s, "id": row["id"], "inserted": row["inserted"]}
        # Only visible corrections can retire evidence. Descendants of retired records
        # cannot silently inherit a new interpretation.
        active = {}
        for uid, s in visible.items():
            if not all(p in active for p in s["parents"]):
                continue
            old = s["supersedes"]
            if old:
                if old not in active:
                    continue
                retired = {old}
                for prior, item in active.items():
                    if any(p in retired for p in item["parents"]):
                        retired.add(prior)
                if any(p in retired for p in s["parents"]):
                    continue
                for prior in retired:
                    active.pop(prior)
            active[uid] = s
        return [
            s
            for s in active.values()
            if (kind is None or s["kind"] == kind)
            and (category is None or s["category"] == category)
            and (ref is None or ref in s["body"].get("refs", []) or s["id"] == ref)
            and (family is None or family in s["body"].get("families", []))
            and (fee_bp is None or s["body"].get("cost_bp") == fee_bp)
        ]

    def lineage(self, as_of, uid):
        index = {x["id"]: x for x in self.view(as_of)}
        if uid not in index:
            raise KeyError("Unknown visible object")
        graph = {}

        def visit(key):
            if key not in graph:
                graph[key] = index[key]
                for p in index[key]["parents"]:
                    visit(p)

        visit(uid)
        return graph
