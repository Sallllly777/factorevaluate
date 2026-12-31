"""Append-only SQLite migrations. One writer per transaction, no external SQL files."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

APP_ID = 0x4645564C
MIGRATIONS = (
    """
CREATE TABLE tasks(id TEXT PRIMARY KEY NOT NULL, spec TEXT NOT NULL);
CREATE TABLE nodes(id TEXT PRIMARY KEY NOT NULL, spec TEXT NOT NULL);
CREATE TABLE inputs(node TEXT REFERENCES nodes NOT NULL, slot INTEGER NOT NULL,
    child TEXT REFERENCES nodes NOT NULL, PRIMARY KEY(node,slot), CHECK(node<>child));
CREATE INDEX input_child ON inputs(child);
CREATE TABLE factors(id TEXT PRIMARY KEY REFERENCES nodes NOT NULL, spec TEXT NOT NULL);
CREATE TABLE families(id TEXT PRIMARY KEY NOT NULL, spec TEXT NOT NULL);
CREATE TABLE registrations(task TEXT REFERENCES tasks NOT NULL, alias TEXT NOT NULL,
    factor TEXT REFERENCES factors NOT NULL, family TEXT REFERENCES families NOT NULL,
    PRIMARY KEY(task,alias), UNIQUE(task,factor,alias));
CREATE INDEX factor_alias ON registrations(task,factor);
CREATE TABLE archives(id TEXT PRIMARY KEY NOT NULL, task TEXT REFERENCES tasks NOT NULL,
    manifest TEXT NOT NULL, UNIQUE(task,id));
CREATE TABLE runs(id TEXT PRIMARY KEY NOT NULL, task TEXT NOT NULL,
    archive TEXT NOT NULL, factor TEXT NOT NULL REFERENCES factors, spec TEXT NOT NULL,
    FOREIGN KEY(task,archive) REFERENCES archives(task,id),
    UNIQUE(archive,factor));
CREATE TABLE evaluations(id TEXT PRIMARY KEY NOT NULL, run TEXT NOT NULL REFERENCES runs,
    stage TEXT NOT NULL, mask TEXT NOT NULL, transform TEXT NOT NULL, metrics TEXT NOT NULL,
    pointer TEXT NOT NULL, metrics_hash TEXT NOT NULL, UNIQUE(run,stage));
""",
    """
CREATE TABLE events(id TEXT PRIMARY KEY NOT NULL, task TEXT NOT NULL REFERENCES tasks,
    request TEXT NOT NULL, outcome TEXT NOT NULL CHECK(outcome IN ('birth','inferred','revisit','rejected')),
    child TEXT REFERENCES factors, detail TEXT NOT NULL, recorded_at TEXT NOT NULL,
    CHECK((outcome='rejected')=(child IS NULL)));
CREATE INDEX event_child ON events(task,child);
CREATE TABLE parents(event TEXT REFERENCES events NOT NULL, slot INTEGER NOT NULL,
    parent TEXT NOT NULL REFERENCES factors, PRIMARY KEY(event,slot));
CREATE INDEX parent_event ON parents(parent);
CREATE VIEW edges AS
    SELECT e.task, p.parent,e.child,e.id AS event,p.slot,e.outcome AS basis
    FROM events e JOIN parents p ON e.id=p.event
    WHERE e.outcome IN ('birth','inferred');
CREATE TRIGGER prevent_cycle BEFORE INSERT ON parents
BEGIN
    SELECT RAISE(ABORT,'Lineage cycle') WHERE EXISTS(
        WITH RECURSIVE reachable(id,task) AS (
            SELECT child,task FROM events WHERE id=NEW.event AND outcome IN ('birth','inferred')
            UNION
            SELECT edges.child,edges.task FROM edges
            JOIN reachable r ON edges.parent=r.id AND edges.task=r.task
        ) SELECT 1 FROM reachable WHERE id=NEW.parent);
END;
""",
    """
CREATE TABLE parts(task TEXT REFERENCES tasks NOT NULL, name TEXT NOT NULL,
    version INTEGER NOT NULL CHECK(version>0), node TEXT NOT NULL REFERENCES nodes,
    kind TEXT NOT NULL CHECK(kind IN ('atom','signal','template')), spec TEXT NOT NULL,
    PRIMARY KEY(task,name,version));
CREATE INDEX part_node ON parts(task,node);
""",
    """
CREATE TABLE studies(id TEXT PRIMARY KEY, task TEXT NOT NULL REFERENCES tasks,
    manifest TEXT NOT NULL, observed_at TEXT NOT NULL);
CREATE TABLE evidence(study TEXT REFERENCES studies NOT NULL, kind TEXT NOT NULL,
    label TEXT NOT NULL, record TEXT NOT NULL, checksum TEXT NOT NULL,
    PRIMARY KEY(study,kind,label));
""",
)
TABLES = (
    "tasks",
    "nodes",
    "inputs",
    "factors",
    "families",
    "registrations",
    "archives",
    "runs",
    "evaluations",
    "events",
    "parents",
    "parts",
    "studies",
    "evidence",
)


@contextmanager
def writer(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")
        with writer(db):
            app = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if app != APP_ID and (
                app or version or db.execute("SELECT 1 FROM sqlite_master").fetchone()
            ):
                raise ValueError("Not a factor library")
            if not 0 <= version <= len(MIGRATIONS):
                raise ValueError("Unsupported schema version")
            for i, script in enumerate(MIGRATIONS[version:], version + 1):
                # executescript commits implicitly, so feed complete statements one at a time.
                sql = ""
                for line in script.splitlines(keepends=True):
                    sql += line
                    if sqlite3.complete_statement(sql):
                        db.execute(sql)
                        sql = ""
                if sql.strip():
                    raise RuntimeError("Incomplete migration")
                db.execute(f"PRAGMA application_id={APP_ID}")
                db.execute(f"PRAGMA user_version={i}")
            if version < len(MIGRATIONS):
                for table in TABLES:
                    for op in ("UPDATE", "DELETE"):
                        db.execute(f"""CREATE TRIGGER IF NOT EXISTS fixed_{table}_{op}
                           BEFORE {op} ON {table}
                           BEGIN SELECT RAISE(ABORT,'Immutable record'); END""")
        return db
    except BaseException:
        db.close()
        raise
