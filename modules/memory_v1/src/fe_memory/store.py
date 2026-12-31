"""Append-only SQLite projections. No query of historical review files from a replay."""

import json
import sqlite3
from datetime import datetime, timezone

from .base import check, digest

TABLES = ("source_event", "edit_edge", "comparison", "experience", "choice_log", "retirement")


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def diff(old, new, path=()):
    if old == new:
        return []
    if (
        isinstance(old, dict)
        and isinstance(new, dict)
        and old.keys() == new.keys()
        and old.get("op") == new.get("op")
    ):
        return [x for k in sorted(old) for x in diff(old[k], new[k], (*path, k))]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [x for k, (a, b) in enumerate(zip(old, new, strict=True)) for x in diff(a, b, (*path, k))]
    return [dict(path=list(path), old=old, new=new)]


def edge(parent, child):
    def normalized(n):
        return dict(formula=n.get("tree", n.get("formula")), plan=n["plan"])

    changes = diff(normalized(parent), normalized(child))
    check(changes and parent["plan_id"] != child["plan_id"], "Missing edit")
    return dict(
        parent=parent["plan_id"],
        child=child["plan_id"],
        changes=changes,
        parent_formula=parent["id"],
        child_formula=child["id"],
    )


def classify(row):
    if not row.get("evaluated", True):
        return [row["status"]]
    p, a = row["parent_gain"], row["anchor_gain"]
    labels = list(row["reasons"])
    if p > 0 and a < 0:
        labels.append("repair_only")
    if row["gross"] > 0 and p <= 0:
        labels.append("lost_to_fees")
    if row["accepted"]:
        labels.append("train_admission")
    check(abs(row["gross"] - row["cost"] - p) < 1e-8, "P&L conflict")
    return labels


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        for table in TABLES:
            self.db.execute(f"""CREATE TABLE IF NOT EXISTS {table}(
                id TEXT PRIMARY KEY, body TEXT NOT NULL, inserted TEXT NOT NULL, checksum TEXT NOT NULL)""")
            for op in ("DELETE", "UPDATE"):
                self.db.execute(f"""CREATE TRIGGER IF NOT EXISTS lock_{table}_{op}
                  BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'sealed'); END""")
        self.db.execute("""CREATE INDEX IF NOT EXISTS cards ON comparison(
            json_extract(body,'$.market'), json_extract(body,'$.action'), json_extract(body,'$.end'))""")

    def put(self, table, uid, obj):
        check(table in TABLES)
        enc = canonical(obj)
        prev = self.db.execute(f"SELECT body FROM {table} WHERE id=?", (uid,)).fetchone()
        if prev:
            check(prev[0] == enc, "Conflicting replay: " + table + " " + uid)
            return
        t = now()
        self.db.execute(
            f"INSERT INTO {table} VALUES(?,?,?,?)", (uid, enc, t, digest([table, uid, enc, t]))
        )

    def rows(self, table, at=None):
        check(table in TABLES)
        limit = at or now()
        check(limit <= now(), "future cutoff")
        for uid, enc, t, h in self.db.execute(
            f"SELECT * FROM {table} WHERE inserted<=? ORDER BY id", (limit,)
        ):
            check(h == digest([table, uid, enc, t]), "Checksum mismatch")
            yield uid, json.loads(enc)

    def retire(self, key, reason):
        check(reason and key, "Missing retirement reason")
        self.put("retirement", key, dict(reason=reason))

    def visible(self, query, at=None):
        at = at or now()
        retired = {k for k, _ in self.rows("retirement", at)}
        rows = list(self.rows("comparison", at))
        # Corrections travel through the full dependency graph regardless of insertion order.
        while True:
            count = len(retired)
            retired.update(k for k, x in rows if any(p in retired for p in x.get("sources", [])))
            if count == len(retired):
                break
        for k, x in rows:
            check(k == x.get("id", k), "Identity mismatch")
            if k in retired or any(p in retired for p in x.get("sources", [])):
                continue
            if x.get("use") != "replay" or x.get("sealed", True) or x.get("inferred", True):
                continue
            if x.get("market") != "CN" or x.get("cost_bp") != 5 or x.get("contract") != query["contract"]:
                continue
            if not x.get("evaluated", True) or not x.get("protocol"):
                continue
            if not x.get("start") or not x.get("end") or not x["start"] <= x["end"] <= query["end"]:
                continue
            if x["task"] == "grid":
                if (
                    query["arm"] not in ("R1", "unanimous")
                    or k not in query["allowed"]
                    or x["arm"] != "shared"
                ):
                    continue
            elif (
                x["task"] != query["mode"]
                or x["arm"] != query["arm"]
                or (x["end"], x["g"]) >= (query["end"], query["g"])
            ):
                continue
            yield x

    def verify(self):
        check(self.db.execute("PRAGMA integrity_check").fetchone() == ("ok",))
        return {t: len(list(self.rows(t))) for t in TABLES}

    def close(self):
        self.db.commit()
        self.db.close()
