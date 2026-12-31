"""Task-scoped factor registry. Only successful births and inferred links enter the DAG."""

import json
from dataclasses import asdict
from datetime import UTC, datetime

from ..expression.contracts import digest
from .models import TaskSpec, component, encode, formula_spec, replace, require_text, subtree
from .parts import ComponentCatalog
from .schema import TABLES, connect, writer


class Library(ComponentCatalog):
    def __init__(self, path, task):
        self.db = connect(path)
        # Detach nested dictionaries from caller-owned objects.
        self._spec = encode(asdict(task))
        self.task_id = task.id

    @property
    def task(self):
        return TaskSpec(**json.loads(self._spec))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def _freeze(self):
        self._put("tasks", self.task_id, self._spec)

    def _put(self, table, key, spec):
        row = self.db.execute(f"SELECT spec FROM {table} WHERE id=?", (key,)).fetchone()
        if row is None:
            self.db.execute(f"INSERT INTO {table} VALUES(?,?)", (key, spec))
            return True
        if row[0] != spec:
            raise ValueError(f"Conflicting frozen {table} record")
        return False

    def _register(self, alias, plan, family):
        require_text(alias, family)
        key = plan.root.digest
        if len(alias) == 64 and all(c in "0123456789abcdef" for c in alias):
            raise ValueError("Aliases cannot be formula IDs")
        row = self.db.execute(
            "SELECT factor,family FROM registrations WHERE task=? AND alias=?", (self.task_id, alias)
        ).fetchone()
        if row and tuple(row) != (key, family):
            raise ValueError("Alias conflict. Use a new alias or task.")
        known = self.db.execute(
            "SELECT family FROM registrations WHERE task=? AND factor=?", (self.task_id, key)
        ).fetchone()
        if known and known[0] != family:
            raise ValueError("Conflicting family within task")
        for n in plan.order:
            if self._put("nodes", n.digest, encode(component(n))):
                self.db.executemany(
                    "INSERT INTO inputs VALUES(?,?,?)",
                    [(n.digest, i, arg.digest) for i, arg in enumerate(n.args)],
                )
        self._put("factors", key, encode(formula_spec(plan)))
        self._put("families", family, encode({"name": family, "classification": "economic@1"}))
        if not row:
            self.db.execute(
                "INSERT INTO registrations VALUES(?,?,?,?)", (self.task_id, alias, key, family)
            )
        return known is not None

    def resolve(self, ref):
        row = self.db.execute(
            """SELECT factor FROM registrations
           WHERE task=? AND (alias=? OR factor=?)""",
            (self.task_id, ref, ref),
        ).fetchone()
        if not row:
            raise KeyError(ref)
        return row[0]

    def list(self, family=None):
        return [
            dict(r)
            for r in self.db.execute(
                """SELECT alias,factor,family FROM registrations
             WHERE task=? AND (? IS NULL OR family=?) ORDER BY alias""",
                (self.task_id, family, family),
            )
        ]

    def get(self, ref):
        key = self.resolve(ref)
        spec = json.loads(self.db.execute("SELECT spec FROM factors WHERE id=?", (key,)).fetchone()[0])
        entries = [r for r in self.list() if r["factor"] == key]
        return {
            **spec,
            "formula_id": key,
            "aliases": [r["alias"] for r in entries],
            "family": entries[0]["family"],
        }

    def components(self, ref):
        key = self.resolve(ref)
        nodes = {}

        def visit(uid):
            if uid in nodes:
                return
            spec = json.loads(
                self.db.execute("SELECT spec FROM nodes WHERE id=?", (uid,)).fetchone()[0]
            )
            children = [
                r[0]
                for r in self.db.execute("SELECT child FROM inputs WHERE node=? ORDER BY slot", (uid,))
            ]
            nodes[uid] = {**spec, "inputs": children}
            for child in children:
                visit(child)

        visit(key)
        return nodes

    def assemble(self, ref, edits=()):
        """Expand the interned template. Revalidate the complete edited tree and its types."""
        key = self.resolve(ref)
        nodes = self.components(key)

        def expand(uid):
            node = nodes[uid]
            shape = node["expression"]
            if isinstance(shape, dict) and "op" in shape:
                return {**shape, "args": [expand(x) for x in node["inputs"]]}
            return shape

        tree = expand(key)
        if self.task.compile(tree).root.digest != key:
            raise ValueError("Stored component identity mismatch")
        paths = []
        for edit in edits:
            path = edit["path"]
            if not isinstance(path, list) or any(
                p[: len(path)] == path or path[: len(p)] == p for p in paths
            ):
                raise ValueError("Overlapping or invalid edits")
            if set(edit) == {"path", "ref"}:
                value = self.get(edit["ref"])["tree"]
            elif set(edit) in ({"path", "part"}, {"path", "part", "version"}):
                value = self.instantiate(edit["part"], version=edit.get("version", 1)).root.tree()
            elif set(edit) == {"path", "value"}:
                value = edit["value"]
            else:
                raise ValueError("Expected exactly one replacement per path")
            tree = replace(tree, path, value)
            paths.append(path)
        return self.task.compile(tree)

    def _event(self, eid, request, outcome, child, detail, parents):
        self.db.execute(
            "INSERT INTO events VALUES(?,?,?,?,?,?,?)",
            (
                eid,
                self.task_id,
                encode(request),
                outcome,
                child,
                encode(detail),
                datetime.now(UTC).isoformat(),
            ),
        )
        self.db.executemany(
            "INSERT INTO parents VALUES(?,?,?)", [(eid, i, parent) for i, parent in enumerate(parents)]
        )
        return self.event(eid)

    def event(self, eid):
        row = self.db.execute(
            "SELECT * FROM events WHERE task=? AND id=?", (self.task_id, eid)
        ).fetchone()
        if not row:
            raise KeyError(eid)
        parents = [
            p[0]
            for p in self.db.execute("SELECT parent FROM parents WHERE event=? ORDER BY slot", (eid,))
        ]
        return {
            **dict(row),
            "parents": parents,
            "request": json.loads(row["request"]),
            "detail": json.loads(row["detail"]),
        }

    def history(self, ref=None):
        key = None if ref is None else self.resolve(ref)
        return [
            self.event(row[0])
            for row in self.db.execute(
                """SELECT id FROM events
            WHERE task=? AND (? IS NULL OR child=? OR id IN (SELECT event FROM parents WHERE parent=?))
            ORDER BY rowid""",
                (self.task_id, key, key, key),
            )
        ]

    def register(
        self,
        *,
        request_id,
        alias,
        family,
        formula,
        origin,
        reason,
        parents=(),
        edit="seed",
        path=(),
        policy=None,
        probability=None,
        model=None,
    ):
        """A caller retry reuses request_id. A distinct attempt at a known formula is a revisit."""
        require_text(request_id, alias, family, origin, reason, edit)
        if (
            origin not in {"human", "rule", "model"}
            or (origin == "rule" and not policy)
            or (origin == "model" and not model)
        ):
            raise ValueError("Missing origin or version")
        if probability is not None and (
            type(probability) not in (int, float) or not 0 <= probability <= 1
        ):
            raise ValueError("Invalid selection probability")
        if (
            not isinstance(parents, (tuple, list))
            or not isinstance(path, (tuple, list))
            or (path and not parents)
        ):
            raise ValueError("Invalid parents or path")
        req = {
            "request_id": request_id,
            "alias": alias,
            "family": family,
            "formula": formula,
            "origin": origin,
            "reason": reason,
            "parents": parents,
            "edit": edit,
            "path": path,
            "policy": policy,
            "probability": probability,
            "model": model,
        }
        eid = digest(["proposal@1", self.task_id, request_id])
        with writer(self.db):
            self._freeze()
            old = self.db.execute("SELECT request FROM events WHERE id=?", (eid,)).fetchone()
            if old:
                if old[0] != encode(req):
                    raise ValueError("Request ID already used with different content")
                return self.event(eid)
            ids = [self.resolve(p) for p in parents]
            try:
                plan = self.task.compile(formula)
                before = self.get(ids[0])["tree"] if ids else None
                after = plan.root.tree()
                change = {"before": subtree(before, path), "after": subtree(after, path)}
                if path and replace(self.get(ids[0])["tree"], path, change["after"]) != after:
                    raise ValueError("Undeclared changes outside the edit path")
            except ValueError as exc:
                return self._event(eid, req, "rejected", None, {"error": str(exc)}, ids)
            known = self._register(alias, plan, family)
            return self._event(eid, req, "revisit" if known else "birth", plan.root.digest, change, ids)

    def related(self, ref, *, direction="parents", recursive=False):
        key = self.resolve(ref)
        source, target = {"parents": ("child", "parent"), "children": ("parent", "child")}[direction]
        rows = self.db.execute(
            f"""WITH RECURSIVE walk(id) AS (
            SELECT {target} FROM edges WHERE task=? AND {source}=?
            UNION SELECT e.{target} FROM edges e JOIN walk w ON e.{source}=w.id
                WHERE e.task=? AND ?)
            SELECT DISTINCT alias FROM registrations JOIN walk ON factor=walk.id
                WHERE task=? ORDER BY alias""",
            (self.task_id, key, self.task_id, recursive, self.task_id),
        )
        return [row[0] for row in rows]

    def evaluations(self, ref):
        rows = self.db.execute(
            """SELECT e.*,r.archive,r.spec FROM evaluations e
            JOIN runs r ON r.id=e.run WHERE r.task=? AND r.factor=? ORDER BY r.archive,e.stage""",
            (self.task_id, self.resolve(ref)),
        )
        return [
            {**dict(r), "spec": json.loads(r["spec"]), "metrics": json.loads(r["metrics"])}
            for r in rows
        ]

    def audit(self):
        if (
            self.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or self.db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("Database integrity failure")
        task = self.db.execute("SELECT spec FROM tasks WHERE id=?", (self.task_id,)).fetchone()
        if task and task[0] != self._spec:
            raise ValueError("Task drift")
        for part in self.parts():
            self.instantiate(part["name"], version=part["version"])
        for entry in self.list():
            key = entry["factor"]
            plan = self.assemble(key)
            nodes = self.components(key)
            for n in plan.order:
                spec = nodes[n.digest]
                if spec.pop("inputs") != [arg.digest for arg in n.args] or encode(spec) != encode(
                    component(n)
                ):
                    raise ValueError("Component contract mismatch")
            stored = self.db.execute("SELECT spec FROM factors WHERE id=?", (key,)).fetchone()[0]
            if encode(formula_spec(plan)) != stored:
                raise ValueError("Changed formula contract")
            for result in self.evaluations(key):
                if digest(result["metrics"]) != result["metrics_hash"]:
                    raise ValueError("Changed evaluation")
        return {
            "schema": self.db.execute("PRAGMA user_version").fetchone()[0],
            "task_id": self.task_id,
            "database_counts": {
                t: self.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                for t in (*TABLES, "edges")
            },
        }
