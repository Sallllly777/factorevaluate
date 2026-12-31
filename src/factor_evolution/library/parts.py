"""Versioned, named views over the same typed computation nodes."""

import json

from .models import encode, require_text, subtree
from .schema import writer

# Each template has a compiled example. Its argument positions are explicit, never inferred by name.
SEED_PARTS = (
    ("price_change", "atom", "A", [0, 0], {}),
    ("close_position", "atom", "B", [0, 0, 0], {}),
    ("mean_volume", "atom", "V", [0, 1], {}),
    ("volume_ratio", "atom", "V", [0], {}),
    ("reversal", "signal", "A", [], {}),
    ("low_close", "signal", "B", [], {}),
    ("relative_volume", "signal", "V", [], {}),
    ("rank_reversal", "template", "A", [], {"window": [0, 0, 1]}),
    ("rank_volume", "template", "V", [], {"window": [0, 1, 1]}),
    ("product", "template", "AV", [], {"left": [0], "right": [1]}),
    ("limit_change", "template", "cap02", [], {"signal": [0], "step": [1]}),
)


def define(lib, name, kind, ref, path, slots, version=1):
    require_text(name)
    if type(version) is not int or version < 1 or (kind == "template") != bool(slots):
        raise ValueError("Invalid template version or slots")
    if kind not in {"atom", "signal", "template"}:
        raise ValueError("Unknown component type")
    root = lib.resolve(ref)
    tree = subtree(lib.get(root)["tree"], path)
    plan = lib.task.compile(tree)
    paths = []
    for label, p in slots.items():
        require_text(label)
        if not isinstance(p, list) or not p or any(p[: len(q)] == q or q[: len(p)] == p for q in paths):
            raise ValueError("Overlapping or invalid template slots")
        subtree(tree, p)
        paths.append(p)
    key = (lib.task_id, name, version)
    spec = encode({"example": root, "path": path, "slots": slots})
    row = lib.db.execute(
        "SELECT node,kind,spec FROM parts WHERE task=? AND name=? AND version=?", key
    ).fetchone()
    expected = (plan.root.digest, kind, spec)
    if row and tuple(row) != expected:
        raise ValueError("Component version conflict")
    if not row:
        lib.db.execute("INSERT INTO parts VALUES(?,?,?,?,?,?)", (*key, *expected))


def install_seed_parts(lib):
    for item in SEED_PARTS:
        define(lib, *item)


class ComponentCatalog:
    def define_part(self, name, kind, ref, *, path=(), slots=None, version=1):
        with writer(self.db):
            define(self, name, kind, ref, path, slots or {}, version)

    def parts(self, kind=None):
        rows = self.db.execute(
            """SELECT p.*,n.spec AS contract FROM parts p JOIN nodes n ON n.id=p.node
            WHERE task=? AND (? IS NULL OR p.kind=?) ORDER BY name,version""",
            (self.task_id, kind, kind),
        )
        return [
            {**dict(r), "spec": json.loads(r["spec"]), "contract": json.loads(r["contract"])}
            for r in rows
        ]

    def instantiate(self, name, bindings=None, version=1):
        """Bind template slots to registered factors, named parts or typed expression trees."""
        row = self.db.execute(
            "SELECT node,spec FROM parts WHERE task=? AND name=? AND version=?",
            (self.task_id, name, version),
        ).fetchone()
        if not row:
            raise KeyError((name, version))
        spec = json.loads(row["spec"])
        bindings = {} if bindings is None else bindings
        if not isinstance(bindings, dict) or set(bindings) - spec["slots"].keys():
            raise ValueError("Unknown template slot")
        edits = []
        for slot, arg in bindings.items():
            if not isinstance(arg, dict) or "path" in arg:
                raise ValueError("Use a ref, part or value")
            edits.append({"path": spec["path"] + spec["slots"][slot], **arg})
        plan = self.assemble(spec["example"], edits)
        result = self.task.compile(subtree(plan.root.tree(), spec["path"]))
        if not bindings and result.root.digest != row["node"]:
            raise ValueError("Stored component mismatch")
        return result

    def uses(self, name, version=1):
        key = self.instantiate(name, version=version).root.digest
        return [
            r[0]
            for r in self.db.execute(
                """WITH RECURSIVE upstream(id) AS (
            SELECT ? UNION SELECT node FROM inputs JOIN upstream ON child=upstream.id)
            SELECT alias FROM registrations JOIN upstream ON factor=id WHERE task=? ORDER BY alias""",
                (key, self.task_id),
            )
        ]
