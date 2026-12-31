"""Bounded typed DAG. No Python evaluation, imports, or user-defined code in formulas."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256

from .derived import Recipe
from .operators import DEFAULT
from .parser import parse
from .registry import PRICE, RATIO, UNITS, Label, Operator


@dataclass(frozen=True)
class Node:
    digest: str
    dimension: tuple | Label | None
    history: int = 0
    field: str | None = None
    recipe_version: int | None = None
    literal_unit: str | None = None
    value: int | float | None = None
    op: Operator | None = None
    args: tuple = ()

    def tree(self):
        if self.op:
            return {
                "op": self.op.name,
                "version": self.op.version,
                "args": [a.tree() for a in self.args],
            }
        if self.literal_unit:
            return {"literal": self.value, "unit": self.literal_unit}
        if self.recipe_version:
            return {"field": self.field, "recipe_version": self.recipe_version}
        return {"field": self.field} if self.field else self.value


@dataclass(frozen=True)
class Plan:
    root: Node
    order: tuple[Node, ...]

    @property
    def stateful(self):
        return self.root.op is not None and self.root.op.axis == "stateful"

    @property
    def fields(self):
        return sorted({node.field for node in self.order if node.field})


def _check(kind, node):
    scalar = node.value is not None
    if kind in ("vector", "pit_money") or node.dimension in (Label.VECTOR, Label.PIT):
        if not isinstance(node.dimension, Label) or kind != node.dimension.value:
            raise ValueError("Disclosure fields require a matching typed operator")
        return
    if kind == "group" or node.dimension is Label.GROUP:
        if kind != "group" or node.dimension is not Label.GROUP:
            raise ValueError("Group labels require a group argument")
        return
    if node.literal_unit and kind != "number":
        raise ValueError("Typed literals are not window or control parameters")
    if kind in ("window", "pair_window", "ols_window"):
        minimum = {"window": 1, "pair_window": 2, "ols_window": 3}[kind]
        valid = scalar and type(node.value) is int and minimum <= node.value <= 2520
    elif kind == "ratio_number":
        valid = node.dimension == RATIO
    elif kind == "ratio_panel":
        valid = node.dimension == RATIO and not scalar
    elif kind == "positive":
        valid = scalar and node.value > 0
    elif kind == "probability":
        valid = scalar and 0 <= node.value <= 1
    elif kind == "unit_interval":
        valid = scalar and 0 < node.value <= 1
    elif kind == "price":
        valid = node.dimension == PRICE and not scalar
    elif kind == "predicate":
        valid = node.dimension is None
    else:
        valid = node.dimension is not None and (kind == "number" or not scalar)
    if not valid:
        raise ValueError(f"Expected {kind}")


def compile_formula(formula, fields, registry=DEFAULT):
    """Fields is a whitelist mapping names to economic units, never an entire database."""
    nodes = {}
    remaining = 128

    def walk(expr, depth):
        nonlocal remaining
        remaining -= 1
        if depth > 24 or remaining < 0:
            raise ValueError("Expression exceeds budget or is cyclic")
        props = {}
        if type(expr) in (int, float):
            if not -1e15 <= expr <= 1e15 or not math.isfinite(expr):
                raise ValueError("Invalid constant")
            value = int(expr) if int(expr) == expr else expr
            props.update(value=value, dimension=RATIO)
            key = ["number", value]
        elif isinstance(expr, dict) and set(expr) == {"literal", "unit"}:
            value, unit = expr["literal"], expr["unit"]
            if (
                type(value) not in (int, float)
                or not -1e15 <= value <= 1e15
                or unit not in ("price", "money", "shares")
            ):
                raise ValueError("Invalid dimensional literal")
            value = int(value) if int(value) == value else value
            props.update(value=value, dimension=UNITS[unit], literal_unit=unit)
            key = ["literal", value, unit]
        elif isinstance(expr, dict) and set(expr) in ({"field"}, {"field", "recipe_version"}):
            name = expr["field"]
            if not isinstance(name, str) or name not in fields:
                raise ValueError("Unknown or unavailable field")
            spec = fields[name]
            if isinstance(spec, Recipe):
                v = expr.get("recipe_version", spec.version)
                if type(v) is not int or v != spec.version:
                    raise ValueError("Unknown recipe version")
                props.update(
                    field=name, dimension=UNITS[spec.unit], history=spec.history, recipe_version=v
                )
                key = ["recipe", name, v, spec.unit]
            else:
                if "recipe_version" in expr:
                    raise ValueError("No recipe on raw field")
                props.update(field=name, dimension=UNITS[spec])
                key = ["field", name, spec]
        elif isinstance(expr, dict) and set(expr) in ({"op", "args"}, {"op", "version", "args"}):
            if not isinstance(expr["op"], str) or (
                "version" in expr and type(expr["version"]) is not int
            ):
                raise ValueError("Malformed operator")
            op = registry.resolve(expr["op"], expr.get("version"))
            if not isinstance(expr["args"], list) or len(expr["args"]) != len(op.inputs):
                raise ValueError(f"Invalid arity for {op.name}")
            args = tuple(walk(x, depth + 1) for x in expr["args"])
            if op.axis == "stateful" and depth != 1:
                raise ValueError("State operators are only allowed at the final score stage")
            for i, (kind, node) in enumerate(zip(op.inputs, args, strict=True)):
                # -1 means never exit in this position only. It is not a boolean elsewhere.
                if (
                    op.key == ("trade_when", 1)
                    and i == 2
                    and node.value == -1
                    and not node.literal_unit
                ):
                    continue
                _check(kind, node)
            if all(a.value is not None for a in args):
                raise ValueError("At least one panel required")
            units = [a.dimension for a in args]
            # A literal zero may represent the neutral value in a comparison, branch or bound.
            # Nonzero constants never silently acquire units.
            if op.name in {"gt", "where", "minimum", "maximum"}:
                if args[-1].value == 0 and not args[-1].literal_unit:
                    units[-1] = units[-2]
                if args[-2].value == 0 and not args[-2].literal_unit:
                    units[-2] = units[-1]
            unit = op.dimension(*units)
            props.update(
                op=op,
                args=args,
                dimension=unit,
                history=max(a.history for a in args) + op.history(args),
            )
            key = ["operator", op.key, [a.digest for a in args]]
        else:
            raise ValueError("Invalid expression node")
        digest = sha256(json.dumps(["expr/1", key], separators=(",", ":")).encode()).hexdigest()
        return nodes.setdefault(digest, Node(digest, **props))

    root = walk(parse(formula) if isinstance(formula, str) else formula, 1)
    if root.value is not None or root.dimension is None or isinstance(root.dimension, Label):
        raise ValueError("A factor must be a numeric panel")
    return Plan(root, tuple(nodes.values()))
