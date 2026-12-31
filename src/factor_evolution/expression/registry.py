"""Operator contracts. Only application code can install trusted implementations."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

# Dimension exponents (currency, shares). None is reserved for a three-valued predicate.
RATIO = (0, 0)
PRICE = (1, -1)


class Label(Enum):
    """Group IDs may be numbers or strings, but never magnitudes or trading signals."""

    GROUP = "group"
    VECTOR = "vector"
    PIT = "pit_money"


UNITS = {
    "price": PRICE,
    "shares": (0, 1),
    "money": (1, 0),
    "flag": None,
    "ratio": RATIO,
    "group": Label.GROUP,
    "vector": Label.VECTOR,
    "pit_money": Label.PIT,
}


def first(*units):
    return units[0]


def same(left, right):
    if left != right:
        raise ValueError("Incompatible dimensions")
    return left


def ratio(*units):
    return RATIO


def no_history(args):
    return 0


@dataclass(frozen=True)
class Operator:
    name: str
    version: int
    inputs: tuple[str, ...]
    function: Callable
    dimension: Callable = first
    history: Callable = no_history
    native: str | None = None
    diagnostics: Callable | None = None
    scope: str = "point"
    missing: str = "propagate"
    helpers: tuple[Callable, ...] = ()
    rule: str = ""

    @property
    def axis(self):
        if self.scope == "point" and self.history is not no_history:
            return "temporal"
        return self.scope

    @property
    def key(self):
        return self.name, self.version


class Registry:
    def __init__(self, operators, pins=None):
        entries = {}
        active = {}
        for op in operators:
            if (
                not re.fullmatch(r"[a-z][a-z0-9_]*", op.name)
                or type(op.version) is not int
                or op.version < 1
                or not op.inputs
                or set(op.inputs)
                - {
                    "number",
                    "panel",
                    "price",
                    "predicate",
                    "group",
                    "vector",
                    "pit_money",
                    "window",
                    "pair_window",
                    "ols_window",
                    "ratio_number",
                    "ratio_panel",
                    "positive",
                    "probability",
                    "unit_interval",
                }
                or op.scope
                not in {"point", "temporal", "cross_section", "pairwise", "stateful", "calendar"}
                or not all(callable(f) for f in (op.function, op.history, op.dimension, *op.helpers))
                or (
                    op.scope == "pairwise"
                    and op.inputs
                    not in {("panel", "panel", "pair_window"), ("panel", "panel", "ols_window")}
                )
                or (
                    op.native is not None
                    and (op.inputs != ("panel", "window") or op.axis != "temporal")
                )
            ):
                raise ValueError(f"Invalid operator contract: {op.key}")
            if op.key in entries:
                raise ValueError(f"Duplicate operator {op.key}")
            entries[op.key] = op
            if op.version == 1:
                active[op.name] = 1
        for name, version in (pins or {}).items():
            if type(version) is not int or (name, version) not in entries:
                raise ValueError(f"Unknown pin {name}@{version}")
            active[name] = version
        self.entries = MappingProxyType(entries)
        self.active = MappingProxyType(active)

    def resolve(self, name, version=None):
        if version is None:
            version = self.active.get(name)
        if type(version) is not int or (name, version) not in self.entries:
            raise ValueError(f"Unknown operator or version: {name}@{version}")
        return self.entries[name, version]

    def extend(self, *operators, pins=None):
        return Registry([*self.entries.values(), *operators], {**self.active, **(pins or {})})
