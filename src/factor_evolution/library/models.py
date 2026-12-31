"""Task identity, formula identity and semantic component contracts."""

import json
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache

from ..expression.compiler import compile_formula
from ..expression.contracts import digest, metadata
from ..expression.derived import RECIPES, catalog
from ..expression.operators import PROFILES
from ..expression.registry import UNITS, Label


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def require_text(*args):
    if not all(isinstance(x, str) and x and x == x.strip() for x in args):
        raise ValueError("Expected nonempty text without surrounding whitespace")


@dataclass(frozen=True)
class TaskSpec:
    snapshot: str
    fields: dict
    start: str
    end: str
    data_cutoff: str
    budget: dict
    cost_bp: float
    universe: str
    baseline: str
    split: str
    profile: str = "1.4"
    market: str = "CN"
    timezone: str = "Asia/Shanghai"
    frequency: str = "day"
    prices: str = "dynamic_qfq"
    policy: str = "no_st"
    execution: str = "close_t/open_t+1/open_t+2"

    def __post_init__(self):
        require_text(
            self.snapshot,
            self.universe,
            self.baseline,
            self.split,
            self.market,
            self.timezone,
            self.frequency,
            self.prices,
            self.policy,
            self.execution,
        )
        if (
            self.profile not in PROFILES
            or not self.fields
            or any(not isinstance(u, dict) and u not in UNITS for u in self.fields.values())
        ):
            raise ValueError("Unknown profile or field type")
        self.catalog()
        if (
            not date.fromisoformat(self.start)
            <= date.fromisoformat(self.end)
            <= date.fromisoformat(self.data_cutoff)
        ):
            raise ValueError("Invalid research window")
        if type(self.cost_bp) not in (int, float) or self.cost_bp < 0:
            raise ValueError("Invalid cost")
        if not self.budget or any(type(n) is not int or n < 0 for n in self.budget.values()):
            raise ValueError("Invalid budget")
        encode(asdict(self))

    @property
    def id(self):
        return digest(["task@1", asdict(self)])

    def catalog(self):
        raw = {k: v for k, v in self.fields.items() if not isinstance(v, dict)}
        if raw.keys() & RECIPES.keys():
            raise ValueError("Derived fields require versioned recipes")
        if len(raw) == len(self.fields):
            return raw
        meta = {
            "units": raw,
            "fields": list(raw),
            "market": self.market.lower(),
            "source": "baostock",
            "basis": "unadjusted",
        }
        allowed = catalog(meta, self.prices == "dynamic_qfq")
        for name in self.fields.keys() - raw.keys():
            recipe = RECIPES.get(name)
            if recipe is None or recipe != allowed.get(name) or self.fields[name] != recipe_spec(name):
                raise ValueError("Invalid derived field recipe or price basis")
            if any(
                raw[k] != {"volume": "shares", "amount": "money"}.get(k, "price") for k in recipe.inputs
            ):
                raise ValueError("Wrong dependency units")
            raw[name] = recipe
        return raw

    def compile(self, formula):
        return compile_formula(formula, self.catalog(), PROFILES[self.profile])


def recipe_spec(name):
    return json.loads(
        encode(
            {
                **asdict(RECIPES[name]),
                "source": "baostock",
                "basis": "unadjusted",
                "adjustment": "dynamic_qfq",
            }
        )
    )


@lru_cache(maxsize=256)
def contract(op):
    return digest(metadata(op))


def component(node):
    op = node.op
    signature = {"op": op.name, "version": op.version} if op else node.tree()
    return {
        "expression": signature,
        "dimension": node.dimension.value if isinstance(node.dimension, Label) else node.dimension,
        "history": node.history,
        "kind": op.axis if op else ("field" if node.field else "constant"),
        "missing": op.missing if op else None,
        "slots": op.inputs if op else [],
        "contract": contract(op) if op else None,
    }


def formula_spec(plan):
    return {
        "tree": plan.root.tree(),
        "fields": plan.fields,
        "dimension": plan.root.dimension,
        "history": plan.root.history,
        "stateful": plan.stateful,
        "contracts": {f"{n.op.name}@{n.op.version}": contract(n.op) for n in plan.order if n.op},
    }


def subtree(tree, path):
    for index in path:
        if (
            type(index) is not int
            or index < 0
            or not isinstance(tree, dict)
            or index >= len(tree.get("args", ()))
        ):
            raise ValueError("Invalid edit path")
        tree = tree["args"][index]
    return tree


def replace(tree, path, replacement):
    subtree(tree, path)
    if not path:
        return replacement
    target = subtree(tree, path[:-1])
    target["args"][path[-1]] = replacement
    return tree
