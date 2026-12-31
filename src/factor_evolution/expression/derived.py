"""Causal daily recipes. Raw data are never modified or filled across trading gaps."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Recipe:
    version: int
    unit: str
    inputs: tuple[str, ...]
    history: int


RECIPES = {
    "returns": Recipe(1, "ratio", ("close",), 1),
    "daily_vwap_proxy": Recipe(1, "price", ("amount", "volume", "high", "low"), 0),
}
DERIVED_PRICES = {k for k, r in RECIPES.items() if r.unit == "price"}


def catalog(meta, dynamic):
    fields = {k: meta["units"][k] for k in meta["fields"]}
    if (
        dynamic
        and meta.get("market") == "cn"
        and meta.get("source") == "baostock"
        and meta.get("basis") == "unadjusted"
    ):
        fields.update(
            {k: r for k, r in RECIPES.items() if set(r.inputs) <= fields.keys() and k not in fields}
        )
    return fields


def expand(plans, fields):
    names = {"close"}
    recipes = {}
    for plan in plans.values():
        for name in plan.fields:
            field = fields[name]
            if isinstance(field, Recipe):
                recipes[name] = field
                names.update(field.inputs)
            else:
                names.add(name)
    return sorted(names), recipes


def materialize(raw, factors, recipes):
    out = dict(raw)
    report = {}
    for name, recipe in recipes.items():
        if recipe != RECIPES.get(name) or factors is None or name in raw:
            raise ValueError("Unsupported recipe or missing adjustment chain")
        if any(
            not factors.index.equals(raw[k].index) or not factors.columns.equals(raw[k].columns)
            for k in recipe.inputs
        ):
            raise ValueError("Misaligned derived inputs")
        info = {
            "version": recipe.version,
            "inputs": list(recipe.inputs),
            "history": recipe.history,
            "unit": recipe.unit,
        }
        if name == "returns":
            prior = raw["close"].shift(1) * factors.shift(1).div(factors)
            value = raw["close"].div(prior.where(prior.gt(0))) - 1
        elif name == "daily_vwap_proxy":
            avg = raw["amount"].div(raw["volume"].where(raw["volume"].gt(0)))
            excess = np.maximum(avg - raw["high"], raw["low"] - avg)
            invalid = excess.gt(0.01 + 1e-8)
            value = avg.where(excess.le(0.01 + 1e-8) & avg.gt(0))
            info.update(
                outside_range=int(excess.gt(1e-8).sum().sum()),
                quarantined=int(invalid.sum().sum()),
                examples=[
                    (str(avg.index[i].date()), str(avg.columns[j]))
                    for i, j in np.argwhere(invalid.to_numpy())[:10]
                ],
            )
        else:
            raise ValueError("Unknown derived field")
        out[name] = value.where(np.isfinite(value) & raw["close"].notna())
        info["valid"] = int(out[name].notna().sum().sum())
        report[name] = info
    return out, report
