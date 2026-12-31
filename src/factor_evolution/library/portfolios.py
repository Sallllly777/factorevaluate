"""Executable score recipes above published expressions, independent of evaluation dates."""

from ..evaluation.incremental import mix
from ..expression.contracts import digest
from ..expression.operators.statistics import decay


def recipe(inputs, op="mix", window=1, weight=0.2):
    if type(window) is not int or not 1 <= window <= 252:
        raise ValueError("Invalid decay")
    if not isinstance(inputs, (list, tuple)) or not all(isinstance(k, str) and k for k in inputs):
        raise ValueError("Missing parent id")
    if op == "basket":
        if len(inputs) < 2 or len(set(inputs)) != len(inputs) or window != 1:
            raise ValueError("Invalid basket")
        weight = None
        missing = "neutral_half"
    elif op in ("mix", "center"):
        if len(inputs) != 2 or type(weight) not in (int, float) or not 0 < weight < 1:
            raise ValueError("Invalid mix")
        missing = "keep_base"
    else:
        raise ValueError("Unknown transform")
    return {
        "version": "score@1",
        "op": op,
        "inputs": list(inputs),
        "weight": weight,
        "window": window,
        "order": "published_percentile->decay_last_and_rerank->combine",
        "missing": missing,
    }


def plan_id(plan):
    if plan != recipe(plan["inputs"], plan["op"], plan["window"], plan["weight"]):
        raise ValueError("Unrecognized recipe semantics")
    return digest(plan)


def render(plan, scores, mask):
    plan_id(plan)
    values = [scores[k] for k in plan["inputs"]]
    for x in values:
        if not x.index.equals(mask.index) or not x.columns.equals(mask.columns):
            raise ValueError("Mismatched score axes")
    if plan["op"] == "basket":
        return (sum(x.fillna(0.5) for x in values) / len(values)).where(mask)
    base, x = values
    if plan["window"] > 1:
        x = decay(x, plan["window"]).rank(axis=1, pct=True)
    return mix(base, x, plan["weight"], plan["op"] == "center").where(mask)


def reconstruct(records, as_of, uid, scores, mask):
    """Input panels are already published percentile scores, keyed by frozen formula id."""
    nodes = records.lineage(as_of, uid)
    values = {}

    def visit(key):
        node = nodes[key]
        body = node["body"]
        if node["kind"] == "formula":
            return scores[body["id"]]
        if node["kind"] != "recipe" or body["id"] != plan_id(body["plan"]):
            raise ValueError("Expected a recipe or published formula")
        if key not in values:
            inputs = {nodes[p]["body"]["id"]: visit(p) for p in node["parents"]}
            values[key] = render(body["plan"], inputs, mask)
        return values[key]

    return visit(uid)
