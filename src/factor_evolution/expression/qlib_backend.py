"""Use Qlib public D.features for direct field windows only, never execute an input string."""

from ..data.schema import FEATURES, PRICE
from ..data.store import _load

_ALLOWED = {"Ref", "Delta", "Sum", "Mean", "Std", "Rank"}


def reference_reasons(plans, native, *, backend, dynamic):
    """Report per-node routing even if the same operator takes different paths."""
    reasons = {}
    for plan in plans.values():
        for n in plan.order:
            if (
                not n.op
                or n.op.axis not in {"temporal", "pairwise", "stateful", "calendar"}
                or n.digest in native
            ):
                continue
            if n.op.axis in {"stateful", "calendar"}:
                reason = n.op.axis + "_context"
            elif backend != "qlib":
                reason = "reference_backend_selected"
            elif n.op.axis == "pairwise":
                reason = "paired_window"
            elif not n.op.native:
                reason = "no_native_mapping"
            elif not n.args[0].field:
                reason = "nested_input"
            elif n.args[0].recipe_version:
                reason = "derived_input"
            elif dynamic and n.args[0].field in PRICE:
                reason = "dynamic_price_anchor"
            else:
                reason = "not_lowered"
            reasons[n.digest] = {"operator": n.op.name, "reason": reason}
    return reasons


def native_windows(path, meta, plans, panels, *, dynamic=False):
    nodes = {}
    expressions = {}
    for plan in plans.values():
        for n in plan.order:
            if not n.op or not n.op.native or not n.args[0].field:
                continue
            if n.op.axis != "temporal" or n.op.inputs != ("panel", "window"):
                raise ValueError("Native backend only accepts direct unary windows")
            field = n.args[0].field
            if n.args[0].recipe_version or (dynamic and field in PRICE):
                continue
            window = n.args[1].value
            if (
                field not in FEATURES
                or n.op.native not in _ALLOWED
                or type(window) is not int
                or not 1 <= window <= 2520
            ):
                raise ValueError("Unsafe Qlib lowering")
            nodes[n.digest] = n
            expressions[n.digest] = f"{n.op.native}(${field},{window})"
    if not expressions:
        return {}
    raw = _load(path / "qlib", meta, sorted(set(expressions.values())))
    output = {}
    for digest, expr in expressions.items():
        n = nodes[digest]
        value = raw[expr].unstack("symbol")
        if n.op.native not in {"Ref", "Delta"}:
            # Qlib accepts partial windows. Enforce the same policy as our reference operators.
            window = n.args[1].value
            x = panels[n.args[0].field]
            value = value.where(x.notna().rolling(window).sum().eq(window))
        output[digest] = value
    return output
