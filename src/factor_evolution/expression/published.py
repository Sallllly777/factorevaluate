"""Process already released daily scores. Never recompute their past price anchors."""

from hashlib import sha256

import pandas as pd

from .compiler import compile_formula
from .contracts import digest, metadata
from .engine import evaluate
from .operators import DEFAULT


def postprocess(
    score,
    parent,
    formulas,
    registry=DEFAULT,
    *,
    active=None,
    member=None,
    trigger=None,
    exit_signal=None,
):
    """Filter dimensionless daily scores; mask the input before any trailing calculation."""
    if tuple(parent.get("dimension", (0, 0))) != (0, 0):
        raise ValueError("Published score must be dimensionless")
    if not parent.get("cache_key") or not formulas or len(formulas) > 64:
        raise ValueError("Require a versioned parent and a bounded signal batch")
    fields = {"score": "ratio"}
    panels = {"score": score}
    for name, value in (("trigger", trigger), ("exit_signal", exit_signal)):
        if value is not None:
            if not value.isin([0, 1]).where(value.notna(), True).all().all():
                raise ValueError("Expected a three-valued predicate")
            fields[name] = "flag"
            panels[name] = value.astype(float)
    plans = {k: compile_formula(expr, fields, registry) for k, expr in formulas.items()}
    if any(p.stateful for p in plans.values()) and (active is None or member is None):
        raise ValueError("State needs separate active and membership masks")
    active = score.notna() if active is None else active
    if member is not None:
        if (
            not member.index.equals(score.index)
            or not member.columns.equals(score.columns)
            or not member.dtypes.eq(bool).all()
        ):
            raise ValueError("Membership must be aligned and boolean")
        panels["score"] = score.where(member)
    result = evaluate(plans, panels, active=active, eligible=member, member=member)
    # The caller may restrict a published score to an additional comparison pool.
    # Its parent key alone cannot distinguish those gaps or changed score values.
    panel = sha256(pd.util.hash_pandas_object(score, index=True).values.tobytes())
    panel.update(pd.util.hash_pandas_object(score.columns, index=False).values.tobytes())
    provenance = {}
    for name, p in plans.items():
        stage = {
            "stage": "published_score@1",
            "parent": parent["cache_key"],
            "panel_sha256": panel.hexdigest(),
            "tree": p.root.tree(),
            "contracts": {
                f"{n.op.name}@{n.op.version}": digest(metadata(n.op)) for n in p.order if n.op
            },
        }
        for key in p.fields:
            if key != "score":
                stage[key + "_sha256"] = sha256(
                    pd.util.hash_pandas_object(panels[key], index=True).values.tobytes()
                ).hexdigest()
        stage["active_sha256"] = sha256(active.to_numpy().tobytes()).hexdigest()
        if member is not None:
            stage["member_sha256"] = sha256(member.to_numpy().tobytes()).hexdigest()
        if p.stateful:
            stage["stage"] = "published_state@1"
            stage["diagnostics"] = result.diagnostics["state"][p.root.digest]
        provenance[name] = {
            **stage,
            "history": parent["history"] + p.root.history,
            "cache_key": digest(stage),
        }
    return result.signals, provenance
