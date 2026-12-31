"""Separate today's calculation of state inputs from the chronological state scan."""

from hashlib import sha256

import pandas as pd

from .compiler import Plan
from .contracts import digest, metadata


def subplan(plan, root):
    """Keep only this operand's ancestors. In particular, never replay the state node."""
    ids = {root.digest}
    for node in reversed(plan.order):
        if node.digest in ids:
            ids.update(x.digest for x in node.args)
    return Plan(root, tuple(n for n in plan.order if n.digest in ids))


def _prefix(panels, n):
    h = sha256()
    for x in panels:
        h.update(pd.util.hash_pandas_object(x.iloc[:n], index=True).values.tobytes())
        h.update(pd.util.hash_pandas_object(x.columns, index=False).values.tobytes())
    return h.hexdigest()


def advance_state(plan, inputs, active, member, *, context, initial=None):
    """Restore on an unchanged published prefix, returning only the new rows and a JSON checkpoint.

    inputs is an ordered list of all non-literal operands as full published histories.
    context identifies the parent dataset and its publication rules. Checkpoints are local.
    """
    if not plan.stateful or not isinstance(context, str) or not context:
        raise ValueError("A terminal state plan and sample identity are required")
    root = plan.root
    if len(inputs) != sum(a.value is None for a in root.args):
        raise ValueError("Missing state operands")
    panels = [active, member, *inputs]
    if (
        active.empty
        or not active.index.is_unique
        or not active.index.is_monotonic_increasing
        or not active.columns.is_unique
        or not active.dtypes.eq(bool).all()
        or not member.dtypes.eq(bool).all()
        or any(not p.index.equals(active.index) or not p.columns.equals(active.columns) for p in panels)
    ):
        raise ValueError("Invalid state axes or masks")
    identity = digest([context, root.digest, metadata(root.op), "published_state@1"])

    def header(n):
        return {
            "identity": identity,
            "rows": n,
            "last": str(active.index[n - 1]),
            "prefix": _prefix(panels, n),
        }

    start = 0
    saved = None
    if initial is not None:
        if not isinstance(initial, dict):
            raise ValueError("Invalid checkpoint")
        start = initial.get("rows")
        if type(start) is not int or not 0 < start < len(active):
            raise ValueError("Invalid checkpoint length")
        saved = initial.get("state")
        expected = {**header(start), "state": saved}
        if saved is None or initial != {**expected, "checksum": digest(expected)}:
            raise ValueError("State checkpoint mismatch: inputs, masks, plan or sample changed")

    operands = iter(inputs)
    args = [next(operands).iloc[start:] if a.value is None else a.value for a in root.args]
    if root.op.key == ("trade_when", 1) and root.args[2].value == -1:
        args[2] = False
    final = {}
    signal, diagnostics = root.op.function(
        *args, active=active.iloc[start:], member=member.iloc[start:], initial=saved, checkpoint=final
    )
    point = {**header(len(active)), "state": final}
    return signal, diagnostics, {**point, "checksum": digest(point)}


def staged(plans, compute, active, member, eligible):
    """Compute every non-scalar operand under its own daily anchor before scanning in time."""
    if member is None:
        member = (
            eligible
            if eligible is not None
            else pd.DataFrame(True, index=active.index, columns=active.columns)
        )
    if eligible is not None:
        member = member & (eligible | ~active)
    batch = {k: p for k, p in plans.items() if not p.stateful}
    for plan in plans.values():
        if plan.stateful:
            for a in plan.root.args:
                if a.value is None:
                    batch[("published", a.digest)] = subplan(plan, a)
    result = compute(batch)
    published = {
        k[1]: result.signals.pop(k) for k in batch if isinstance(k, tuple) and k[0] == "published"
    }
    states = {}
    computed = {}
    for k, p in plans.items():
        if not p.stateful:
            continue
        root = p.root
        if root.digest not in computed:
            inputs = [published[a.digest] for a in root.args if a.value is None]
            signal, report, point = advance_state(p, inputs, active, member, context="full_history")
            computed[root.digest] = signal
            states[root.digest] = {
                "operator": root.op.name,
                "end_state_sha256": point["checksum"],
                **report,
            }
            result.computed += 1
        result.signals[k] = computed[root.digest]
    result.diagnostics["state"] = states
    return result
