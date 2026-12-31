"""Evaluate a batch together. Memoization never crosses a panel or an availability mask."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .registry import Label
from .state import staged


@dataclass
class Result:
    signals: dict
    diagnostics: dict
    computed: int


def evaluate(plans, panels, active=None, native=None, eligible=None, *, member=None, calendar=None):
    if not panels or not plans:
        raise ValueError("Empty batch")
    sample = next(iter(panels.values()))
    if (
        not sample.index.is_unique
        or not sample.index.is_monotonic_increasing
        or not sample.columns.is_unique
        or sample.empty
    ):
        raise ValueError("Expected ordered unique dates and unique symbols")

    def check(x):
        if (
            not isinstance(x, pd.DataFrame)
            or not x.index.equals(sample.index)
            or not x.columns.equals(sample.columns)
        ):
            raise ValueError("Panel axes differ")

    if active is None:
        active = pd.DataFrame(True, index=sample.index, columns=sample.columns)
    check(active)
    if active.isna().any().any() or not active.dtypes.eq(bool).all():
        raise ValueError("Expected complete boolean trading mask")
    if member is not None:
        check(member)
        if not member.dtypes.eq(bool).all() or member.isna().any().any():
            raise ValueError("Expected complete boolean membership mask")
        if eligible is None:
            eligible = member
    if eligible is not None:
        check(eligible)
        if not eligible.dtypes.eq(bool).all() or eligible.isna().any().any():
            raise ValueError("Expected complete boolean universe mask")
    if member is not None:
        eligible = eligible & member
    if any(p.stateful for p in plans.values()):
        return staged(
            plans,
            lambda batch: evaluate(batch, panels, active, native, eligible, calendar=calendar),
            active,
            member,
            eligible,
        )
    values = {}
    diagnostics = {}
    native = native or {}
    count = 0
    for plan in plans.values():
        for node in plan.order:
            if node.digest in values:
                continue
            if node.value is not None:
                values[node.digest] = node.value
                continue
            if node.field:
                value = panels[node.field]
            else:
                count += 1
                operands = [values[a.digest] for a in node.args]
                if eligible is not None and node.op.axis == "cross_section":
                    operands = [
                        x.where(eligible) if isinstance(x, pd.DataFrame) else x for x in operands
                    ]
                if node.op.diagnostics:
                    diagnostics[node.digest] = node.op.diagnostics(*operands)
                if node.op.axis == "calendar":
                    value = node.op.function(
                        *operands, calendar=sample.index if calendar is None else calendar
                    )
                elif node.digest in native:
                    value = native[node.digest]
                else:
                    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                        value = node.op.function(*operands)
            check(value)
            keep = active
            if eligible is not None and node.op and node.op.axis == "cross_section":
                keep = active & eligible
            if isinstance(node.dimension, Label):
                # Categorical labels retain their identity. Unknown labels remain missing.
                values[node.digest] = value.where(keep)
            else:
                values[node.digest] = value.astype(float).where(keep & np.isfinite(value))
    signals = {k: values[p.root.digest] for k, p in plans.items()}
    if eligible is not None:
        signals = {k: v.where(eligible) for k, v in signals.items()}
    return Result(signals, diagnostics, count)
