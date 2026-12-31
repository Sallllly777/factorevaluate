"""Causal filters on already published, dimensionless scores. No portfolio state."""

import math

import numpy as np
import pandas as pd

from ..registry import Operator, ratio
from .temporal import lookback


def _align(score, panel):
    if (
        not isinstance(panel, pd.DataFrame)
        or not panel.index.equals(score.index)
        or not panel.columns.equals(score.columns)
    ):
        raise ValueError("State input axes differ")


def _predicate(score, condition):
    if condition is False:
        return np.zeros(score.shape, dtype=bool)
    _align(score, condition)
    values = condition.to_numpy(dtype=float, na_value=np.nan)
    if not ((values == 0) | (values == 1) | np.isnan(values)).all():
        raise ValueError("Expected a three-valued predicate")
    return values


def _inputs(score, active, member):
    if (
        not isinstance(score, pd.DataFrame)
        or score.empty
        or not score.index.is_monotonic_increasing
        or not score.index.is_unique
        or not score.columns.is_unique
    ):
        raise ValueError("Require nonempty scores with ordered dates and unique axes")
    for mask in (active, member):
        _align(score, mask)
        if not mask.dtypes.eq(bool).all():
            raise ValueError("State masks must be complete booleans")
    m = member.to_numpy()
    live = m & active.to_numpy()
    x = score.to_numpy(dtype=float, na_value=np.nan)
    stats = {
        "updated": 0,
        "initialized": 0,
        "reset": 0,
        "held": 0,
        "paused": int((m & ~live).sum()),
        "outside": int((~m).sum()),
        "missing_score": int((live & ~np.isfinite(x)).sum()),
    }
    return m, live, x, np.full(x.shape, np.nan), stats


def _restore(initial, name, param, size):
    """Caller verifies sample, symbol ordering, plan and prefix. Kernels verify payload."""
    ema = name == "ts_ema"
    if initial is None:
        return np.full(size, np.nan), np.zeros(size, dtype=int) if ema else None
    keys = {"version", "operator", "parameter", "values"}
    if ema:
        keys.add("counts")
    if (
        not isinstance(initial, dict)
        or initial.keys() != keys
        or type(initial["version"]) is not int
        or initial["version"] != 1
        or initial["operator"] != name
        or type(initial["parameter"]) is not type(param)
        or initial["parameter"] != param
        or not isinstance(initial["values"], list)
        or len(initial["values"]) != size
        or any(
            v is not None and (type(v) not in (int, float) or not math.isfinite(v))
            for v in initial["values"]
        )
    ):
        raise ValueError("Invalid state checkpoint")
    state = np.array(initial["values"], dtype=float)
    if not ema:
        return state, None
    counts = initial["counts"]
    if (
        not isinstance(counts, list)
        or len(counts) != size
        or any(type(c) is not int or not 0 <= c <= param for c in counts)
        or not np.array_equal(np.asarray(counts) > 0, np.isfinite(state))
    ):
        raise ValueError("Invalid EMA counts")
    return state, np.array(counts, dtype=int)


def _finish(score, out, stats, checkpoint, name, param, state, counts=None):
    if checkpoint is not None:
        checkpoint.clear()
        checkpoint.update(
            version=1,
            operator=name,
            parameter=param,
            values=[float(v) if np.isfinite(v) else None for v in state],
        )
        if counts is not None:
            checkpoint["counts"] = counts.tolist()
    stats["emitted"] = int(np.isfinite(out).sum())
    return pd.DataFrame(out, index=score.index, columns=score.columns), stats


def trade_when(trigger, score, exit_signal, *, active, member, initial=None, checkpoint=None):
    """Exit wins. An unknown exit hides today's output without writing state."""
    m, live, x, out, stats = _inputs(score, active, member)
    update = _predicate(score, trigger)
    leave = _predicate(score, exit_signal)
    state, _ = _restore(initial, "trade_when", None, x.shape[1])
    allowed = live & (leave == 0)
    exits = live & (leave == 1)
    write = allowed & (update == 1) & np.isfinite(x)
    stats.update(
        exited=int(exits.sum()),
        unknown_exit=int((live & np.isnan(leave)).sum()),
        unknown_trigger=int((allowed & np.isnan(update)).sum()),
        untriggered=int((allowed & (update == 0)).sum()),
        rejected_score=int((allowed & (update == 1) & ~np.isfinite(x)).sum()),
        waiting=0,
        updated=int(write.sum()),
    )
    for t in range(len(x)):
        clear = ~m[t] | exits[t]
        old = np.isfinite(state)
        hold = allowed[t] & ~write[t]
        stats["reset"] += int((clear & old).sum())
        stats["held"] += int((hold & old).sum())
        stats["waiting"] += int((hold & ~old).sum())
        stats["initialized"] += int((write[t] & ~old).sum())
        state[clear] = np.nan
        state[write[t]] = x[t, write[t]]
        out[t, allowed[t]] = state[allowed[t]]
    return _finish(score, out, stats, checkpoint, "trade_when", None, state)


def delta_cap(score, h, *, active, member, initial=None, checkpoint=None):
    """Limit the absolute move from the last filtered score, including across pauses."""
    if type(h) not in (int, float) or not math.isfinite(h) or h <= 0:
        raise ValueError("Expected a finite positive step")
    h = float(h)
    m, live, x, out, stats = _inputs(score, active, member)
    state, _ = _restore(initial, "delta_cap", h, x.shape[1])
    valid = live & np.isfinite(x)
    stats.update(updated=int(valid.sum()), clipped=0)
    for t in range(len(x)):
        old = np.isfinite(state)
        first = valid[t] & ~old
        step = valid[t] & old
        stats["reset"] += int((~m[t] & old).sum())
        stats["initialized"] += int(first.sum())
        stats["held"] += int((live[t] & ~valid[t] & old).sum())
        state[~m[t]] = np.nan
        state[first] = x[t, first]
        previous = state[step]
        with np.errstate(over="ignore"):
            state[step] = np.clip(x[t, step], previous - h, previous + h)
        stats["clipped"] += int((state[step] != x[t, step]).sum())
        out[t, valid[t]] = state[valid[t]]
    return _finish(score, out, stats, checkpoint, "delta_cap", h, state)


def ts_ema(score, d, *, active, member, initial=None, checkpoint=None):
    """First-observation seed per contiguous run, hidden until d valid days."""
    if type(d) is not int or not 1 <= d <= 2520:
        raise ValueError("Expected a window between 1 and 2520")
    _, live, x, out, stats = _inputs(score, active, member)
    state, counts = _restore(initial, "ts_ema", d, x.shape[1])
    valid = live & np.isfinite(x)
    alpha = 2.0 / (d + 1)
    stats.update(updated=int(valid.sum()), warming=0)
    for t in range(len(x)):
        old = counts > 0
        first = valid[t] & ~old
        step = valid[t] & old
        stats["reset"] += int((~valid[t] & old).sum())
        stats["initialized"] += int(first.sum())
        state[~valid[t]] = np.nan
        counts[~valid[t]] = 0
        state[first] = x[t, first]
        state[step] = (1 - alpha) * state[step] + alpha * x[t, step]
        counts[valid[t]] = np.minimum(counts[valid[t]] + 1, d)
        ready = counts == d
        stats["warming"] += int((valid[t] & ~ready).sum())
        out[t, ready] = state[ready]
    return _finish(score, out, stats, checkpoint, "ts_ema", d, state, counts)


OPS = (
    Operator(
        "trade_when",
        1,
        ("predicate", "ratio_panel", "predicate"),
        trade_when,
        ratio,
        scope="stateful",
        missing="hold_on_unknown_update_hide_on_unknown_exit",
        rule="Exit before update. Pause on inactive. Reset outside membership. Published score only.",
    ),
    Operator(
        "delta_cap",
        1,
        ("ratio_panel", "positive"),
        delta_cap,
        ratio,
        scope="stateful",
        missing="pause_no_output",
        rule="Seed on first score. Limit absolute step. Reset outside membership. Published score only.",
    ),
    Operator(
        "ts_ema",
        1,
        ("ratio_panel", "window"),
        ts_ema,
        ratio,
        lookback,
        scope="stateful",
        missing="reset_on_gap",
        rule="Seed on first score. Alpha=2/(d+1). Emit after d consecutive scores. Published score only.",
    ),
)
