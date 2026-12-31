"""Only consume a cut-off training view. No account outcomes enter the proxy table."""

from itertools import combinations

import numpy as np

from ..evaluation.incremental import mix
from ..evaluation.scores import quintile_target
from ..expression.contracts import digest
from ..expression.operators.statistics import decay
from ..library.population import rank_ic
from ..library.portfolios import plan_id, recipe
from ..library.similarity import standardized
from .contracts import START, WINDOWS


def component(x, n):
    return x if n == 1 else decay(x, n).rank(axis=1, pct=True)


def avg(series):
    return float(series.mean()) if series.count() >= 0.8 * len(series) else None


def diagnose(seed, training_view, window=1):
    v = training_view
    k = seed["alias"]
    if seed["id"] != v.ids[k] or window not in WINDOWS:
        raise ValueError("Wrong seed or window")
    piece = component(v.scores[k], window)
    base = v.scores["cap02"]
    common = v.mask & np.isfinite(base) & np.isfinite(piece)
    # The production portfolio falls back to cap02 when a leg is unavailable.
    blended = mix(base, piece).where(v.mask)
    idx = v.labels.index
    ic = rank_ic(piece.loc[idx], v.labels)
    delta = rank_ic(blended.loc[idx], v.labels) - rank_ic(base.loc[idx], v.labels)
    cv = common.loc[idx]
    if cv.equals(v.mask.loc[idx]):
        delta_common = delta
    else:
        delta_common = rank_ic(blended.loc[idx].where(cv), v.labels) - rank_ic(
            base.loc[idx].where(cv), v.labels
        )

    def turn(x):
        w = quintile_target(x, common)
        return w.diff().abs().sum(axis=1, min_count=1).iloc[START:]

    flow = turn(blended)
    change = flow - turn(base)
    eligible = common.sum(axis=1).ge(200)
    change = change.where((eligible & eligible.shift(1, fill_value=False)).loc[idx])
    plan = recipe([v.ids["cap02"], v.ids[k]], window=window)
    segments = {f"{y}H{1 + int(h)}": avg(s) for (y, h), s in delta.groupby([idx.year, idx.month > 6])}
    return {
        "key": f"{k}/{window}",
        "parent": k,
        "family": seed["family"],
        "window": window,
        "plan": plan,
        "plan_id": plan_id(plan),
        "revisit": window == 1,
        "history": seed["history"] + window - 1,
        "coverage": float(cv.values.sum() / max(1, v.mask.loc[idx].values.sum())),
        "unavailable": int((v.mask.loc[idx] & ~cv).values.sum()),
        "days": len(idx),
        "ic_days": int(ic.count()),
        "rank_ic": avg(ic),
        "delta_ic": avg(delta),
        "common_delta_ic": avg(delta_common),
        "by_half": segments,
        "target_traded": avg(flow),
        "delta_turn": avg(change),
        "trading_net_bp": None,
    }


def similarities(panels):
    """Rank on each pair's common support. Constants and short histories are unknown."""
    supports = {k: np.isfinite(x.values) for k, x in panels.items()}
    full = {k: standardized(x) for k, x in panels.items()}
    by_key = {k: {} for k in panels}
    for a, b in combinations(panels, 2):
        mask = supports[a] & supports[b]

        def z(k, mask=mask):
            return full[k] if np.array_equal(mask, supports[k]) else standardized(panels[k].where(mask))

        values = np.einsum("ij,ij->i", z(a), z(b))
        valid = np.isfinite(values) & (mask.sum(axis=1) >= 200)
        known = valid.sum() >= max(120, 0.8 * len(values))
        r = {
            "days": int(valid.sum()),
            "abs_rho": float(np.abs(values[valid]).mean()) if known else None,
        }
        by_key[a][b] = r
        by_key[b][a] = r
    return by_key


def freeze(seeds, rows, v):
    expected = [f"{x['alias']}/{n}" for x in seeds for n in WINDOWS]
    if (
        len(seeds) != 6
        or len({r["plan_id"] for r in rows}) != 18
        or [r["key"] for r in rows] != expected
    ):
        raise ValueError("Wrong candidate table")
    panels = {r["key"]: component(v.scores[r["parent"]], r["window"]).iloc[START:] for r in rows}
    panels["cap02"] = v.scores["cap02"].iloc[START:]
    corr = similarities(panels)
    parents = {}
    for seed in seeds:
        key = seed["alias"] + "/1"
        near = {
            k: r["abs_rho"]
            for k, r in corr[key].items()
            if k.endswith("/1") and r["abs_rho"] is not None
        }
        closest = max(near, key=near.get, default=None)
        parents[seed["alias"]] = dict(**seed, nearest=closest, abs_rho=near.get(closest))
    body = {"context": v.context, "parents": parents, "rows": rows, "corr": corr}
    return dict(**body, identity=digest(body))
