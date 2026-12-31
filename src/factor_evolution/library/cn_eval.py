"""Matched HS300 replay. Keep the original archive unchanged."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.incremental import Account, compare, holm, mix, simulate, summary
from ..evaluation.replay import replay
from ..evaluation.scores import quintile_target
from ..expression.contracts import digest
from ..expression.research import file_hash
from .cn_fields import SPEC, prepare36
from .hs300 import read, write
from .population import rank_ic
from .study import persist, residual, sources


def fractional(x):
    """Expected quintiles under uniform tie-breaking, with common long/short cancelled."""
    k = x.count(axis=1) // 5

    def side(ascending):
        first = x.rank(axis=1, method="min", ascending=ascending)
        width = x.rank(axis=1, method="max", ascending=ascending) - first + 1
        slots = first.rsub(k + 1, axis=0)
        return (slots / width).clip(0, 1).div(k.where(k > 0), axis=0).fillna(0)

    return side(False) - side(True)


def run_one(data, x, folder, context, event=False):
    mask = data["mask"]
    if event:
        target = fractional(x.where(mask))
        held = []
        daily, ledger, blocked = replay(
            target,
            data["size"],
            data["market"],
            data["permits"],
            60,
            cost_bp=5.0,
            positions=held,
            trace=True,
        )
        a = Account(daily, np.asarray(held), blocked, ledger, context)
    else:
        target = quintile_target(x, mask & np.isfinite(x))
        a = simulate(data, x, 60, len(mask) - 2, context)
    dates = a.daily.index
    persist(folder, a)
    target.loc[dates].to_parquet(folder / "target.parquet")
    pd.DataFrame(a.held, index=dates, columns=x.columns).to_parquet(folder / "positions.parquet")
    return a


def metrics(a, x, data):
    d = a.daily
    ic = rank_ic(x, data["label"]).loc[d.index]
    z = x.loc[d.index]
    m = data["mask"].loc[d.index]
    s = summary(d)
    if not np.allclose(d.gross_bp - 5 * d.traded, d.net_bp, atol=1e-9, rtol=0):
        raise ValueError("Fee mismatch")
    return dict(
        **s,
        rank_ic=float(ic.mean()) if ic.count() else None,
        ic_days=int(ic.count()),
        coverage=float(z.count().sum() / m.values.sum()),
        median_unique=float(z.nunique(axis=1).median()),
        annual={str(y): float(v.mean()) for y, v in d.net_bp.groupby(d.index.year)},
        fee10=float(s["gross_bp"] - 10 * s["traded"]),
    )


def stage36():
    data, folder, meta = prepare36()
    catalog = read(SPEC)
    dependencies = [*sources(), Path(__file__), Path("reports/m3_batch3.json")]
    inputs = {str(x.name): file_hash(x) for x in dependencies}
    context = digest([meta["key"], inputs, data["artifacts"]])
    out = folder / context[:16]
    out.mkdir(exist_ok=True)
    result = out / "metrics.json"
    if not result.exists():
        old = read(Path("reports/m3_batch3.json"))["standalone"]
        raw, joint, blends = {}, {}, {}
        scores = data["scores"]
        for i, (k, x) in enumerate(scores.items()):
            event = catalog.get(k, {}).get("channel") == "event"
            a = run_one(data, x, out / "raw" / k, context, event)
            raw[k] = metrics(a, x, data)
            if k in old:
                for field in ("gross_bp", "net_bp", "traded", "rank_ic"):
                    if abs(raw[k][field] - old[k][field]) > 1e-9:
                        raise ValueError("Legacy drift " + k + field)
            if k == "cap02":
                anchor = a
            z = residual(data, x)
            b = run_one(data, z, out / "joint" / k, context + "-joint", event)
            joint[k] = metrics(b, z, data)
            if i % 6 == 5:
                print(i + 1, "raw and controlled", flush=True)
        if set(old) != scores.keys() - catalog.keys():
            raise ValueError("Legacy roster changed")
        for k in catalog:
            x = mix(scores["cap02"], scores[k])
            b = run_one(data, x, out / "blend" / k, context)
            blends[k] = compare(anchor, b)
            blends[k]["unavailable"] = int(
                (scores["cap02"].notna() & scores[k].isna()).iloc[60:-2].values.sum()
            )
        holm(list(blends.values()))
        write(
            result, {"inputs": inputs, "context": context, "raw": raw, "joint": joint, "blends": blends}
        )
    rows = read(result)
    if rows["context"] != context:
        raise ValueError("Context drift")
    return data, out, meta, rows
