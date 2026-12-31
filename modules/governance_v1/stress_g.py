"""Sensitivity to later membership overlap. As-of screen on 5G reserves only."""

from pathlib import Path

import numpy as np
import pandas as pd
from api_g import D
from inputs_e import check, read
from learn_f import BASE, SLATE, E
from rules_e import orders
from study_f import paths
from study_g import write

from factor_evolution.evaluation.replay import rebalance


def stress():
    entries = {}
    for path in [
        ".local/bao-2022/supplement/members",
        ".local/llm_v1/holdout26/members",
        ".local/recovery_v1/csi500/members",
    ]:
        for f in Path(path).glob("*.csv"):
            x = pd.read_csv(f)
            asof = max(f.stem, x.updateDate.max())
            for c in x.code:
                name = c[3:] + (".XSHG" if c.startswith("sh") else ".XSHE")
                entries[name] = min(asof, entries.get(name, "2099-01-01"))
    picks = read(D / "picks.json")
    clock = pd.read_csv(E / "old_signals.csv").set_index("signal")
    output = []
    fields = ["rule_fixed", "memory_fixed", "joint0_gate", "joint1_gate", "joint2_gate"]
    for pool, i in [("mid400", 0), ("tail400", 400)]:
        with np.load(D / "extra.npz", allow_pickle=False) as f:
            z = {k: f[k] if k == "days" else f[k][..., i : i + 400] for k in f.files}
        days = pd.DatetimeIndex(pd.to_datetime(z["days"], format="%Y%m%d"))
        remove = (
            days.values[:, None]
            >= pd.to_datetime([entries.get(k, "2099-01-01") for k in z["names"]]).values[None, :]
        )
        mask = pd.DataFrame(z["mask"] & ~remove, index=days)
        ret = pd.DataFrame(z["ret"], index=days)
        books = {}
        for t, data in BASE[BASE.period >= SLATE[0]].groupby("period", sort=False):
            ix = days.get_indexer(data.index)
            a, b = ix[0], ix[-1] + 1
            check(a >= 302 and (np.diff(ix) == 1).all())
            if t in picks:
                sig = paths(ret, mask, a, b, {k: picks[t][k] for k in fields})
            on = clock.loc[data.index].fixed.to_numpy(bool)
            for k in fields:
                pos, tail = books.get((k, t[:2]), (np.zeros(400), None))
                raw = np.where(on[:, None], 0, 0.1 * sig[k]) if t in picks else np.zeros((len(ix), 400))
                goals, tail = orders(raw, tail, mask.to_numpy()[ix])
                for u, v in zip(ix, goals, strict=True):
                    j = u + 1
                    after, _, _ = rebalance(pos, np.where(z["st"][j], 0, v), z["buy"][j], z["sell"][j])
                    fee = 5 * abs(after - pos).sum()
                    pos = after * z["growth"][j + 1]
                    output.append(
                        dict(
                            pool=pool,
                            arm=k,
                            signal=str(days[u].date()),
                            excluded=int(remove[u].sum()),
                            fee=fee,
                            net=(pos - after).sum() * 1e4 - fee,
                            stale=abs(after[z["last"] < j]).sum(),
                        )
                    )
                books[k, t[:2]] = pos, tail
    df = pd.DataFrame(output)
    write("excluded_daily", df)
    print(
        df.groupby(["pool", "arm"])
        .agg(net=("net", "sum"), excluded=("excluded", "max"), stale=("stale", "max"))
        .round(3)
    )
