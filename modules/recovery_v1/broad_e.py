"""Price-only satellite on the full dynamic membership. No transfer of missing size fields."""

import sys

sys.path[:0] = [
    "tools",
    "modules/horizon_v1",
    "modules/profit_v1",
    "modules/llm_v1",
    ".local/recovery_v1/deps",
]
from offline_guard import install

guard = install()

import h5py
import numpy as np
import pandas as pd
from inputs_e import OUT, ROOT, check, file_hash, seal
from report_e import drawdown, write
from rules_e import alternatives, orders

from factor_evolution.evaluation.replay import rebalance


def get(source, key):
    check(isinstance(source.get(key, getlink=True), h5py.HardLink), key)
    z = source[key]
    check(
        isinstance(z, h5py.Dataset)
        and not z.external
        and not z.is_virtual
        and z.ndim == 1
        and len(z) < 30000
        and not z.dtype.hasobject
        and z.dtype.itemsize < 512
    )
    return z[:]


def build():
    check(OUT.exists())
    folder = ROOT / "csi500"
    days = pd.DatetimeIndex(pd.read_csv(folder / "index.csv", parse_dates=["date"]).date)
    snapshots = {}
    for f in sorted((folder / "members").glob("*.csv")):
        x = pd.read_csv(f)
        snapshots[pd.Timestamp(x.updateDate.max())] = dict.fromkeys(x.code, True)
    pool = (
        pd.DataFrame(snapshots).T.sort_index().sort_index(axis=1).reindex(days, method="ffill").eq(True)
    )
    check(pool.loc["2025":].sum(1).eq(500).all())
    shape = pool.shape
    mask = np.zeros(shape, bool)
    st = mask.copy()
    buy = mask.copy()
    sell = mask.copy()
    growth = np.ones(shape)
    ret = np.full(shape, np.nan)
    last = np.zeros(shape[1], int)
    with (
        h5py.File(".local/llm_v1/holdout26/stocks.h5", "r") as prices,
        h5py.File(folder / "st_stock_days.h5", "r") as flags,
        h5py.File(folder / "suspended_days.h5", "r") as susp,
    ):
        for j, code in enumerate(pool.columns):
            key = code[3:] + (".XSHG" if code.startswith("sh") else ".XSHE")
            a = get(prices, key)
            y = a["datetime"] // 1000000
            keep = (y >= 20230101) & (y <= 20261130)
            y = y[keep]
            a = a[keep]
            ix = days.get_indexer(pd.to_datetime(y, format="%Y%m%d"))
            check(ix.min() >= 0 and (np.diff(ix) > 0).all())
            last[j] = ix[-1]
            st[:, j] = np.isin(days.strftime("%Y%m%d").astype(int), get(flags, key))
            halt = np.isin(y, get(susp, key) if key in susp else [])
            p = a["open"]
            c = a["close"]
            prev = a["prev_close"]
            check(((c > 0) & (prev >= 0)).all())
            r = c / np.where(prev > 0, prev, c) - 1
            tradable = (p > 0) & (a["volume"] > 0) & (prev > 0) & ~halt
            scale = np.cumprod(1 + r)
            mark = np.where(tradable, p / c * scale, np.r_[1, scale[:-1]])
            growth[ix[1:], j] = mark[1:] / mark[:-1]
            ret[ix[tradable], j] = r[tradable]
            ok = tradable & (a["limit_up"] > a["limit_down"]) & (a["limit_down"] > 0)
            buy[ix, j] = ok & (p < a["limit_up"] - 0.0001)
            sell[ix, j] = ok & (p > a["limit_down"] + 0.0001)
            mask[ix, j] = tradable
    valid = pool & mask & ~st
    check(np.isfinite(growth).all())
    signals = alternatives(pd.DataFrame(ret, index=days, columns=pool.columns), valid)
    rows = []
    summary = []
    for sample in ["old", "csi500"]:
        choices = pd.read_csv(OUT / (sample + "_decisions.csv"))
        choices = choices[(choices.arm == "lm_fixed_hedge10") & (choices.t >= "25-01")].set_index("t")
        clock = pd.read_csv(OUT / (sample + "_signals.csv")).set_index("signal")
        base = pd.read_csv(OUT / (sample + "_daily.csv"))
        base = base[(base.arm == "base") & base.period.isin(choices.index)]
        for method in ["momentum", "reversal", "lowvol", "hedge"]:
            for weight in [10, 25]:
                prior = None
                data = []
                for t, d in base.groupby("period", sort=False):
                    if prior != t[:2]:
                        prior = t[:2]
                        tail = None
                        pos = np.zeros(shape[1])
                    ix = days.get_indexer(d.signal)
                    check((ix >= 0).all() and (np.diff(ix) == 1).all())
                    off = ~clock.loc[d.signal].fixed.to_numpy(bool)
                    pick = choices.loc[t].selected if method == "hedge" else method
                    raw = np.zeros((len(ix), shape[1]))
                    if choices.loc[t].mandate == "reserve" and pick != "cash":
                        raw[off] = signals[pick][ix[off]] * weight / 100
                    targets, tail = orders(raw, tail, valid.to_numpy()[ix])
                    for i, target in zip(ix, targets, strict=True):
                        k = i + 1
                        x, up, dn = rebalance(pos, np.where(st[k], 0, target), buy[k], sell[k])
                        fee = abs(x - pos).sum() * 5
                        pos = x * growth[k + 1]
                        gross = (pos - x).sum() * 1e4
                        data.append(
                            dict(
                                sample=sample,
                                arm=method + str(weight),
                                signal=str(days[i].date()),
                                period=t,
                                gross=gross,
                                fee=fee,
                                net=gross - fee,
                                exposure=abs(x).sum(),
                                stale=abs(x[last < k]).sum(),
                                eligible=int(valid.iloc[i].sum()),
                            )
                        )
                rows.extend(data)
                v = pd.DataFrame(data)
                summary.append(
                    dict(
                        sample=sample,
                        arm=method + str(weight),
                        net=v.net.sum(),
                        y25=v[v.signal.str.startswith("2025")].net.sum(),
                        dd=drawdown(v.net),
                        fee=v.fee.sum(),
                        stale=v.stale.max(),
                        min_valid=int(v.eligible.min()),
                    )
                )
    write("satellite_daily", pd.DataFrame(rows))
    write("satellite", pd.DataFrame(summary))
    print(pd.DataFrame(summary).round(3).to_string(index=False), guard)
    seal(
        OUT / "satellite_manifest.json",
        {k: file_hash(OUT / k) for k in ["satellite_daily.csv", "satellite.csv"]},
    )


if __name__ == "__main__":
    build()
