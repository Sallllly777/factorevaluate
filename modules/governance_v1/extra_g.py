"""Construct a new price-only universe by a single as-of liquidity screen. No 5F outcome read."""

import sys

sys.path[:0] = ["tools", "modules/discovery_v1", "modules/recovery_v1"]
import json
from pathlib import Path

from broad_e import ROOT, get, guard, h5py, np, pd
from freeze_f import sha

D = Path(".local/governance_v1")


def main():
    cutoff = "2025-05-30"
    folder = ROOT / "csi500"
    banned = set()
    for path in [Path(".local/bao-2022/supplement/members"), folder / "members"]:
        for f in path.glob("*.csv"):
            if f.stem <= cutoff:
                banned.update(pd.read_csv(f).code.str.upper().str.replace(".", "", regex=False))
    assert len(banned) >= 800
    days = pd.DatetimeIndex(pd.read_csv(folder / "index.csv", parse_dates=["date"]).date)
    nums = days.strftime("%Y%m%d").astype(int).to_numpy()
    prefix = nums[nums <= 20250530][-60:]
    paths = [
        Path(".local/llm_v1/holdout26/stocks.h5"),
        folder / "st_stock_days.h5",
        folder / "suspended_days.h5",
    ]
    with (
        h5py.File(paths[0], "r") as prices,
        h5py.File(paths[1], "r") as flags,
        h5py.File(paths[2], "r") as susp,
    ):
        choices = []
        for key in prices:
            if (
                key[6:] not in (".XSHE", ".XSHG")
                or not key[:6].isdigit()
                or not key.startswith(("00", "30", "60", "68"))
            ):
                continue
            symbol = ("SH" if key.endswith("XSHG") else "SZ") + key[:6]
            if symbol in banned or key not in flags:
                continue
            a = get(prices, key)
            if not len(a):
                continue
            dates = a["datetime"] // 1000000
            if dates[0] > 20240601:
                continue
            w = a[np.isin(dates, prefix)]
            if len(w) != 60 or (w["volume"] > 0).sum() < 57 or 20250530 in get(flags, key):
                continue
            med = float(np.median(w["total_turnover"]))
            if med > 0:
                choices.append((-med, key))
        with np.load(".local/discovery_v1/external.npz", allow_pickle=False) as old:
            assert sorted(k for _, k in sorted(choices)[:400]) == sorted(old["names"])
        names = [k for _, k in sorted(choices)[400:1200]]
        assert len(names) == 800
        shape = (len(nums), len(names))
        active = np.zeros(shape, bool)
        st = active.copy()
        buy = active.copy()
        sell = active.copy()
        growth = np.ones(shape)
        ret = np.full(shape, np.nan)
        last = np.zeros(shape[1], int)
        for j, key in enumerate(names):
            a = get(prices, key)
            y = a["datetime"] // 1000000
            keep = (y >= nums[0]) & (y <= nums[-1])
            y = y[keep]
            a = a[keep]
            ix = np.searchsorted(nums, y)
            assert np.array_equal(nums[ix], y) and np.all(np.diff(ix) > 0)
            last[j] = ix[-1]
            st[:, j] = np.isin(nums, get(flags, key))
            halt = np.isin(y, get(susp, key) if key in susp else [])
            p = a["open"]
            c = a["close"]
            prev = a["prev_close"]
            assert (c > 0).all() and (prev >= 0).all()
            r = c / np.where(prev > 0, prev, c) - 1
            live = (p > 0) & (a["volume"] > 0) & (prev > 0) & ~halt
            scale = np.cumprod(1 + r)
            mark = np.where(live, p / c * scale, np.r_[1, scale[:-1]])
            growth[ix[1:], j] = mark[1:] / mark[:-1]
            ret[ix[live], j] = r[live]
            ok = live & (a["limit_up"] > a["limit_down"]) & (a["limit_down"] > 0)
            buy[ix, j] = ok & (p < a["limit_up"] - 0.0001)
            sell[ix, j] = ok & (p > a["limit_down"] + 0.0001)
            active[ix, j] = live
    assert np.isfinite(growth).all() and (growth > 0).all()
    file = D / "extra.npz"
    values = dict(
        days=nums,
        names=np.array(names),
        mask=active & ~st,
        st=st,
        buy=buy,
        sell=sell,
        growth=growth,
        ret=ret,
        last=last,
    )
    if not file.exists():
        np.savez_compressed(file, **values)
    with np.load(file, allow_pickle=False) as z:
        for k, v in values.items():
            assert np.array_equal(z[k], v, equal_nan=v.dtype.kind == "f")
    meta = dict(
        sha=sha(file),
        asof=cutoff,
        excluded=len(banned),
        qualified=len(choices),
        n=len(names),
        end=int(nums[-1]),
        sources=[sha(p) for p in paths],
        script=sha(Path(__file__)),
    )
    p = D / "extra.json"
    if not p.exists():
        p.write_text(json.dumps(meta, indent=2))
    assert json.loads(p.read_bytes()) == meta
    print(meta, guard)


if __name__ == "__main__":
    main()
