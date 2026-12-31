"""Exploratory second follow-up. Trade less when the anchor itself is losing money.
All arms share exactly the same settled reference tape, including while flat."""

import sys

sys.path[:0] = ["tools", "modules/profit_v1"]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from pathlib import Path

import numpy as np
import pandas as pd
from allocator_d5 import hedge
from guard_d5 import (
    OUT,
    ROOT,
    Engine,
    arrays,
    blend,
    check,
    choose_horizon,
    file_hash,
    fixed_book,
    history_inputs,
    read,
    readtape,
    save_daily,
    seal,
    sleeve,
    spec,
    tasks,
)


def switches(ref):
    x = ref.sort_values("signal")
    check(x.valuation.is_monotonic_increasing and x.signal.is_unique)
    log = []
    for day in x.signal:
        past = x[x.valuation < day]
        pnl = past.net_bp
        slopes = [float(pnl.tail(n).sum()) if len(pnl) >= n else 0.0 for n in (20, 60, 120)]
        bad = sum(v < 0 for v in slopes)
        long = slopes[-1] < 0
        log.append(
            dict(
                signal=day,
                last=past.valuation.max() if len(past) else "",
                short=slopes[0],
                medium=slopes[1],
                slow=slopes[2],
                majority=bad >= 2,
                persistent=long and slopes[1] < 0,
                season=long,
            )
        )
    return pd.DataFrame(log)


def run():
    obj = read(ROOT / "run.json")
    check(obj["spec"] == spec())
    ref = pd.DataFrame(obj["daily"])
    ref = ref[ref.arm == "Base"]
    signals = switches(ref)
    modes = ["majority", "season", "persistent"]
    seal(
        OUT / "defense.json",
        dict(
            phase="exploratory",
            file=file_hash(Path(__file__)),
            modes=modes,
            rule="prior settled anchor trend, zero target or industry and beta protection; 5d staged",
        ),
    )
    daily = []
    plans = []
    state = {}
    rows = tasks()
    for sample in ("dev", "test"):
        e = Engine(sample)
        p = arrays(e)
        for t, f in e.folds.items():
            a, b = f["first"], f["stop"]
            r = rows[t]
            mask = p["mask"][a:b]
            hist = signals[signals.signal.isin(ref[ref.period == t].signal)]
            check(len(hist) == len(mask))
            tape = readtape(r)
            w = np.array([x["fraction"] for x in obj["forecast"] if x["t"] == t])
            tape["value"] = blend(tape, w, "")
            tape["train_value"] = blend(tape, w, "train_")
            tm, growth = history_inputs(e, p, r)
            cache = {}
            for src in ["base", "champ", "lm", "g3", "value"]:
                cache[src] = np.array(
                    [
                        hedge(z, p["mask"][d], p["industry"][d], p["style"][d], "both", None)
                        for d, z in enumerate(tape[src], a)
                    ]
                )
            for src in ("champ", "lm", "g3", "value"):
                n, _ = choose_horizon(tape["train_" + src] - tape["train_base"], tm, growth)
                for mode in modes:
                    stop = hist[mode].to_numpy()[:, None]
                    for method in ("flat", "hedge"):
                        x = np.where(stop, 0.0 if method == "flat" else cache[src], tape[src])
                        base = np.where(stop, 0.0 if method == "flat" else cache["base"], tape["base"])
                        for dynamic in [False, True]:
                            arm = src + "_" + mode + "_" + method + ("_sleeve" if dynamic else "")
                            idx = arm, f["fold"]
                            before, tail = state.get(idx, (e.empty, None))
                            if dynamic:
                                orders, tail = sleeve(x, base, tail, mask, n)
                            else:
                                orders, tail = fixed_book(x, tail, mask, 5)
                            y = e.play(t, orders, before)
                            state[idx] = y["end"], tail
                            save_daily(daily, e, t, arm, y)
                            plans.append(
                                dict(
                                    arm=arm,
                                    t=t,
                                    year=e.m.days[a].year,
                                    source=src,
                                    first=a,
                                    asof=r["cut"] + 1,
                                    risk=mode + "_" + method,
                                    horizon="sleeve" if dynamic else "fixed",
                                    n=n if dynamic else 5,
                                    net=float(y["net"].sum()),
                                    fee=float(y["traded"].sum() * 5),
                                )
                            )
        del e
    seal(
        ROOT / "defense.json",
        dict(
            design=read(OUT / "defense.json"),
            daily=daily,
            decisions=plans,
            signals=signals.to_dict("records"),
        ),
    )
    df = pd.DataFrame(daily)
    v = df.groupby(["arm", df.signal.str[:4]]).net_bp.sum().unstack()
    v["net"] = v.sum(axis=1)
    print(v.nlargest(8, "net").round(1))
    print(v.nlargest(6, "2025").round(1))


if __name__ == "__main__":
    run()
    check(not guard)
