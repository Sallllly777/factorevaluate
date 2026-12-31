"""Sensitivity only. Never select a window here. Equal gross scaling is diagnostic."""

import sys

sys.path[:0] = ["tools", "modules/profit_v1"]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from pathlib import Path

from book_d5 import write
from bank56 import drawdown
from defense_d5 import (
    OUT,
    ROOT,
    Engine,
    arrays,
    blend,
    check,
    file_hash,
    fixed_book,
    np,
    pd,
    read,
    readtape,
    save_daily,
    seal,
    tasks,
)


def check_windows():
    ref = pd.DataFrame(read(ROOT / "run.json")["daily"])
    tape = ref[ref.arm == "Base"].sort_values("signal")
    pilots = read(ROOT / "defense.json")
    archived = pd.DataFrame(pilots["daily"])
    rows = tasks()
    windows = [100, 120, 140]
    seal(
        OUT / "sensitivity.json",
        dict(
            posthoc=True,
            source=file_hash(Path(__file__)),
            windows=windows,
            checks=["cold", "no_cold", "lag5", "floor25", "equal_exposure"],
        ),
    )
    core = {x["t"]: [] for x in read(ROOT / "run.json")["forecast"]}
    for x in read(ROOT / "run.json")["forecast"]:
        core[x["t"]].append(x["fraction"])
    paths = {"lm": "LM", "champ": "Champion", "g3": "Edit", "value": "Value"}
    scale = {}
    for k, a in paths.items():
        # Hindsight-matched static exposure for attribution only.
        scale[k] = (
            archived[archived.arm == k + "_season_flat"].gross_position.mean()
            / ref[ref.arm == a].gross_position.mean()
        )
    table = []
    for s in tape.signal:
        past = tape[tape.valuation < s]
        p = past.net_bp
        d = {str(n): float(len(p) < n or p.tail(n).sum() >= 0) for n in windows}
        d["no_cold"] = float(len(p) >= 120 and d["120"])
        d["lag5"] = float(len(p) < 125 or p.iloc[:-5].tail(120).sum() >= 0)
        d["floor25"] = max(0.25, d["120"])
        table.append(dict(**d, signal=s, known=past.valuation.max() if len(p) else "", obs=len(p)))
    clock = pd.DataFrame(table)
    daily = []
    states = {}
    for sample in ("dev", "test"):
        e = Engine(sample)
        p = arrays(e)
        for t, f in e.folds.items():
            tape_now = readtape(rows[t])
            tape_now["value"] = blend(tape_now, np.array(core[t]), "")
            hist = clock[clock.signal.isin(tape[tape.period == t].signal)]
            mask = p["mask"][f["first"] : f["stop"]]
            for k in paths:
                for mode in ("100", "120", "140", "no_cold", "lag5", "floor25", "equal_exposure"):
                    arm = k + "_" + mode
                    multiplier = (
                        scale[k] if mode == "equal_exposure" else hist[mode].to_numpy()[:, None]
                    )
                    key = arm, f["fold"]
                    before, tail = states.get(key, (e.empty, None))
                    orders, last = fixed_book(tape_now[k] * multiplier, tail, mask, 5)
                    y = e.play(t, orders, before)
                    states[key] = (y["end"], last)
                    save_daily(daily, e, t, arm, y)
        del e
    df = pd.DataFrame(daily)
    stats = []
    for a, z in df.groupby("arm"):
        src, mode = a.split("_", 1)
        if mode == "120":
            x = archived[archived.arm == src + "_season_flat"]
            check(np.allclose(z.net_bp, x.net_bp, rtol=0, atol=1e-7))
        net = z.net_bp.sum()
        fees = z.traded.sum() * 5
        stats.append(
            dict(
                arm=a,
                net=net,
                fees=fees,
                stress=net - fees,
                dd=drawdown(z.net_bp.to_numpy()),
                mean_gross=z.gross_position.mean(),
                days_active=int((z.gross_position > 1e-7).sum()),
                **z.groupby(z.signal.str[:4]).net_bp.sum().to_dict(),
            )
        )
    write(pd.DataFrame(stats), "sensitivity")
    write(df, "sensitivity_daily")
    write(clock, "sensitivity_clock")
    print(
        pd.DataFrame(stats)
        .query('arm.str.startswith("lm_")', engine="python")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    check_windows()
    check(not guard)
