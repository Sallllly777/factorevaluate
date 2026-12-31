"""Reconcile fixed-budget runs, isolate decisions and measure false state changes."""

from pathlib import Path

import numpy as np
import pandas as pd
from bank56 import drawdown
from inputs_e import OUT, ROOT, check, file_hash, read, seal
from report57 import paired
from run_e import spec

SAMPLES = ["old", "dec", "csi500"]
PAIRS = [
    ("lm_adaptive_select", "lm_fixed_cash"),
    ("lm_adaptive_select", "champ_fixed_cash"),
    ("lm_adaptive_select", "lm_adaptive_idle"),
    ("lm_adaptive_cash", "lm_fixed_cash"),
    ("lm_fixed_select", "lm_fixed_idle"),
    ("lm_fixed_momentum", "lm_fixed_cash"),
    ("lm_fixed_hedge10", "lm_fixed_cash"),
    ("lm_fixed_hedge10", "lm_fixed_momentum10"),
    ("lm_fixed_hedge10", "champ_fixed_hedge10"),
    ("lm_fixed_hedge25", "lm_fixed_cash"),
    ("lm_fixed_cash", "RM_fixed_cash"),
    ("lm_fixed_cash", "champ_fixed_cash"),
    ("Flash_fixed_cash", "Rule_fixed_cash"),
    ("Flash_fixed_hedge10", "Rule_fixed_hedge10"),
    ("Flash_adaptive_select", "Rule_adaptive_select"),
]


def write(name, x):
    p = OUT / (name + ".csv")
    b = x.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode("utf8")
    if p.exists():
        check(p.read_bytes() == b, name)
    else:
        p.write_bytes(b)


def metrics(a):
    p = a.net_bp
    yrs = p.groupby(a.signal.str[:4]).sum()
    return dict(
        days=len(a),
        net=p.sum(),
        y24=yrs.get("2024"),
        y25=yrs.get("2025"),
        y26=yrs.get("2026"),
        dd=drawdown(p),
        gross=a.gross_bp.sum(),
        fee=5 * a.traded.sum(),
        stress=p.sum() - 5 * a.traded.sum(),
        avg_gross=a.gross_position.mean(),
        worst=p.min(),
        flat=int(a.gross_position.lt(1e-7).sum()),
        positive_periods=int((p.groupby(a.period).sum() > 1e-7).sum()),
    )


def timing(sample, sig, base):
    out = []
    for mode in ["fixed", "adaptive"]:
        v = sig[mode].to_numpy(bool)
        for i in np.flatnonzero(np.diff(v.astype(int), prepend=1)):
            future = base.iloc[i : i + 20]
            y = float(future.net_bp.sum()) if len(future) == 20 else None
            out.append(
                dict(
                    sample=sample,
                    clock=mode,
                    signal=sig.signal.iloc[i],
                    known=sig.known.iloc[i],
                    action="restart" if v[i] else "stop",
                    future20=y,
                    correct=None if y is None else int((y > 0) if v[i] else (y < 0)),
                )
            )
    return out


def report(cmd):
    files = ["design.json", "secondary.json", "original_design.json"]
    frozen = read(ROOT / "matched.json")
    check(spec() == read(OUT / "design.json"))
    check(file_hash(Path(__file__).with_name("hedge_e.py")) == read(OUT / "secondary.json")["source"])
    changes = []
    for item in frozen["records"]:
        check(item["sha"] == file_hash(ROOT / "matched" / (item["t"] + ".npz")))
        changes.append(
            {
                **{k: item[k] for k in ["t", "packet", "model", "rule", "asof", "first"]},
                **{
                    k + "_" + name: v[name]
                    for k, v in item["plans"].items()
                    for name in ["veto", "amount"]
                },
            }
        )
    tables = {"matched": pd.DataFrame(changes)}
    summary = []
    pairs = []
    events = []
    states = []
    panel = {}
    for sample in SAMPLES:
        data = read(ROOT / (sample + "_run.json"))
        ext = read(ROOT / (sample + "_secondary.json"))
        check(data["spec"] == spec())
        if sample != "old":
            p = read(ROOT / (sample + ".json"))
            check(
                file_hash(ROOT / (sample + ".npz")) == p["sha"]
                and p["script"] == spec()["code"]["panel_e.py"]
            )
            panel[sample] = p["facts"]
        else:
            for name in ["old", "dec"]:
                original = read(ROOT / "initial" / (name + "_run.json"))
                new = read(ROOT / (name + "_run.json"))
                check(all(original[k] == new[k] for k in ["daily", "signals", "decisions"]))
        d = pd.DataFrame(data["daily"] + ext["daily"])
        l = pd.DataFrame(data["decisions"] + ext["decisions"])
        sig = pd.DataFrame(data["signals"])
        for name, x in [("daily", d), ("decisions", l), ("signals", sig)]:
            tables[sample + "_" + name] = x
        check(
            (d.signal < d.entry).all()
            and (d.entry < d.valuation).all()
            and (sig.known < sig.signal).all()
        )
        check((l.latest < l["first"]).all() and (l.slots == np.where(l.source == "base", 0, 3)).all())
        check(np.allclose(d.net_bp, d.gross_bp - 5 * d.traded, rtol=0, atol=1e-7))
        by = {k: a.set_index("signal", drop=False) for k, a in d.groupby("arm")}
        check(len(by) == 61)
        for k, a in by.items():
            log = l[l.arm == k]
            check(list(a.signal) == list(sig.signal) and a.signal.is_unique)
            check(list(a.period.unique()) == list(log.t))
            check(np.allclose(a.groupby("period", sort=False).net_bp.sum(), log.net, rtol=0, atol=1e-6))
            summary.append(
                dict(
                    sample=sample,
                    arm=k,
                    phase="main" if k in spec()["plans"] else "post",
                    slots=int(log.slots.sum()),
                    paused=int(log.paused.sum()),
                    deployed=int(log.deployed.sum()),
                    **metrics(a),
                )
            )
        events.extend(timing(sample, sig, by["base"]))
        for mode in ["fixed", "adaptive"]:
            for year, h in sig.groupby(sig.signal.str[:4]):
                a = by["base"].loc[h.signal]
                on = h[mode].to_numpy(bool)
                states.append(
                    dict(
                        sample=sample,
                        year=year,
                        clock=mode,
                        enabled=int(on.sum()),
                        paused=int((~on).sum()),
                        shadow_active=a.net_bp[on].sum(),
                        shadow_paused=a.net_bp[~on].sum(),
                    )
                )
        for k, j in PAIRS:
            x, y = by[k], by[j]
            p = paired(x, y)
            if len(x) < 40:
                p.update(low=None, high=None)
            delta = x.net_bp - y.net_bp
            pairs.append(
                dict(
                    sample=sample,
                    arm=k,
                    control=j,
                    **p,
                    worst_day=delta.min(),
                    without_best_day=delta.sum() - delta.max(),
                )
            )
    tables.update(
        summary=pd.DataFrame(summary),
        pairs=pd.DataFrame(pairs),
        events=pd.DataFrame(events),
        states=pd.DataFrame(states),
    )
    info = dict(
        panels=panel,
        costs=frozen["costs"],
        incremental_calls=0,
        settled_cash=None,
        archived_changed=sum(v["rule"] != v["model"] for v in changes),
    )
    if cmd == "verify":
        check(all((OUT / (k + ".csv")).is_file() for k in tables) and (OUT / "manifest.json").exists())
        check(read(OUT / "metadata.json") == info)
    else:
        seal(OUT / "metadata.json", info)
    for k, x in tables.items():
        write(k, x)
    files += ["metadata.json"] + [k + ".csv" for k in tables]
    manifest = {k: file_hash(OUT / k) for k in files}
    if cmd == "verify":
        check(read(OUT / "manifest.json") == manifest)
    else:
        seal(OUT / "manifest.json", manifest)
    print(cmd, len(files), "files verified", info["archived_changed"])
