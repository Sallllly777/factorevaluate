"""Causal, fixed-quota policy replay. Holdouts evaluated only against a sealed design."""

from pathlib import Path

import numpy as np
import pandas as pd
from defense_d5 import switches
from inputs_e import OUT, ROOT, Engine, check, file_hash, read, seal
from panel_e import external
from policy_d5 import tasks
from rules_e import ALTS, alternatives, clocks, orders, route, select, ticket
from run5d import save_daily


def configs():
    out = {}
    for arm in ["champ", "lm", "Rule", "Flash", "RM"]:
        for clock in ["fixed", "adaptive"]:
            for mode in ["cash", "idle", "select", "equal"]:
                out[arm + "_" + clock + "_" + mode] = [arm, clock, mode]
    for mode in ALTS:
        out["lm_fixed_" + mode] = ["lm", "fixed", mode]
    out["lm_always"] = ["lm", "always", "cash"]
    out["base"] = ["base", "always", "cash"]
    return out


def spec():
    return dict(
        version="5E.1",
        primary="lm_adaptive_select",
        comparators=["champ_fixed_cash", "lm_fixed_cash"],
        matched=["Rule_fixed_cash", "Flash_fixed_cash"],
        mandate="period start risk-off: only three reserve candidates, at most 25%, base on recovery. Otherwise original three slots and no reserve.",
        cost=5,
        stress=10,
        early="2024-2026-11",
        time_test="2026-12-01..25, carry November slate, reset holdings",
        transfer="CSI500 available subset (185/645), frozen contemporaneous choices 2025-08..2026-11, stream from 2025-01",
        plans=configs(),
        thresholds=dict(low=0.4, high=0.6, experts=[60, 100, 120, 140], review=120, positive_blocks=2),
        code={
            p.name: file_hash(p)
            for p in [
                Path(__file__).with_name(k + ".py") for k in ["rules_e", "run_e", "inputs_e", "panel_e"]
            ]
            + [ROOT / "matched.json"]
        },
    )


def record(a, b, fold):
    return dict(first=int(a), stop=int(b), fold=fold)


def panel_chunks(sample, rows, dates):
    if sample == "old":
        for split in ("dev", "test"):
            e = Engine(split)
            yield e, [(t, t) for t in e.folds]
        return
    e = external(sample)
    slots = []
    if sample == "dec":
        a = e.m.days.get_loc("2026-12-01")
        e.folds = {"Dec": record(a, len(e.m.days) - 2, "Dec")}
        slots = [("Dec", "26-12")]
    else:
        e.folds = {}
        for t in rows:
            if t < "25-08":
                continue
            idx = dates[dates.period == t].signal
            a, b = e.m.days.get_loc(idx.iloc[0]), e.m.days.get_loc(idx.iloc[-1]) + 1
            check(list(e.m.days[a:b].strftime("%Y-%m-%d")) == idx.tolist(), t)
            e.folds[t] = record(a, b, t[:2])
            slots.append((t, t))
    yield e, slots


def targets(sample, e, slots, rows, d5):
    if sample == "old":
        result = {}
        for t, key in slots:
            path = ROOT / "matched" / (key + ".npz")
            check(rows[key]["sha"] == file_hash(path))
            with np.load(path, allow_pickle=False) as f:
                result[t] = dict(f)
        return result
    result = {}
    pool = {}
    for t, key in slots:
        f = e.folds[t]
        a, b = f["first"], f["stop"]
        start = next(u["first"] for u in e.folds.values() if u["fold"] == f["fold"])

        def retrieve(k, f=f, start=start, a=a, b=b):
            idx = f["fold"], k
            if idx not in pool:
                pool[idx] = e.compute(k, start - 2, start)
            return pool[idx][a:b]

        alloc = {k: d5[key]["alloc"][k] for k in ("base", "lm", "champ")}
        for k, v in rows[key]["plans"].items():
            alloc[k] = [(v["keys"][-1], v["amount"])] if v["amount"] else []
        result[t] = {}
        for k, v in alloc.items():
            z = (1 - sum(w for _, w in v)) * retrieve("B0")
            for path, w in v:
                z += w * retrieve(path)
            result[t][k] = z * e.trend[a:b, None]
        if t == slots[-1][0] or f["fold"] != list(e.folds.values())[list(e.folds).index(t) + 1]["fold"]:
            pool.clear()
    return result


def simulate(e, t, raw, mask, book):
    f = e.folds[t]
    before, tail = book.get(f["fold"], (e.empty, None))
    o, last = orders(raw, tail, mask[f["first"] : f["stop"]])
    y = e.play(t, o, before)
    book[f["fold"]] = (y["end"], last)
    return y


def prepare_review(e, mask, candidates, a):
    # Replay only the past 120 signals. Orders entered T+1, marked T+2, last mark at a-1.
    start = a - 122
    check(start > 5)
    e.folds["_review"] = record(start, a - 2, "_review")
    try:
        return np.column_stack(
            [simulate(e, "_review", candidates[k][start : a - 2], mask, {})["net"] for k in ALTS]
        )
    finally:
        del e.folds["_review"]


def replay(sample):
    cfg = spec()
    check(read(OUT / "design.json") == cfg)
    frozen = read(ROOT / "matched.json")
    check(frozen["source"] == file_hash(Path(__file__).with_name("inputs_e.py")))
    rows = {v["t"]: v for v in frozen["records"]}
    d5 = tasks()
    reference = pd.read_csv(Path("reports/horizon_v1/daily.csv"))
    dates = reference[reference.arm == "Base"].copy()
    daily = []
    log = []
    switches_book = []
    series = []
    if sample == "dec":
        series = dates.to_dict("records")
    policies = configs()
    for e, slots in panel_chunks(sample, rows, dates):
        tape = targets(sample, e, slots, rows, d5)
        mask = e.pack.p.mask.to_numpy(bool)
        candidates = alternatives(e.pack.fields["returns"], e.pack.p.mask)
        books = {a: {} for a in policies}
        refbook = {}
        if sample == "csi500":
            end = e.folds[slots[0][0]]["first"]
            # Common anchor warm-up. Exposure calibrated on the first 60 sessions only.
            start = 65
            e.folds["_warm"] = record(start, end, "warm")
            raw = e.compute("B0", start - 2, start)[start:end] * e.trend[start:end, None]
            save_daily(series, e, "_warm", "shadow", simulate(e, "_warm", raw, mask, {}))
            del e.folds["_warm"]
        for t, _key in slots:
            f = e.folds[t]
            a, b = f["first"], f["stop"]
            core = tape[t]["base"]
            baseline = simulate(e, t, core, mask, refbook)
            save_daily(series, e, t, "shadow", baseline)
            sig = clocks(pd.DataFrame(series)).tail(b - a)
            check((sig.known < sig.signal).all())
            switches_book.extend(sig.to_dict("records"))
            reserve = None
            for arm, (src, clock, method) in policies.items():
                on = np.ones(b - a, bool) if clock == "always" else sig[clock].to_numpy(bool)
                mandate = ticket(on[0], method)
                pick = "cash"
                quoted = {}
                branch = core if mandate == "reserve" else tape[t][src]
                z = np.zeros_like(core)
                if mandate == "reserve":
                    if reserve is None:
                        reserve = select(prepare_review(e, mask, candidates, a))
                    pick, quoted = reserve
                    if method != "select":
                        pick = method
                    if pick in ALTS:
                        z = candidates[pick][a:b]
                    elif pick == "equal":
                        z = sum(candidates[k][a:b] for k in ALTS) / 3
                raw = route(branch, core, z, on, mandate, method)
                y = simulate(e, t, raw, mask, books[arm])
                save_daily(daily, e, t, arm, y)
                log.append(
                    dict(
                        t=t,
                        arm=arm,
                        clock=clock,
                        source=src,
                        method=method,
                        mandate=mandate,
                        slots=0 if src == "base" else 3,
                        selected=pick,
                        first=a,
                        latest=a - 1,
                        days=b - a,
                        paused=int((~on).sum()),
                        deployed=int((~on).sum()) if pick in ALTS + ["equal"] else 0,
                        net=float(y["net"].sum()),
                        fees=float(5 * y["traded"].sum()),
                        **quoted,
                    )
                )
    df = pd.DataFrame(daily)
    if sample == "old":
        for k, ref in [
            ("base", "Base"),
            ("lm_fixed_cash", "lm_season_flat"),
            ("champ_fixed_cash", "champ_season_flat"),
            ("lm_always", "LM"),
        ]:
            u = df[df.arm == k]
            v = reference[reference.arm == ref]
            cols = ["net_bp", "gross_bp", "traded"]
            check(
                list(u.signal) == list(v.signal) and np.allclose(u[cols], v[cols], rtol=0, atol=1e-7), k
            )
        check((switches(dates).season.to_numpy() != pd.DataFrame(switches_book).fixed.to_numpy()).all())
    expected = {"old": 696, "dec": 17, "csi500": 318}[sample]
    check(len(switches_book) == expected, (len(switches_book), expected))
    seal(
        ROOT / (sample + "_run.json"),
        dict(sample=sample, spec=cfg, daily=daily, decisions=log, signals=switches_book),
    )
    print(sample, len(daily), "ok")


def main(cmd):
    if cmd == "replay":
        import sys

        seal(OUT / "design.json", spec())
        replay(sys.argv[2])
    else:
        from report_e import report

        report(cmd)
