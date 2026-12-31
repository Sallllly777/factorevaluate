"""Hold the test set, reference paths, decision clocks and exits fixed across comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd
from bank56 import drawdown
from book_d5 import OUT, ROOT, check, file_hash, read, write
from defense_d5 import switches
from policy_d5 import readtape, seal, spec, tasks
from report57 import paired


def summary(a, g, phase):
    x = g.net_bp
    fees = 5 * g.traded.sum()
    years = x.groupby(g.index.str[:4]).sum()
    return dict(
        arm=a,
        phase=phase,
        net=x.sum(),
        gross=g.gross_bp.sum(),
        fees=fees,
        stress=x.sum() - fees,
        dd=drawdown(x.to_numpy()),
        exposure=g.gross_position.mean(),
        active=int((g.gross_position > 1e-7).sum()),
        worst_year=years.min(),
        dispersion=years.std(ddof=0),
        ex_best_day=x.sum() - x.max(),
        last_day=x.iloc[-1],
        ex_last=x.iloc[:-1].sum(),
        pos_periods=int((x.groupby(g.period).sum() > 1e-7).sum()),
        **years.to_dict(),
    )


def evaluate(d, phases):
    by = {a: g.set_index("signal") for a, g in d.groupby("arm")}
    out = []
    pairs = []
    for a, x in by.items():
        check(
            len(x) == 696
            and x.index.equals(by["LM"].index)
            and x.index.is_unique
            and x.index.is_monotonic_increasing
        )
        out.append(summary(a, x, phases[a]))
        refs = ["LM", "Champion"]
        if a in ("Edit", "Value", "Value_both_cohort", "Edit_cohort", "LM_cohort", "Value_both"):
            refs.append(
                {
                    "Edit": "Base",
                    "Value": "Edit",
                    "Value_both_cohort": "Value_both",
                    "Edit_cohort": "Edit",
                    "LM_cohort": "LM",
                    "Value_both": "Value",
                }[a]
            )
        if a.endswith("_sleeve"):
            refs.append(a.removesuffix("_sleeve"))
        if a.endswith("_season_flat") or a.endswith("_season_flat_sleeve"):
            refs += ["lm_season_flat", "champ_season_flat"]
        for ref in dict.fromkeys(refs):
            if ref != a:
                base = by[ref]
                p = paired(x, base)
                diff = x.net_bp - base.net_bp
                pairs.append(
                    dict(
                        arm=a,
                        base=ref,
                        ex_best_day=diff.sum() - diff.max(),
                        ex_last=diff.iloc[:-1].sum(),
                        **p,
                    )
                )
    stats = pd.DataFrame(out)
    tests = pd.DataFrame(pairs)
    bench = stats[stats.arm.isin(["LM", "Champion"])]
    stats["gate"] = (
        (stats.net > bench.net.max())
        & (stats["2025"] > 0)
        & (stats.dd < bench.dd.min())
        & (stats.fees < bench.fees.min())
        & stats.arm.isin(
            tests[tests.base.isin(["LM", "Champion"])]
            .groupby("arm")
            .without_best.min()
            .loc[lambda x: x > 0]
            .index
        )
    )
    return stats, tests


def export(cmd):
    reg = read(ROOT / "run.json")
    check(reg["spec"] == spec() == read(OUT / "design.json"))
    d = []
    q = []
    phases = {}
    for name in ("run", "explore", "defense"):
        obj = reg if name == "run" else read(ROOT / (name + ".json"))
        if name != "run":
            design = read(OUT / (name + ".json"))
            path = "guard" if name == "explore" else name
            check(
                obj["design"] == design
                and file_hash(Path(__file__).with_name(path + "_d5.py"))
                == design.get("source", design.get("file"))
            )
        if name == "defense":
            sig = pd.DataFrame(obj["signals"])
            check(sig.equals(switches(d[0][d[0].arm == "Base"])) and (sig["last"] < sig.signal).all())
            write(sig, "switches")
        d.append(pd.DataFrame(obj["daily"]))
        q.append(pd.DataFrame(obj["decisions"]))
        for a in d[-1].arm.unique():
            check(a not in phases)
            phases[a] = name
    daily = pd.concat(d, ignore_index=True)
    plans = pd.concat(q, ignore_index=True)
    check(len(phases) == 146 and len(plans) == 36 * 146 and (plans["asof"] < plans["first"]).all())
    check((daily.signal < daily.entry).all() and (daily.entry < daily.valuation).all())
    check(np.allclose(daily.gross_bp - 5 * daily.traded, daily.net_bp, rtol=0, atol=1e-7))
    check(
        np.allclose(
            plans.set_index(["arm", "t"]).net.sort_index(),
            daily.groupby(["arm", "period"]).net_bp.sum(),
            rtol=0,
            atol=1e-7,
        )
    )
    forecast = pd.DataFrame(reg["forecast"])
    check(len(forecast) == 108 and (forecast["last"] < forecast["first"]).all())
    check(
        (forecast.groupby("t").fraction.sum() <= 1.000001).all()
        and (forecast[~forecast.eligible].fraction == 0).all()
    )
    detail = []
    for t, r in tasks().items():
        readtape(r)
        h = forecast[(forecast.maturity < r["first"]) & forecast.eligible]
        check((forecast[forecast.t == t].n == len(h)).all())
        check(len(set(z["key"] for z in r["items"])) == 3)
        for j, z in enumerate(r["items"], 1):
            detail.append(
                dict(
                    t=t,
                    slot=j,
                    edit=r["action"],
                    old_terminal=r["original"],
                    cut=r["cut"],
                    first=r["first"],
                    maturity=r["maturity"],
                    **z,
                )
            )
    cyc = pd.DataFrame(reg["cycles"])
    check((cyc["last"] < cyc["first"]).all())
    annual, tests = evaluate(daily, phases)
    s = annual.set_index("arm")
    check(
        abs(s.loc["Champion", "net"] - 986.211951) < 1e-5
        and abs(s.loc["LM", "net"] - 1035.952891) < 1e-5
    )
    a = pd.read_csv(OUT / "attribution.csv")
    by_state = (
        a.groupby(["arm", "year", "state"])[
            ["net", "gross", "fees", "long", "short", "industry", "beta60"]
        ]
        .sum()
        .reset_index()
    )
    by_year = (
        a.groupby(["arm", "year"])[
            [
                "net",
                "gross",
                "fees",
                "long",
                "short",
                "industry",
                "common",
                "beta60",
                "log_size",
                "vol20",
                "log_amount20",
                "residual",
            ]
        ]
        .sum()
        .reset_index()
    )
    x = forecast[forecast.eligible & (forecast.n >= 12)]
    acc = pd.DataFrame(
        [
            dict(
                n=len(x),
                mae=(x.forecast - x.y).abs().mean(),
                zero_mae=x.y.abs().mean(),
                rho=x.forecast.rank().corr(x.y.rank()),
                hits=((x.forecast > 0) == (x.y > 0)).sum(),
            )
        ]
    )
    for f, k in [
        (daily, "daily"),
        (plans, "decisions"),
        (forecast, "forecast"),
        (cyc, "cycles"),
        (pd.DataFrame(detail), "lineage"),
        (annual, "summary"),
        (tests, "pairs"),
        (by_year, "annual"),
        (by_state, "state"),
        (acc, "accuracy"),
    ]:
        write(f, k)
    files = {
        f.name: file_hash(f)
        for f in OUT.iterdir()
        if f.suffix in (".csv", ".json") and f.name != "manifest.json"
    }
    if cmd == "report":
        seal(OUT / "manifest.json", files)
    check(read(OUT / "manifest.json") == files)
    print(cmd, len(daily), len(forecast), annual.gate.sum(), "passed")
