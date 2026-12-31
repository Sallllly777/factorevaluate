"""Post-selection diagnostic. No selection or policy changes to the main run."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import numpy as np
import pandas as pd
from control55 import OUT, ROOT, risk_path
from evolve53 import Prefix, material
from expand52 import compare, simulate
from fe_memory.audit import paired, summary
from fe_memory.base import FOUR, check, digest, inputs, read, seal
from fourth.portfolio import Panel
from selection53 import source
from weights54 import blend

from factor_evolution.search.contracts import START
from factor_evolution.search.generations.engine import STYLES


def cap(base, other, styles, limit):
    # For each signal find maximal active sleeve along base -> other obeying |z| <= |base| + limit.
    if not base.index.equals(other.index) or not base.columns.equals(other.columns):
        raise ValueError("unaligned target")
    w = pd.Series(1.0, index=base.index)
    for name in STYLES:
        s = styles[name].loc[base.index]
        origin = (s * base).sum(axis=1)
        delta = (s * (other - base)).sum(axis=1)
        allowed = origin.abs() + limit
        upper = ((allowed - np.sign(delta) * origin) / delta.abs().replace(0, np.nan)).fillna(1.0)
        w = w.clip(upper=upper)
    if not w.between(0, 1).all():
        raise ValueError("invalid sleeve")
    return w


def variants(p, b, s, c):
    out = {"B0": b, "Seed": s, "G1": c, "Fixed25": blend(b, c, 0.25)}
    trace = {}
    for k, x in [("SeedCap", s), ("G2Cap", c)]:
        w = cap(b, x, p.z, FOUR["gate"]["style_abs_add"])
        out[k] = blend(b, x, w)
        trace[k] = w
        # Slower re-expansion after a binding exposure cap. The current cap always dominates.
        if k == "G2Cap":
            w3 = w.rolling(5, min_periods=1).mean().clip(upper=w)
            out["G3Cap"] = blend(b, x, w3)
            trace["G3Cap"] = w3
    return out, pd.DataFrame(trace)


def run(sample, p, market):
    data, src, cal = sample
    folds, _ = source()
    log = read(ROOT / "selection.json")
    nodes = read(ROOT / "lineage.json")["nodes"]
    seed, child = nodes["G0"], nodes["G1"]
    seal(
        ROOT / "supplement.json",
        dict(
            main=digest(log),
            phase="posthoc",
            caps=list(STYLES),
            trigger=FOUR["gate"]["style_abs_add"],
            release=5,
            buffer=0.05,
            trend=60,
        ),
    )
    p.scores[child["id"]] = material(market, data, child, p.stop)
    raw, trace = variants(p, p.target(None), p.target(seed), p.target(child))
    ac = {k: simulate(data, p, v, START, p.stop) for k, v in raw.items()}
    records = []
    for t, f in folds.items():
        m = f["search"] - START
        train = {k: x.iloc[:m] for k, x in ac.items()}
        for k in ("G1", "Fixed25", "G2Cap", "G3Cap"):
            parent = {"G1": "Seed", "G2Cap": "G1", "G3Cap": "G2Cap", "Fixed25": "Seed"}[k]
            cmp = compare(train["B0"], train[parent], train[k])
            structural = compare(train["B0"], train["SeedCap"], train[k])
            failures = [
                z for z in cmp["reasons"] if z not in ("below_anchor", "no_parent_gain", "negative_net")
            ]
            records.append(
                dict(
                    period=t,
                    case=log[t]["case"],
                    arm=k,
                    train_edge=cmp["anchor_gain"],
                    parent_edge=cmp["parent_gain"],
                    vs_budgeted_seed=structural["parent_gain"],
                    risk_ok=not failures,
                    passed=cmp["accepted"],
                    reasons="|".join(cmp["reasons"]),
                )
            )
    seal(ROOT / "supplement_train.json", records)
    path = risk_path(ac["B0"].net_bp)
    # Lagged 60-signal profitability gate; smooth the binary exposure target over five sessions.
    recent = ac["B0"].net_bp.shift(2).rolling(60).mean()
    trend = (0.5 + 0.5 * recent.gt(0).astype(float)).rolling(5).mean()
    series = {}
    rows = []
    weights = []
    for fold, (cut, a, b) in cal.items():

        def get(node, band=0, a=a, b=b, cut=cut):
            return p.execute(node, cut, a, "dynamic", band)[0].iloc[a:b]

        base = get(None)
        targets, w = variants(p, base, get(seed), get(child))
        buffered = get(None, 0.05)
        w["Trend"] = trend.loc[base.index]
        w["Risk"] = path.Risk.loc[base.index]
        weights.append(w)
        targets.update(
            Buffer=buffered,
            BufferRisk=buffered.mul(w.Risk, axis=0),
            Trend=base.mul(w.Trend, axis=0),
            BufferTrend=buffered.mul(w.Trend, axis=0),
        )
        for k, x in targets.items():
            series.setdefault(k, []).append(simulate(data, p, x, a, b, True).assign(fold=fold))
        for t, f in folds.items():
            if f["fold"] != fold or not log[t]["case"]:
                continue
            u, v = f["first"], f["stop"]
            zz = {k: simulate(data, p, tar, u, v) for k, tar in targets.items() if k in raw}
            for k, x in zz.items():
                rows.append(
                    dict(
                        period=t,
                        arm=k,
                        vs_base=float((x.net_bp - zz["B0"].net_bp).sum()),
                        vs_seed=float((x.net_bp - zz["Seed"].net_bp).sum()),
                        vs_cap_seed=float((x.net_bp - zz["SeedCap"].net_bp).sum()),
                        vol=float((x.vol20_abs - zz["B0"].vol20_abs).mean()),
                        amount=float((x.log_amount20_abs - zz["B0"].log_amount20_abs).mean()),
                    )
                )
        print("Supplement", fold, flush=True)
    series = {k: pd.concat(v) for k, v in series.items()}
    old = pd.read_csv(OUT / "daily.csv")
    stats = {}
    for k, x in series.items():
        check(len(x) == 479)
        if k in ("B0", "G1", "Seed"):
            check(
                np.allclose(
                    old[old.arm == ("G0" if k == "Seed" else k)].net_bp, x.net_bp, rtol=0, atol=1e-9
                )
            )
        stats[k] = dict(
            **summary(x),
            public_total=float(x.after_public_bp.sum()),
            stress_total=float(x.stress_net_bp.sum()),
            folds={f: float(z.net_bp.sum()) for f, z in x.groupby("fold")},
            paired=paired(series["B0"], x),
        )
        print(k, round(x.net_bp.sum(), 3), flush=True)
    pd.concat(series, names=["arm", "signal"]).to_csv(OUT / "supplement_daily.csv")
    pd.DataFrame(rows).to_csv(OUT / "supplement_cases.csv", index=False)
    pd.DataFrame(records).to_csv(OUT / "supplement_training.csv", index=False)
    pd.concat(weights).to_csv(OUT / "supplement_weights.csv", index_label="signal")
    seal(OUT / "supplement.json", dict(posthoc=True, metrics=stats, selection=digest(log)))


if __name__ == "__main__":
    sample = inputs()
    stop = max(v[-1] for v in sample[2].values())
    run(sample, Panel(sample[0], stop), Prefix(sample[0], stop))
    check(not guard)
