"""Special audit on the supplemental holding-space rule. Always report stricter seed veto."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import pandas as pd
from control55 import OUT, ROOT, diversify
from evolve53 import Prefix, material
from expand52 import compare, simulate
from fe_memory.audit import paired, summary
from fe_memory.base import check, digest, inputs, read, seal
from fourth.portfolio import Panel
from overlay55 import variants
from selection53 import review
from study55 import source55
from weights54 import blend, weights

from factor_evolution.search.contracts import START


def run(sample, p, market):
    data, src, cal = sample
    folds, exp, prior = source55()
    alloc = diversify(exp)
    nodes = read(ROOT / "lineage.json")["nodes"]
    seed, child = nodes["G0"], nodes["G1"]
    p.scores[child["id"]] = material(market, data, child, p.stop)
    raw, _ = variants(p, p.target(None), p.target(seed), p.target(child))
    lookup = {"plan_id": "confirm55", "alias": "CN02"}

    # The audit helper needs only Panel.target. Supply the exact holding-space target for review.
    class AuditPanel:
        def __init__(self):
            self.z, self.risk = p.z, p.risk

        def target(self, node):
            return raw["G3Cap" if node else "B0"]

    view = AuditPanel()
    cut = max(f["search"] for f in folds.values())
    bank = {
        k: simulate(data, p, x, START, cut)
        for k, x in raw.items()
        if k in ("B0", "G2Cap", "G3Cap", "Seed", "SeedCap")
    }
    planned = {}
    ref = {}
    for t, f in folds.items():
        m = f["search"] - START
        x = {k: v.iloc[:m] for k, v in bank.items()}
        checks = {k: compare(x["B0"], x[k], x["G3Cap"]) for k in ("G2Cap", "Seed", "SeedCap")}
        ok = checks["G2Cap"]["accepted"] and checks["SeedCap"]["accepted"]
        audit = review(data, view, lookup, f, ref) if ok else None
        yes = bool(audit and not audit["veto"])
        planned[t] = dict(
            case=prior[t]["Fix"]["seat"] == "CN02",
            direct=checks["G2Cap"]["accepted"],
            matched=ok,
            strict=ok and checks["Seed"]["accepted"],
            audit=audit,
            deploy=yes,
            strict_deploy=yes and checks["Seed"]["accepted"],
            chosen=alloc[t]["selected"] == "CN02",
        )
    seal(ROOT / "confirmation.json", planned)
    series = {}
    for g, (cut, a, b) in cal.items():
        base, s, c = [p.execute(n, cut, a, "dynamic", 0)[0].iloc[a:b] for n in (None, seed, child)]
        targets, _ = variants(p, base, s, c)
        orders = {k: base.copy() for k in ["B0", "Matched", "Strict", "Allocated"]}
        for t, f in folds.items():
            r = planned[t]
            if f["fold"] != g or not r["deploy"]:
                continue
            u, v = f["first"], f["stop"]
            idx = p.mask.index[u:v]
            child_target = targets["G3Cap"].loc[idx]
            diff = (
                simulate(data, p, child_target, u, v).net_bp
                - simulate(data, p, base.loc[idx], u, v).net_bp
            )
            w = weights(diff, r["audit"]["series"])
            active = blend(base.loc[idx], child_target, [z["weight"] for z in w])
            for k, flag in [
                ("Matched", True),
                ("Strict", r["strict_deploy"]),
                ("Allocated", r["chosen"] and r["strict_deploy"]),
            ]:
                if flag:
                    orders[k].loc[idx] = active
        for name, o in orders.items():
            series.setdefault(name, []).append(simulate(data, p, o, a, b, True).assign(fold=g))
    series = {k: pd.concat(v) for k, v in series.items()}
    check(
        abs(series["B0"].net_bp.sum() - read(OUT / "report.json")["metrics"]["B0"]["cumulative_bp"])
        < 1e-8
    )
    stats = {k: dict(**summary(x), paired=paired(series["B0"], x)) for k, x in series.items()}
    pd.concat(series, names=["arm", "signal"]).to_csv(OUT / "confirmation_daily.csv")
    summary_rows = []
    for t, r in planned.items():
        row = {k: v for k, v in r.items() if k != "audit"}
        summary_rows.append(
            dict(period=t, **row, veto="|".join(r["audit"]["veto"]) if r["audit"] else "no_review")
        )
    z = pd.DataFrame(summary_rows)
    z.to_csv(OUT / "confirmation.csv", index=False)
    seal(OUT / "confirmation.json", dict(digest=digest(planned), metrics=stats, stage="posthoc"))
    print(
        z.sum(numeric_only=True),
        z[z.case].sum(numeric_only=True),
        {k: x["cumulative_bp"] for k, x in stats.items()},
    )


if __name__ == "__main__":
    sample = inputs()
    stop = max(v[-1] for v in sample[2].values())
    run(sample, Panel(sample[0], stop), Prefix(sample[0], stop))
    check(not guard)
