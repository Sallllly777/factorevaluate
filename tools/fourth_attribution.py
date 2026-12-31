"""Separate, post-run attribution; never writes to the decision store."""

from pathlib import Path

import numpy as np
import pandas as pd
from offline_guard import install


def conditional_target(score, scale, start, band):
    """At a binding risk cap, refill from current ranks without protecting old names."""
    ranks = score.rank(axis=1, method="first").to_numpy()
    old = np.zeros(score.shape[1])
    target = np.zeros_like(ranks)
    for t in range(start, len(score)):
        x = ranks[t].copy()
        n = int(np.isfinite(x).sum())
        k = n // 5
        if not k:
            old.fill(0)
            continue
        edge = k + (int(band * n) if scale.iloc[t] >= 1 else 0)
        x[(old > 0) & (x > n - edge)] += n
        x[(old < 0) & (x <= edge)] -= n
        idx = np.argsort(x)[:n]
        old.fill(0)
        old[idx[:k]] = -1 / k
        old[idx[-k:]] = 1 / k
        target[t] = old
    return pd.DataFrame(target, index=score.index, columns=score.columns)


def main():
    refused = install()
    from fourth.portfolio import START, Panel, risk_stats, scaling
    from fourth.study import manifest

    from factor_evolution.evaluation.replay import replay
    from factor_evolution.expression.contracts import digest
    from factor_evolution.expression.research import file_hash
    from factor_evolution.library.hs300 import read, write
    from factor_evolution.search.report import metrics, paired
    from factor_evolution.search.seeds import seed_source

    r = read(Path("reports/fourth_v1.json"))
    data, src, calendar = seed_source()
    if (
        digest(manifest(data, src)) != r["study"]
        or digest([{k: v for k, v in r.items() if k not in ("identity", "files")}, r["files"]])
        != r["identity"]
    ):
        raise ValueError("Study drift")
    original = pd.read_csv("reports/fourth_daily.csv", parse_dates=["signal"], index_col="signal")
    details = {}
    combined = {}

    def results(curves):
        return {
            "metrics": {k: metrics(x) for k, x in curves.items()},
            "comparisons": {
                a + "-" + b: paired(curves[b], curves[a])
                for a, b in (
                    ("adaptive", "prior"),
                    ("adaptive", "prior_cost"),
                    ("signal", "prior"),
                    ("no_cost", "signal"),
                    ("full", "no_cost"),
                    ("signal", "parent"),
                )
            },
        }

    for name, f in r["folds"].items():
        cut, start, stop = calendar[name]
        p = Panel(data, stop)
        target = p.target(None)
        limit, scale = scaling((target * p.z["vol20"]).sum(axis=1).abs(), cut, START)
        band = f["costs"]["fixed"]["band"]
        new = conditional_target(p.anchor, scale, start, band)
        node = f["nodes"]["full"]
        prior = None
        if node:
            prior = next(
                q["before"][node["alias"]]
                for q in f["arms"]["full"]["rounds"]
                if q["after"][node["alias"]] == node and q["before"][node["alias"]] != node
            )
        ctrl = {
            "prior": target.mul(scale, axis=0),
            "adaptive": new.mul(scale, axis=0),
            "signal": p.target(node).mul(scale, axis=0),
            "parent": p.target(prior).mul(scale, axis=0),
        }
        for k in ("prior_cost", "full", "no_cost"):
            source, mode, b = f["plans"][k]
            ctrl[k] = p.execute(f["nodes"][source], cut, start, mode, b)[0]
        curves = {}
        for k, w in ctrl.items():
            held = []
            daily = replay(
                w.reindex(data["mask"].index, fill_value=0.0),
                data["size"],
                data["market"],
                data["permits"],
                start,
                stop=stop,
                cost_bp=5,
                positions=held,
            )[0]
            if k in ("prior", "prior_cost", "full", "no_cost") and not np.allclose(
                daily.net_bp, original.loc[daily.index, k + "_net_bp"], atol=1e-9, rtol=0
            ):
                raise ValueError("Baseline changed")
            curves[k] = daily.join(risk_stats(np.array(held), daily.index, p.z, p.risk))
            combined.setdefault(k, []).append(curves[k])
        details[name] = dict(
            band=band,
            limit=limit,
            eligible_days=int((scale.iloc[start:] == 1).sum()) if band else 0,
            **results(curves),
        )
    total = {k: pd.concat(v) for k, v in combined.items()}
    p = Path("reports/fourth_attribution.csv")
    pd.concat(
        [v[["gross_bp", "traded", "net_bp"]].add_prefix(k + "_") for k, v in total.items()], axis=1
    ).to_csv(p)
    out = dict(
        identity=r["identity"],
        status="exploratory_only",
        code=file_hash(Path(__file__)),
        daily=file_hash(p),
        folds=details,
        **results(total),
    )
    write(p.with_suffix(".json"), out)
    print({k: x["net_bp"] for k, x in out["metrics"].items()})
    print("Refused Python audit events", dict(refused))


if __name__ == "__main__":
    main()
