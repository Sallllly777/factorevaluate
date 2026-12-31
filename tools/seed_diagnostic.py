"""Read-only planning diagnostic. No new factor registration or performance selection."""

import json
from itertools import combinations
from pathlib import Path

from offline_guard import install


def main():
    install()
    import numpy as np
    import pandas as pd

    from factor_evolution.data import store
    from factor_evolution.evaluation.scores import quintile_target
    from factor_evolution.expression.operators.exposure import rank
    from factor_evolution.expression.research import RISK, file_hash, load_companion
    from factor_evolution.library import seed_task
    from factor_evolution.runner import run

    def read(p):
        return json.loads(Path(p).read_bytes())

    ref = read("reports/neutral_v1.json")
    source = Path("design/m3_candidates.json")
    formulas = read(source)
    root = Path(".local/snapshots") / ref["snapshot"]
    pool = pd.read_parquet(".local/runs/supplements-20261226-194324/members_research.parquet")
    close = store.panels(root, ["close"], "parquet")["close"]
    risk, hashes = load_companion(Path(ref["companion"]), ref["snapshot"], RISK, close)
    assert hashes == ref["files"]
    panels, info = run(root, formulas, policy="no_st", membership=pool, research=Path(ref["companion"]))
    days = pool.index[60:-2]
    seeds = list(ref["formulas"])
    valid = pool.copy()
    for name in seeds:
        assert formulas[name] == ref["formulas"][name]
        valid &= panels[name].notna()
    for values in risk.values():
        valid &= values.notna()
    mask = rank(panels["A"].where(valid), risk["industry"]).loc[days].notna()
    count = int(mask.values.sum())
    assert count == ref["coverage"]["matched"]
    daily = Path(".local/runs/neutral-20261227-092332/daily.csv")
    returns = (
        pd.read_csv(daily, parse_dates=["date"])
        .query("stage=='raw'")
        .pivot(index="date", columns="factor", values="net_bp")
    )
    assert returns.index.equals(days)
    task = seed_task()
    out = {
        "snapshot": ref["snapshot"],
        "candidates": file_hash(source),
        "daily": file_hash(daily),
        "days": len(days),
        "matched": count,
        "fields_missing_from_v1": {},
        "coverage": {},
        "pairs": [],
    }
    ranked = {}
    weights = {}
    for key, panel in panels.items():
        x = panel.loc[days].where(mask)
        try:
            task.compile(formulas[key])
        except ValueError:
            out["fields_missing_from_v1"][key] = "use validated derived recipe on a new task"
        out["coverage"][key] = {
            "finite": int(x.count().sum()),
            "pct": round(x.count().sum() * 100 / count, 3),
            "days_with_100_unique": int((x.nunique(axis=1) >= 100).sum()),
            "history": info["formulas"][key]["history"],
            "id": info["formulas"][key]["formula_id"],
        }
        if key in seeds:
            ranked[key] = x.rank(axis=1, pct=True)
            weights[key] = quintile_target(x, mask).to_numpy()
            assert np.isclose(returns[key].mean(), ref["metrics"][key]["raw"]["net_bp"])
    for a, b in combinations(seeds, 2):
        rho = ranked[a].corrwith(ranked[b], axis=1)
        same = np.minimum(np.abs(weights[a]), np.abs(weights[b])) * (weights[a] * weights[b] > 0)
        out["pairs"].append(
            {
                "a": a,
                "b": b,
                "rank_mean": float(rho.mean()),
                "abs_rank_mean": float(rho.abs().mean()),
                "same_side_target": float(same.sum(axis=1).mean() / 2),
                "net_corr": float(returns[a].corr(returns[b])),
            }
        )
    # No new labels used. Screen all pairs on the same full intersection.
    all_mask = mask.copy()
    for panel in panels.values():
        all_mask &= panel.loc[days].notna()
    groups = list(panels)
    m = all_mask.to_numpy()
    per_day = all_mask.sum(axis=1).to_numpy()
    ids = np.repeat(np.arange(len(days)), per_day)
    vectors = []
    held = []
    for panel in panels.values():
        score = panel.loc[days].where(all_mask)
        pct = score.rank(axis=1)
        unit = pct.sub(pct.mean(axis=1), axis=0).div(pct.std(axis=1, ddof=0), axis=0)
        assert np.isfinite(unit.to_numpy()[m]).all()
        vectors.append(unit.to_numpy()[m])
        held.append(np.sign(quintile_target(score, all_mask).to_numpy()[m]))
    out["full_intersection"] = int(m.sum())
    out["calendar_pairs"] = []
    matrix = np.eye(len(groups))
    for i, j in combinations(range(len(groups)), 2):
        r = np.bincount(ids, weights=vectors[i] * vectors[j]) / per_day
        h = np.bincount(ids, weights=(held[i] * held[j] > 0).astype(float)) / (2 * (per_day // 5))
        matrix[i, j] = matrix[j, i] = r.mean()
        out["calendar_pairs"].append(
            dict(
                zip(
                    ("a", "b", "rho", "avg_abs", "overlap"),
                    (groups[i], groups[j], float(r.mean()), float(abs(r).mean()), float(h.mean())),
                    strict=True,
                )
            )
        )
    out["effective_rank"] = {}
    for label, members in {
        "previous": seeds,
        "proposal": ["A", "MOM60_5", "GAP", "KLOW2", "WVMA60", "ILLIQ20"],
        "catalog": groups,
    }.items():
        loc = [groups.index(g) for g in members]
        vals = np.linalg.eigvalsh(matrix[np.ix_(loc, loc)])
        out["effective_rank"][label] = {
            "members": members,
            "participation_ratio": float(vals.sum() ** 2 / (vals @ vals)),
        }
    xref = panels["V"].loc[days].where(mask)
    inverse = (
        run(root, {"flip": "-cs_rank(ts_mean(volume,20)/volume)"}, policy="no_st", membership=pool)[0][
            "flip"
        ]
        .loc[days]
        .where(mask)
    )
    common = xref.notna() & inverse.notna()
    out["inverse_check"] = {
        "common": int(common.values.sum()),
        "mean_rank": float(
            xref.where(common).rank(axis=1).corrwith(inverse.where(common).rank(axis=1), axis=1).mean()
        ),
        "target_mismatch_days": int(
            (quintile_target(xref, common) != quintile_target(inverse, common)).any(axis=1).sum()
        ),
    }
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
