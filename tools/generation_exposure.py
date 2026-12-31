"""Separate ex-post diagnostic. Limit gross deployment when style exposure expands."""

from pathlib import Path

import numpy as np
import pandas as pd


def scaling(exposure, cut, start):
    # Signal-day exposure is known before the following open. Never lever up.
    history = exposure.iloc[start:cut]
    if not len(history) or not np.isfinite(history).all():
        raise ValueError("Invalid training exposures")
    limit = float(history.mean())
    avg = exposure.rolling(20, min_periods=20).mean()
    return limit, (limit / avg.where(avg > 0)).clip(upper=1).fillna(1)


def main():
    from offline_guard import install

    refused = install()
    from factor_evolution.evaluation.replay import replay
    from factor_evolution.evaluation.scores import quintile_target
    from factor_evolution.expression.contracts import digest
    from factor_evolution.expression.research import file_hash
    from factor_evolution.library.hs300 import read, write
    from factor_evolution.library.portfolios import render
    from factor_evolution.search.contracts import START, canonical
    from factor_evolution.search.generations.study import REPORT, info
    from factor_evolution.search.report import metrics, paired
    from factor_evolution.search.seeds import seed_source

    data, src, _ = seed_source()
    r = read(REPORT)
    if (
        digest(info(data, src)) != r["study"]
        or digest({k: v for k, v in r.items() if k not in ("identity", "seconds")}) != r["identity"]
    ):
        raise ValueError("Mismatched study")
    mask = data["mask"]
    vol = data["risk"]["vol20"].where(mask)
    z = vol.sub(vol.mean(axis=1), axis=0).div(vol.std(axis=1, ddof=0), axis=0)
    old = pd.read_csv("reports/three_generations_daily.csv", index_col=0, parse_dates=["signal"])
    out = {
        "identity": r["identity"],
        "code": file_hash(Path(__file__)),
        "status": "exploratory_only",
        "folds": {},
    }
    chunks = []
    for k, f in r["folds"].items():
        start, stop = f["start"], f["stop"]
        plan = f["plans"]["fixed"]
        panels = {data["ids"][n]: canonical(data["scores"][n].iloc[:stop]) for n in ("cap02", "CORD20")}
        x = render(plan, panels, canonical(mask.iloc[:stop])).reindex(mask.index)
        target = quintile_target(x, x.notna() & mask)
        exposure = (target * z).sum(axis=1).abs()
        limit, scale = scaling(exposure, f["cut"], START)

        def trade(w, start=start, stop=stop):
            return replay(
                w, data["size"], data["market"], data["permits"], start, stop=stop, cost_bp=5
            )[0]

        baseline = trade(target)
        if not np.allclose(baseline.net_bp, old.loc[baseline.index, "fixed_net_bp"], atol=1e-9, rtol=0):
            raise ValueError("Fixed curve drift")
        adjusted = trade(target.mul(scale, axis=0))
        weights = scale.iloc[start:stop]
        # Hindsight constant size is a decomposition only, never an executable control.
        constant = trade(target * weights.mean())
        out["folds"][k] = {
            "limit": limit,
            "mean_scale": float(weights.mean()),
            "change": paired(baseline, adjusted),
            "scaled": metrics(adjusted),
            "vs_matched_size": paired(constant, adjusted),
        }
        chunks.append((baseline, adjusted, constant, weights, exposure.iloc[start:stop]))
    original, scaled, matched, size, vol_z = [pd.concat(fs) for fs in zip(*chunks, strict=True)]
    out.update(
        fixed=metrics(original),
        scaled=metrics(scaled),
        change=paired(original, scaled),
        vs_matched_size=paired(matched, scaled),
    )
    p = Path("reports/three_generations_exposure.csv")
    scaled.assign(
        fixed_net=original.net_bp,
        matched_net=matched.net_bp,
        target_scale=size,
        unscaled_abs_vol20=vol_z,
    ).to_csv(p)
    out["daily"] = file_hash(p)
    write(p.with_suffix(".json"), out)
    print(out["scaled"], out["change"])
    print("Refused Python audit events", dict(refused))


if __name__ == "__main__":
    main()
