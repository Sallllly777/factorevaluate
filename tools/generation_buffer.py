"""Post-selection execution attribution only. One fixed five-percentile retention band."""

from pathlib import Path

import numpy as np
import pandas as pd


def buffered(score, start, stop, band=0.05):
    """Protect prior target members still within the exit band, then refill by current rank."""
    if not 0 <= band < 0.3:
        raise ValueError("Invalid retention band")
    ranks = score.iloc[start:stop].rank(axis=1, method="first").to_numpy()
    values = ranks.copy()
    old = np.zeros(score.shape[1])
    for i, row in enumerate(ranks):
        n = int(np.isfinite(row).sum())
        k = n // 5
        if not k:
            old.fill(0)
            continue
        edge = k + int(n * band)
        values[i, (old > 0) & (row > n - edge)] += n
        values[i, (old < 0) & (row <= edge)] -= n
        order = np.argsort(values[i])[:n]
        old.fill(0)
        old[order[:k]] = -1
        old[order[-k:]] = 1
    out = score.copy()
    out.iloc[start:stop] = values
    return out


def main():
    from offline_guard import install

    refused = install()
    from factor_evolution.evaluation.incremental import simulate
    from factor_evolution.evaluation.scores import quintile_target
    from factor_evolution.expression.contracts import digest
    from factor_evolution.expression.research import file_hash
    from factor_evolution.library.hs300 import read, write
    from factor_evolution.library.portfolios import render
    from factor_evolution.search.accounts import Bank
    from factor_evolution.search.generations.materialize import Market, ensure
    from factor_evolution.search.generations.study import REPORT, info
    from factor_evolution.search.report import metrics, paired
    from factor_evolution.search.seeds import seed_source

    r = read(REPORT)
    data, src, _ = seed_source()
    if (
        digest(info(data, src)) != r["study"]
        or digest({k: v for k, v in r.items() if k not in ("seconds", "identity")}) != r["identity"]
    ):
        raise ValueError("Study identity")
    market = Market(data)
    combined = {}
    details = {}
    for name, f in r["folds"].items():
        start, stop = f["start"], f["stop"]
        bank = Bank(data, Path(r["archive"]) / name / "test", r["study"] + name, start, stop)
        for arm, fit in f["arms"].items():
            if fit["node"]:
                ensure(market, bank, fit["node"])
        details[name] = {}
        cache = {}
        for arm in ("fixed", "static", "P1", "P2", "feedback"):
            plan = f["plans"][arm]
            key = bank.key(plan)
            if key not in cache:
                raw = bank.compute(plan)
                if bank.files[key] != f["test"][key]:
                    raise ValueError("Original account changed")
                x = render(plan, bank.scores, bank.mask) if plan else bank.scores[data["ids"]["cap02"]]
                x = x.where(bank.mask)
                baseline = quintile_target(x, x.notna()).iloc[start:stop]
                zero = buffered(x, start, stop, 0)
                if not baseline.equals(quintile_target(zero, x.notna()).iloc[start:stop]):
                    raise ValueError("Zero band changed targets")
                adjusted = buffered(x, start, stop).reindex(data["mask"].index)
                revised = simulate(data, adjusted, start, stop, bank.context).daily
                cache[key] = raw, revised
            raw, revised = cache[key]
            details[name][arm] = paired(raw, revised)
            combined.setdefault(arm, []).append((raw, revised))
    result = {
        "identity": r["identity"],
        "band": 0.05,
        "status": "exploratory_only",
        "folds": details,
        "code": file_hash(Path(__file__)),
        "totals": {},
    }
    df = pd.DataFrame()
    for arm, rows in combined.items():
        raw, b = [pd.concat(items) for items in zip(*rows, strict=True)]
        result["totals"][arm] = {"delta": paired(raw, b), "metrics": metrics(b)}
        for k in ("gross_bp", "traded", "net_bp"):
            df[arm + "_" + k] = b[k]
        print(arm, metrics(b)["net_bp"], paired(raw, b)["net"])
    path = Path("reports/three_generations_buffer.csv")
    df.to_csv(path)
    result["daily"] = file_hash(path)
    write(path.with_suffix(".json"), result)
    print("Refused Python audit events", dict(refused))


if __name__ == "__main__":
    main()
