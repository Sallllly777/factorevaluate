"""Walk-forward, rule-only evaluation of the HS300 third-batch library."""

import time
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.incremental import compare, holm, mix, simulate, summary
from ..expression.contracts import digest
from ..expression.operators.exposure import neutral
from ..expression.operators.statistics import decay
from ..expression.research import file_hash
from .hs300 import HERE, REF, read, write
from .population import OLD, choose, features, rank_ic, stats
from .similarity import daily_pairs, realized, structure, summarize

FOLDS = (
    ("24H1", "2024-01-01", "2024-06-30"),
    ("24H2", "2024-07-01", "2024-12-31"),
    ("25", "2025-01-01", "2025-12-31"),
)
PAIRS = {
    "E1": ("W030", "WVMA60", 0.35),
    "E2": ("cap02", "WVMA60", 0.2),
    "E3": ("cap02", "ILLIQ20", 0.2),
}


def panel_hash(m):
    return sha256(m.to_numpy().tobytes()).hexdigest()


def persist(path, a, target=None):
    path.mkdir(parents=True, exist_ok=True)
    a.daily.to_parquet(path / "daily.parquet")
    pd.DataFrame(a.blocked).to_parquet(path / "blocked.parquet")
    write(path / "events.json", a.events)
    if target is not None:
        from ..evaluation.scores import quintile_target

        x = target.loc[a.daily.index]
        pd.DataFrame(a.held, index=x.index, columns=x.columns).to_parquet(path / "positions.parquet")
        quintile_target(x, x.notna()).to_parquet(path / "target.parquet")


def residual(data, x):
    r = data["risk"]
    return neutral(x, *(r[k] for k in ("industry", "log_size", "beta60", "vol20", "log_amount20")))


def window(days, lo, hi):
    start = max(60, int(days.searchsorted(lo)))
    stop = int(days.searchsorted(hi, side="right")) - 2
    if stop <= start:
        raise ValueError("No fully valued observations")
    return start, stop


def evidence(data, out, dates):
    scores, mask = data["scores"], data["mask"]
    profile = digest([data["task"].id, panel_hash(mask), "raw"])

    def account(x, context=profile, elig=None):
        return simulate(data, x, 60, len(mask) - 2, context, mask=elig)

    raw = {}
    base = read(REF)
    replayed = read(Path("reports/m3_seed_blend_diagnostic.json"))
    risk_scores = {}
    perf = {}
    for k, x in scores.items():
        raw[k] = a = account(x)
        persist(out / "raw" / k, a, x)
        if k in OLD:
            for field in ("gross_bp", "net_bp", "traded"):
                if abs(a.daily[field].mean() - base["metrics"][k]["raw"][field]) > 1e-9:
                    raise ValueError("Legacy mismatch: " + k)
        risk_scores[k] = residual(data, x)
        perf[k] = {**summary(a.daily), "rank_ic": float(rank_ic(x, data["label"]).loc[dates].mean())}
    for row in replayed["results"]:
        m = mix(scores[row["anchor"]], scores[row["leg"]])
        if abs(account(m).daily.net_bp.mean() - row["blended"]) > 1e-9:
            raise ValueError("Historical blend mismatch")
    print("6 references, 10 mixtures reproduced", flush=True)
    experiments = {}
    for name, (p, k, w) in PAIRS.items():
        left = raw[p]
        x = mix(scores[p], scores[k], w, name == "E1")
        right = account(x)
        persist(out / name, right, x)
        r = compare(left, right)
        r.update(
            parent=p,
            root="AV" if p == "cap02" else p,
            incumbent="cap02",
            component=k,
            weight=w,
            center=name == "E1",
            order="rank_then_mix",
            component_net=perf[k]["net_bp"],
            unavailable=int((scores[p].notna() & scores[k].isna()).loc[dates].values.sum()),
            vs_root=compare(raw["AV" if p == "cap02" else p], right)["net"],
            vs_incumbent=compare(raw["cap02"], right)["net"],
            vs_zero=r["treatment"]["net_bp"],
        )
        common = mask & scores[p].notna() & scores[k].notna()
        intersection = panel_hash(common)
        r["intersection"] = compare(
            account(scores[p], intersection, common), account(x, intersection, common)
        )
        for which, z in (("control", scores[p]), ("treatment", x)):
            ic = rank_ic(z, data["label"]).loc[dates]
            r[which]["ic"] = float(ic.mean())
            r[which]["ic_sd"] = float(ic.std())
        controlled = account(residual(data, x), profile + "-joint")
        r["joint"] = compare(account(risk_scores[p], profile + "-joint"), controlled)
        r["vs_decay3"] = compare(account(decay(scores[p], 3).fillna(scores[p])), right)["net"]
        r["by_half"] = {
            str(y) + "H" + str(h): float(v.mean())
            for (y, h), v in (right.daily.net_bp - left.daily.net_bp).groupby(
                [dates.year, (dates.month > 6).astype(int) + 1]
            )
        }
        r["id"] = digest([profile, p, k, w, name, intersection])
        r["assessment"] = (
            "cost_drag" if r["gross"] > 0 >= r["net"] else "no_gain" if r["net"] <= 0 else "unconfirmed"
        )
        pd.DataFrame(
            {
                "control": left.daily.net_bp,
                "treatment": right.daily.net_bp,
                "delta_gross": right.daily.gross_bp - left.daily.gross_bp,
                "delta_cost": 5 * (right.daily.traded - left.daily.traded),
                "delta_net": right.daily.net_bp - left.daily.net_bp,
            }
        ).to_csv(out / name / "paired.csv")
        experiments[name] = r
    holm(list(experiments.values()))
    write(out / "pairs.json", experiments)
    print("Three paired experiments completed", flush=True)
    actual = {}
    controlled = {k: account(z, profile + "-joint").daily.net_bp for k, z in risk_scores.items()}
    for i, j in combinations(sorted(raw), 2):
        a, b = raw[i], raw[j]
        v = realized(a.held, b.held, a.daily, b.daily)
        rho = controlled[i].corr(controlled[j])
        v["joint_net_corr"] = float(rho) if np.isfinite(rho) else None
        actual[i, j] = v
    return experiments, perf, actual


def screen(data, out, dates):
    x, mask = data["scores"], data["mask"]
    trees = {k: v["tree"] for k, v in data["meta"]["info"]["formulas"].items()}
    structural = structure(trees)
    pair = daily_pairs({k: v.loc[dates] for k, v in x.items()}, mask.loc[dates])
    pd.concat({"|".join(k): v for k, v in pair.items()}, names=["pair", "date"]).to_parquet(
        out / "daily_pairs.parquet"
    )
    diagnostic = summarize(pair, dates, structural)
    # Only the spectral diagnostic requires a common (positive semidefinite) matrix.
    common = mask.loc[dates].copy()
    for score in x.values():
        common &= score.loc[dates].notna()
    from .similarity import standardized

    z = {k: standardized(v.loc[dates].where(common)) for k, v in x.items()}
    good = (common.sum(axis=1) >= 200).to_numpy()
    for v in z.values():
        good &= np.isfinite(v).all(axis=1)
    metrics = {k: features(s, x["cap02"], data["label"], mask).loc[dates] for k, s in x.items()}
    pd.concat(metrics, names=["candidate", "date"]).to_parquet(out / "features.parquet")
    choices = {}
    for fold, lo, hi in FOLDS:
        days = mask.index
        t, stop = window(days, lo, hi)
        train = days[60 : t - 2]
        p = summarize(pair, train, structural)
        valid = good & dates.isin(train)
        for (i, j), r in p.items():
            r["common_rho"] = (
                float(np.einsum("ij,ij->i", z[i], z[j])[valid].mean())
                if valid.sum() >= max(120, 0.8 * len(train))
                else None
            )
        m = {k: stats(z.loc[train]) for k, z in metrics.items()}
        selection = choose(m, p, data["ids"])
        selection.update(
            metrics=m,
            start=str(train[0].date()),
            last_signal=str(train[-1].date()),
            valuation=str(days[t - 1].date()),
            first_test=str(days[t].date()),
            last_test=str(days[stop - 1].date()),
            sensitivity={
                str(shift): {
                    k: v["members"]
                    for k, v in choose(m, p, data["ids"], shift=shift)["policies"].items()
                }
                for shift in (-0.05, 0.05)
            },
        )
        selection["pairs"] = {"|".join(k): v for k, v in p.items()}
        selection["seeds"] = {
            str(s): choose(m, p, data["ids"], seed=s)["policies"]["S1"]["members"]
            for s in range(43, 62)
        }
        choices[fold] = selection
    write(out / "choices.json", choices)
    annual = {str(y): summarize(pair, dates[dates.year == y], structural) for y in dates.year.unique()}
    for k, row in diagnostic.items():
        row["annual"] = {y: a[k] for y, a in annual.items()}
    return choices, diagnostic, {k: stats(z) for k, z in metrics.items()}


def stage(data):
    dates = data["mask"].index[60:-2]
    if str(dates[0].date()) != data["task"].start or str(dates[-1].date()) != data["task"].end:
        raise ValueError("Calendar mismatch")
    key = digest(
        [
            data["task"].id,
            data["meta"]["key"],
            data["artifacts"],
            {k.name: file_hash(k) for k in sources()},
        ]
    )
    out = HERE / key[:16]
    out.mkdir(parents=True, exist_ok=True)
    cached = out / "stage.json"
    if cached.exists():
        record = read(cached)
        if record["key"] != key or any(file_hash(out / k) != v for k, v in record["hashes"].items()):
            raise ValueError("Changed study inputs or files")
        return out, record
    start = time.perf_counter()
    _, pairs, stats_all = screen(data, out, dates)
    print("Selections locked", out, flush=True)
    exp, perf, held = evidence(data, out, dates)
    rows = {"|".join(ab): {**v, **held[ab]} for ab, v in pairs.items()}
    record = {
        "key": key,
        "experiments": exp,
        "raw": perf,
        "coverage": stats_all,
        "neighbours": rows,
        "annual_coverage": {
            k: {str(y): stats(df) for y, df in v.groupby(v.index.year)}
            for k, v in (
                (key, frame.droplevel(0))
                for key, frame in pd.read_parquet(out / "features.parquet").groupby(level=0)
            )
        },
        "sources": {k.name: file_hash(k) for k in sources()},
        "hashes": {
            str(p.relative_to(out)): file_hash(p)
            for p in out.rglob("*")
            if p.is_file() and "race" not in p.parts and p.name not in ("race.json", "stage.json")
        },
        "stage_seconds": time.perf_counter() - start,
    }
    write(cached, record)
    return out, record


def sources():
    root = Path(__file__).parent
    return [
        root / k
        for k in (
            "models.py",
            "hs300.py",
            "similarity.py",
            "population.py",
            "study.py",
            "race.py",
            "batch3.py",
            "../evaluation/incremental.py",
            "../evaluation/replay.py",
            "../evaluation/scores.py",
        )
    ]
