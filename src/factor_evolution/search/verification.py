"""Independent rerender of stored positions, fees and date boundaries. No policy feedback."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.incremental import simulate
from ..evaluation.scores import quintile_target
from ..expression.contracts import digest
from ..expression.research import file_hash
from ..library.hs300 import read, write
from ..library.portfolios import plan_id, render
from ..library.race import winner
from .accounts import contrast
from .contracts import DAILY, REPORT, START, STRATEGIES, WINDOWS, canonical, manifest, training_view
from .diagnostics import diagnose, freeze
from .policies import allocate
from .report import CANDIDATES, build
from .seeds import load_seeds, seed_source


def check_future(data, source, fold, cut, expected):
    cutoff = source["choices"][fold]["valuation"]
    seeds = load_seeds(source, fold, cutoff)
    disturbed = dict(data)
    disturbed["scores"] = {}
    for k in [s["alias"] for s in seeds] + ["cap02"]:
        x = data["scores"][k].copy()
        x.iloc[cut:] = 12345.0
        disturbed["scores"][k] = x
    for field, value in (("mask", False), ("label", -999.0)):
        x = data[field].copy()
        x.iloc[cut:] = value
        disturbed[field] = x
    view = training_view(disturbed, cut, cutoff)
    table = freeze(seeds, [diagnose(s, view, n) for s in seeds for n in WINDOWS], view)
    if table != expected:
        raise ValueError("Candidate table changed after future perturbation")


def rebuild(data, path, start, stop, files):
    scores = {data["ids"][k]: canonical(v.iloc[:stop]) for k, v in data["scores"].items()}
    mask = canonical(data["mask"].iloc[:stop])
    result = {}
    for key, h in files.items():
        folder = path / key[:20]
        meta = read(folder / "meta.json")
        if file_hash(folder / "meta.json") != h:
            raise ValueError("Changed replay metadata")
        for filename, sha in meta["files"].items():
            if file_hash(folder / filename) != sha:
                raise ValueError("Changed artifact")
        plan = meta["plan"]
        if key != (plan_id(plan) if plan else "base"):
            raise ValueError("Plan mismatch")
        score = render(plan, scores, mask) if plan else scores[data["ids"]["cap02"]]
        # The persisted account uses the signal date as its named index.
        target = quintile_target(score, mask & np.isfinite(score)).iloc[start:stop]
        target = target.rename_axis("signal")
        pd.testing.assert_frame_equal(
            target, pd.read_parquet(folder / "target.parquet"), check_exact=True, check_freq=False
        )
        a = simulate(data, score.reindex(data["mask"].index), start, stop, meta["context"])
        held = pd.read_parquet(folder / "positions.parquet")
        if not held.index.equals(target.index) or not held.columns.equals(target.columns):
            raise ValueError("Position axes")
        np.testing.assert_allclose(a.held, held.to_numpy(), atol=1e-12, rtol=0)
        pd.testing.assert_frame_equal(
            a.daily, pd.read_parquet(folder / "daily.parquet"), check_exact=True, check_freq=False
        )
        result[key] = a.daily
    return result


def verify():
    r = read(REPORT)
    if file_hash(CANDIDATES) != r["candidate_hash"]:
        raise ValueError("Candidate export changed")
    if (
        r["identity"] != digest({k: v for k, v in r.items() if k not in ("runtime", "identity")})
        or file_hash(DAILY) != r["daily_hash"]
    ):
        raise ValueError("Published evidence changed")
    data, src, calendar = seed_source()
    inputs = dict(
        **manifest(),
        snapshot=src["snapshot"],
        experiment=src["experiment"],
        screen_key=src["screen_key"],
    )
    if digest(inputs) != r["study_id"]:
        raise ValueError("Study ID mismatch")
    root = Path(r["artifacts"])
    checked = 0
    curves = {}
    for name, f in r["folds"].items():
        cut, start, stop = calendar[name]
        check_future(data, src, name, cut, f["table"])
        parts = r["accounts"][name]
        past = rebuild(data, root / name / "train", START, cut, parts["train"])
        future = rebuild(data, root / name / "test", start, stop, parts["test"])
        for arm in STRATEGIES:
            fit = f["arms"][arm]
            decision = allocate(f["table"], arm)
            if fit["allocation"] != decision or [x["key"] for x in fit["trials"]] != [
                x["key"] for x in decision["selected"]
            ]:
                raise ValueError("Selection drift")
            for t in fit["trials"]:
                if contrast(past["base"], past[t["plan_id"]], "verify") != t["evidence"]:
                    raise ValueError("Training drift")
            best = winner(fit["trials"])
            if (best["plan"] if best else None) != f["plans"][arm]:
                raise ValueError("Winner drift")
        curves[name] = {k: future[plan_id(v) if v else "base"] for k, v in f["plans"].items()}
        checked += len(past) + len(future)
        print("Verified", name, checked, flush=True)
    df = build(r, curves)
    if r != read(REPORT):
        raise ValueError("Aggregate drift")
    saved = pd.read_csv(DAILY, index_col=0, parse_dates=["signal", "entry", "valuation"])
    pd.testing.assert_frame_equal(df, saved, check_freq=False, check_exact=False, rtol=0, atol=1e-9)
    evidence = {
        "study_id": r["study_id"],
        "identity": r["identity"],
        "accounts": checked,
        "days": len(df),
        "future_perturbation": list(curves),
        "reconstructed": True,
    }
    write(REPORT.with_name("inner_evolution_verification.json"), evidence)
    print(evidence)
