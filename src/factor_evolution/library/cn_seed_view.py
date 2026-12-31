"""Versioned research seeds and a self-contained report, from verified replay artifacts."""

import json
from pathlib import Path

import pandas as pd

from ..expression.contracts import digest
from ..expression.research import file_hash
from .cn_compare import DAILY
from .cn_seed import REF
from .hs300 import read, write


def export(r):
    if file_hash(DAILY) != r["daily_sha256"]:
        raise ValueError("Changed daily returns")
    c = read(REF)["catalog"]
    roles = list(r["config"]["lanes"])
    config = r["choices"]["next"]
    cohorts = {}
    for arm in r["config"]["arms"]:
        picks = config["policies"][arm]["members"]
        cohorts[arm] = [dict(role=role, alias=k, **c[k]) for role, k in zip(roles, picks, strict=True)]
        if not all(v["id"] == r["ids"][v["alias"]] for v in cohorts[arm]):
            raise ValueError("Changed parent")
    frozen = {
        "version": "cn-six@1",
        "experiment": r["uid"],
        "status": "development_only",
        "data_cutoff": config["valuation"],
        "last_signal": config["last_signal"],
        "snapshot": r["snapshot"],
        "control": c["cap02"],
        "cohorts": cohorts,
    }
    write(Path("reports/cn_next_seeds.json"), dict(**frozen, identity=digest(frozen)))
    df = pd.read_csv(DAILY)
    bundle = {
        "dates": df.signal.tolist(),
        "curves": {
            k: df[[k + "_gross_bp", k + "_traded"]].values.tolist()
            for k in (
                "base",
                "S1",
                "S2",
                "S3",
                "S1_basket",
                "S2_basket",
                "S3_basket",
                "self3",
                "fixed",
                "union",
            )
        },
    }
    bundle["folds"] = {}
    for name, fold in r["folds"].items():
        bundle["folds"][name] = {}
        for arm in ("S1", "S2", "S3", "fixed", "union"):
            f = fold[arm]
            best = f["fit"]["winner"]
            s = r["choices"][name]["policies"][arm]
            bundle["folds"][name][arm] = [
                s["members"],
                s["limit"],
                best["parent"] if best else "cap02",
                best["window"] if best else 1,
                f["selected"]["net"],
            ]
    text = Path("design/cn_seed_view.html").read_text(encoding="utf8")
    Path("reports/cn_seeds.html").write_text(
        text.replace("__RESULT__", json.dumps(bundle, allow_nan=False)), encoding="utf8"
    )
