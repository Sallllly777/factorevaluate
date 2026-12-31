"""Identity of the frozen 4A / 4B replay and training-only views."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..expression.contracts import digest
from ..expression.research import file_hash
from ..library.hs300 import read
from ..library.study import panel_hash

CONFIG = Path("design/inner_evolution_v1.json")
HOME = Path(".local/library/inner_evolution")
REPORT = Path("reports/inner_evolution_v1.json")
DAILY = Path("reports/inner_evolution_daily.csv")
LIMITS = {"expressions": 24, "accounts": 6, "model_calls": 0, "tokens": 0, "micro_cny": 0}
WINDOWS = (1, 3, 10)
ARMS = ("S1", "S2", "S3")
STRATEGIES = ("P1", "P2", "family")
START = 60


def manifest():
    config = read(CONFIG)
    if (
        config["status"] != "development_only"
        or config["limits"] != LIMITS
        or config["windows"] != list(WINDOWS)
        or config["policies"] != list(STRATEGIES)
        or config["cohort"] != "rolling"
        or (config["anchor"], config["weight"], config["fee_bp"]) != ("cap02", 0.2, 5)
        or config["support"] != {"min_stocks": 200, "min_fraction": 0.8, "min_corr_days": 120}
    ):
        raise ValueError("Unsupported study settings")
    for name, h in config["references"].items():
        if file_hash(Path(name)) != h:
            raise ValueError("Reference drift: " + name)
    root = Path(__file__).parent
    paths = [
        *root.glob("*.py"),
        *(
            root.parent / "library" / n
            for n in (
                "budget.py",
                "records.py",
                "portfolios.py",
                "cn_seed.py",
                "development.py",
                "population.py",
                "race.py",
                "similarity.py",
                "study.py",
                "cn_fields.py",
                "cn_pairs.py",
                "cn_eval.py",
                "hs300.py",
            )
        ),
        *(root.parent / "evaluation" / n for n in ("incremental.py", "scores.py", "replay.py")),
    ]
    return {
        "config": config,
        "sources": {p.relative_to(root.parent).as_posix(): file_hash(p) for p in paths},
    }


@dataclass(frozen=True)
class TrainingView:
    mask: pd.DataFrame
    labels: pd.DataFrame
    scores: dict
    ids: dict
    context: str


def canonical(x):
    # NumPy contractions can reduce the decay window in different orders on F vs C input.
    # Keep the frozen Parquet panel's row-major layout even after a pandas copy.
    return pd.DataFrame(
        np.ascontiguousarray(x.to_numpy()), index=x.index, columns=x.columns, copy=False
    )


def training_view(data, cut, valuation):
    days = data["mask"].index
    if (
        not days.is_monotonic_increasing
        or not days.is_unique
        or not START < cut <= len(days) - 2
        or str(days[cut + 1].date()) != valuation
    ):
        raise ValueError("Unvalued training range")
    mask = canonical(data["mask"].iloc[:cut])
    scores = {k: canonical(x.iloc[:cut]) for k, x in data["scores"].items()}
    labels = canonical(data["label"].iloc[START:cut])
    for frame in [*scores.values(), labels]:
        idx = mask.index[START:] if frame is labels else mask.index
        if not frame.columns.equals(mask.columns) or not frame.index.equals(idx):
            raise ValueError("Panel alignment")
    ctx = digest(
        [data["task"].id, cut, valuation, panel_hash(mask), [str(x.date()) for x in days[: cut + 2]]]
    )
    return TrainingView(mask, labels, scores, data["ids"], ctx)
