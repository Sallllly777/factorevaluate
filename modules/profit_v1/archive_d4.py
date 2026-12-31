"""5D.4 | cost-matched shadow ledger from previously evaluated slates."""

import sys
from pathlib import Path

sys.path[:0] = ["modules/selection_v1", "tools"]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from fit_d3 import dataset
from study_d3 import (
    OUT,
    PRIOR,
    ROOT,
    Engine,
    check,
    features,
    file_hash,
    files,
    np,
    pd,
    read,
    seal,
    shadow,
)

LOCAL = Path(".local/profit_v1")
REPORT = Path("reports/profit_v1")
SOURCES = [
    "WideE",
    "WideFixed",
    "Fixed",
    "Plain",
    "Diverse",
    "Value",
    "Example",
    "LLM",
    "Terminal_R_Trend",
    "Terminal_RM_Trend",
    "Terminal_LM_Trend",
]
POOLS = {"Wide": "WideE", "LM": "Terminal_LM_Trend", "R": "Terminal_R_Trend"}


def groups(rows):
    a = np.array([x["series"] for x in rows], dtype=float)
    a -= a.mean(axis=1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-10)
    links = abs(a @ a.T) >= 0.9
    labels = list(range(len(rows)))
    for i, j in zip(*np.where(np.triu(links, 1)), strict=True):
        old = labels[j]
        labels = [labels[i] if u == old else u for u in labels]
    return labels


def lineage():
    files()
    return {
        str(file): file_hash(file)
        for file in [
            Path(__file__),
            PRIOR / "decisions.csv",
            ROOT / "pools.json",
            OUT / "daily.csv",
            ROOT / "trees.json",
            ROOT / "forecast.json",
            Path("modules/outer_v1/engine5d.py"),
            Path("modules/selection_v1/portfolio_d3.py"),
        ]
    }


def build():
    LOCAL.mkdir(exist_ok=True, parents=True)
    summary = lineage()
    old = pd.read_csv(PRIOR / "decisions.csv", keep_default_na=False)
    slates = {(q.period, q.arm): q.generation.split("|") for q in old.itertuples() if q.arm in SOURCES}
    wide = {q["t"]: q for q in dataset() if q["pool"] == "Wide"}
    alt = {q["t"]: q for q in dataset() if q["pool"] == "Conditional"}
    rows = []
    book = {}
    for sample in ["dev", "test"]:
        e = Engine(sample)
        for t, f in e.folds.items():
            r = wide[t]
            paths = {a: slates[t, a] for a in SOURCES}
            paths["Conditional"] = [x["key"] for x in alt[t]["candidates"]]
            keys = list(dict.fromkeys(k for g in paths.values() for k in g))
            check(
                f["first"] == r["first"]
                and f["stop"] + 1 == r["maturity"]
                and f["cut"] + 1 < r["first"]
            )
            for a in POOLS.values():
                check(len(set(paths[a])) == len(paths[a]) == 3)
            check(paths["WideE"] == [x["key"] for x in r["candidates"]])
            xs = [features(e, t, r["i"], None, [], k) for k in keys]
            labels = shadow(e, t, keys, book)
            for z, (y, c), group in zip(xs, labels, groups(xs), strict=True):
                z.update(y=y, cost=c, cluster=group)
            for a, b in zip(xs[:3], r["candidates"], strict=True):
                check(abs(a["y"] - b["y"]) < 1e-7 and abs(a["cost"] - b["cost"]) < 1e-7)
            rows.append(
                dict(
                    t=t,
                    i=r["i"],
                    first=f["first"],
                    maturity=f["stop"] + 1,
                    fold=f["fold"],
                    paths=paths,
                    items={x["key"]: x for x in xs},
                )
            )
            print(t, len(keys), flush=True)
        del e
    check(len(rows) == 36)
    seal(LOCAL / "slates.json", dict(inputs=summary, rows=rows))


def load():
    info = read(LOCAL / "slates.json")
    check(info["inputs"] == lineage())
    return info["rows"]


if __name__ == "__main__":
    sys.modules["archive_d4"] = sys.modules[__name__]
    if sys.argv[1] == "build":
        build()
    else:
        from experiment import main

        main(sys.argv[1])
    check(not guard)
