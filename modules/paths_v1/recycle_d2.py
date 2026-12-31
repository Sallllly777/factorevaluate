"""Exploratory matched diagnostic. Keep the 5D.1 parent ranking, recycle duplicate edits only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import numpy as np
import pandas as pd
import study_d2 as driver
from audit5d import Lane, decision
from execution_d2 import overlay
from fe_memory.base import check, file_hash, read, seal
from menu56 import OPS
from policy5d import Policy, choose, prior, visible
from report57 import paired


def pick(eng, t, i, lane, recycle):
    f = eng.folds[t]
    n = f["search"]
    pi = Policy()
    first = next(iter(eng.baseline[t]["R"]["stats"]))
    state = int(eng.pack.state.iloc[f["first"]])
    hist = visible(lane.evidence, f["first"])
    memory = {k for row in lane.queue[-3:] for k in row}
    ranking = {}
    for k in dict.fromkeys([first] + [k for row in lane.queue[-3:] for k in row if k.count("/") < 3]):
        eng.get(k)
        quality = np.clip(eng.bank.info(k, n)["objective"], -3, 3)
        score = prior(hist, k, state, pi, i, "root")[0]
        ranking[k] = float((pi.quality * quality + (100 - pi.quality) * score) / 100)
    parents = sorted(ranking, key=ranking.get, reverse=True)
    if len(parents) == 1:
        parents.append(parents[0])
    result = [first]
    skipped = 0
    for parent in parents[:2]:
        used = parent.split("/")[1:] + [
            k.split("/")[-1] for k in result if k.rsplit("/", 1)[0] == parent
        ]
        info = eng.bank.info(parent, n)
        op = choose(info, used, [])
        check(op in OPS)
        if recycle and parent + "/" + op in memory:
            used += [a for a in OPS if parent + "/" + a in memory]
            alt = choose(info, used, [])
            if alt is not None:
                skipped += 1
                op = alt
        result.append(parent + "/" + op)
    check(len(set(result)) == 3)
    return result, skipped, sum(k in memory for k in result[1:])


def main():
    ref = read(driver.DEST / "ref.json")
    locked = {x["period"]: x for x in ref["decisions"] if x["arm"] == "WideFixed"}
    lanes = {k: Lane() for k in ("WideFixed", "Recycle")}
    rows = []
    days = []
    costs = {}
    i = 0
    for sample in ("dev", "test"):
        eng = driver.Engine(sample)
        for t in eng.folds:
            for k, lane in lanes.items():
                items, skipped, repeats = pick(eng, t, i, lane, k == "Recycle")
                r, edits, path, _ = decision(eng, t, i, lane, k, Policy(), "Fixed", items)
                x, alt = overlay(eng, r, costs)
                if k == "WideFixed":
                    check(
                        r["generation"] == locked[t]["generation"]
                        and abs(r["net"] - locked[t]["net"]) < 1e-7
                    )
                r.update(reassigned=skipped, repeats=repeats)
                rows.extend([r, x])
                driver.save_daily(days, eng, t, k, path)
                driver.save_daily(days, eng, t, k + "_X", alt)
            i += 1
        del eng
    check(i == 36)
    d = pd.DataFrame(rows)
    y = pd.DataFrame(days)
    out = driver.OUT / "matched"
    out.mkdir(exist_ok=True, parents=True)
    result = []
    for sample, data in [("all", y), ("dev", y[y.signal < "2026"]), ("late", y[y.signal >= "2026"])]:
        for ext in ("", "_X"):
            a = data[data.arm == "Recycle" + ext].set_index("signal")
            b = data[data.arm == "WideFixed" + ext].set_index("signal")
            result.append(dict(sample=sample, name="Recycle" + ext, net=a.net_bp.sum(), **paired(a, b)))
    table = pd.DataFrame(result)
    for name, v in [("daily", y), ("decisions", d), ("pairs", table)]:
        v.to_csv(out / (name + ".csv"), index=False)
    seal(
        out / "manifest.json",
        {
            p.name: file_hash(p)
            for p in [out / "daily.csv", out / "decisions.csv", out / "pairs.csv", Path(__file__)]
        },
    )
    print(table.round(2).to_string(index=False))
    print(
        d.groupby("arm")[["loss", "reuse_loss", "error", "reuse_error", "reassigned", "repeats"]].sum()
    )


if __name__ == "__main__":
    main()
    check(not guard)
