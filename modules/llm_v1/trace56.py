"""Human-readable lineage and evidence tables. Run after selection is sealed, before or after reporting."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import pandas as pd
from bank56 import OUT, ROOT
from fe_memory.base import check, digest, read
from study55 import source55
from study56 import problem, recall


def run():
    folds, exp, _ = source55()
    first = read(ROOT / "first.json")
    selection = read(ROOT / "selection.json")
    plans = selection["plans"]
    check(digest(plans) == selection["digest"])
    store = read(ROOT / "experience.json")
    periods = {r["search"]: t for t, r in folds.items()}
    dates = []
    links = []
    for t, groups in plans.items():
        f = first[t]
        for arm, z in groups.items():
            seed = z["seed"]
            chain = list(z["stats"])
            for gen, key in enumerate(chain, 1):
                prev, op = key.rsplit("/", 1)
                a = f["screen"][seed] if gen == 1 else z["stats"][prev]
                b = z["stats"][key]
                dates.append(
                    dict(
                        period=t,
                        arm=arm,
                        generation=gen,
                        source=prev,
                        child=key,
                        operation=op,
                        initial_defect=problem(a),
                        remaining_defect=problem(b),
                        repair_bp_day=b["edge"] - a["edge"],
                        risk_change=b["risk"] - a["risk"],
                        turn_change=b["turn"] - a["turn"],
                        eligible=b["admitted"],
                        elite=key in z["elite"],
                        decision="deploy"
                        if key == z["best"]
                        else "reviewed"
                        if "audit" in b
                        else "research",
                    )
                )
                if gen == 1 or not arm.endswith("M"):
                    continue
                evidence = f["history"] if gen == 2 else z["third_memory"]
                if gen == 3:
                    fam = exp["seeds"][seed]["family"]
                    check(evidence[2:] == recall(store["by_arm"][arm], seed, fam, f["cut"]))
                for j, x in enumerate(evidence):
                    check(x["cut"] <= f["cut"])
                    links.append(
                        dict(
                            period=t,
                            arm=arm,
                            generation=gen,
                            position=j + 1,
                            source_period=periods[x["cut"]],
                            source=x["child"],
                            current=x["cut"] == f["cut"],
                            net_change=x["effect"][0],
                            risk_change=x["effect"][1],
                            turn_change=x["effect"][2],
                            positive_fraction=x["effect"][3],
                        )
                    )
    OUT.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(dates)
    frame.to_csv(OUT / "lineage.csv", index=False)
    pd.DataFrame(links).to_csv(OUT / "retrieval.csv", index=False)
    print(len(dates), "steps", len(links), "retrievals")
    print(
        frame.groupby(["arm", "generation"]).agg(
            {"eligible": "sum", "elite": "sum", "operation": "nunique", "repair_bp_day": "mean"}
        )
    )


if __name__ == "__main__":
    run()
    check(not guard)
