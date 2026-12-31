"""Offline verification and attribution for the signed four-arm experiment."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from collections import Counter

import numpy as np
import pandas as pd
from bank56 import OUT, PLAN, ROOT
from evolution56 import choose, frontier
from fe_memory.base import check, digest, read, seal
from live56 import jobs, receipts
from protocol import sha
from study55 import source55
from study56 import priority, problem, recall


def verify():
    batch = read(ROOT / "batch.json")
    log = read(ROOT / "selection.json")
    first = read(ROOT / "first.json")
    r = read(OUT / "report.json")
    api, charges = receipts()
    check(batch == log["batch"] == r["batch"])
    check(
        batch["jobs"]
        == sha(jobs())
        == "b0f420ff68eb3993353baa362d5c550eab143fbb960545ab91c6174749f4ec16"
    )
    check(batch["first"] == digest(first) and batch["plan"] == digest(PLAN))
    check(r["selection"] == log["digest"] == digest(log["plans"]))
    check(r["api"] == charges == log["api"])
    packets = {j["task"]: j["packet"] for j in jobs()}
    folds, exp, _ = source55()
    spent = Counter()
    archive = read(ROOT / "experience.json")
    actions = pd.read_csv(OUT / "actions.csv")
    decisions = pd.read_csv(OUT / "decisions.csv")
    check(len(decisions) == 96 and not decisions.duplicated(["arm", "period"]).any())
    for t, f in folds.items():
        entry = first[t]
        n = f["search"]
        check(n == entry["cut"] and n + 1 < f["review"][0][0] and f["cut"] + 1 < f["first"])
        seed = entry["seed"]
        screen = entry["screen"]
        choices = [k for k, x in screen.items() if problem(x) != "healthy"]
        check(seed == min(choices, key=lambda k, screen=screen: (spent[k], -screen[k]["objective"], k)))
        spent[seed] += 1
        check(entry["first"] == seed + "/" + priority(screen[seed])[0])
        fam = exp["seeds"][seed]["family"]
        check(entry["history"][1:] == recall(archive["shared"], seed, fam, n))
        check(entry["history"][0]["cut"] == n)
        l, m = packets[t + ".L"], packets[t + ".LM"]
        check(
            dict(m, history=[]) == l
            and m["history"] == [[h["op"], h["effect"]] for h in entry["history"]]
        )
        check(log["plans"][t] == read(ROOT / "choices" / (t + ".json")))
        for arm, p in log["plans"][t].items():
            mem = arm.endswith("M")
            check(p["read_first_history"] == mem and p["seed"] == seed)
            if arm.startswith("L"):
                task = t + "." + arm
                answer = api[task]
                check(
                    p["armslot"]
                    == (
                        l["options"][answer["decision"]["id"] - 1]
                        if answer["state"] == "valid"
                        else None
                    )
                )
            else:
                check(
                    p["armslot"] == choose(entry["stat"], [l["first"]], entry["history"] if mem else [])
                )
            check(not p["third_memory"] or (mem and all(x["cut"] <= n for x in p["third_memory"])))
            check(p["attempted"] <= 3 and 1 <= len(p["stats"]) <= 3)
            eligible = {k: v for k, v in p["stats"].items() if not v["reject"]}
            check(frontier(eligible) == p["elite"])
            winners = [k for k in p["elite"] if not eligible[k]["audit"]["veto"]]
            check(
                p["best"]
                == max(
                    winners,
                    key=lambda k, eligible=eligible: eligible[k]["audit"]["margin"],
                    default=None,
                )
            )
            for key, v in p["stats"].items():
                ops = key.split("/")[1:]
                check(len(set(ops)) == len(ops) and len(ops) <= 3)
                if "audit" in v:
                    check(len(v["audit"]["series"]) == 120)
                if len(ops) == 3:
                    check(
                        ops[2] == choose(p["stats"][key.rsplit("/", 1)[0]], ops[:2], p["third_memory"])
                    )

    table = pd.read_csv(OUT / "daily.csv")
    daily = {k: x.set_index("signal") for k, x in table.groupby("arm")}
    check(len(daily) == 25 and set(daily) == set(r["metrics"]))
    for k, x in daily.items():
        check(x.index.is_unique and x.index.is_monotonic_increasing and len(x) == 479)
        for field, rate in [("net_bp", 5), ("stress_net_bp", 10)]:
            check(np.allclose(x[field], x.gross_bp - rate * (x.buy + x.sell), atol=1e-8, rtol=0))
        check(abs(x.net_bp.sum() - r["metrics"][k]["cumulative_bp"]) < 1e-7)
    split = {}
    for arm in PLAN["arms"]:
        rows = actions[actions.arm == arm]
        chosen = decisions[decisions.arm == arm]
        stat = r["efficiency"][arm]
        check(len(rows) == stat["trials"] and len(chosen) == 24)
        check(stat["attempts"] == chosen.trial.sum() and stat["used"] == rows.deployed.sum())
        for suffix, ref, field in [("", "Buffer", "delta"), ("_Trend", "BufferTrend", "trend_delta")]:
            key = arm + suffix
            x = daily[key]
            q = daily[ref]
            inc = x.net_bp - q.net_bp
            check(abs(inc.sum() - chosen[field].sum()) < 1e-7)
            split[key] = dict(
                relative=ref,
                gross=float((x.gross_bp - q.gross_bp).sum()),
                savings=float((q.traded - x.traded).sum() * 5),
                net=float(inc.sum()),
                without_best_day=float(inc.sum() - inc.max()),
                without_best_period=float(inc.sum() - chosen[field].max()),
                fold={g: float(y.sum()) for g, y in inc.groupby(x.fold)},
            )

    expo = pd.read_csv(OUT / "exposure.csv")
    for _, r0 in expo.groupby(["arm", "period"]):
        check(np.array_equal(r0.settled, np.maximum(0, np.arange(len(r0)) - 1)))
        check(
            set(r0.weight) <= {0, 0.25, 0.5, 1}
            and (r0.loc[r0.weight.eq(0).cummax(), "weight"] == 0).all()
        )
    pivot = decisions.pivot(index="period", columns="arm", values="second")
    changed = {
        a + "->" + b: int((pivot[a] != pivot[b]).sum())
        for a, b in (("R", "RM"), ("R", "L"), ("L", "LM"), ("RM", "LM"))
    }
    out = dict(
        checked_days=len(table),
        episodes=len(actions),
        changes=changed,
        allocation=dict(spent),
        decomposition=split,
        diagnoses=dict(Counter(x["diagnosis"] for x in first.values())),
        calls=len(api),
    )
    seal(OUT / "verified.json", out)
    print("OK", len(table), len(actions), changed)


if __name__ == "__main__":
    verify()
    check(not guard)
