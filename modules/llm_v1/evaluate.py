"""Unseal only after all arms are fixed. Score all eligible alternatives for opportunity cost."""

import numpy as np
import pandas as pd
from fe_memory.audit import deploy, paired, summary
from fe_memory.base import check, digest, inputs, read, seal, workdb
from policy import select
from prefix import OUT, version
from reviews import baseline, home


def curves(data, fold, name, root, db, verify):
    plans = {key: {"winner": node} for key, node in fold["nodes"].items()}
    replay = dict(fold, plans={"test": plans, "pool": {"R0": {"winner": None, "rounds": []}}})
    result, files = deploy(data, replay, name, root, db, verify, set())
    return {
        p: {i: result[("test_" + i if i else "prior") + "_" + p] for i in [None, *plans]}
        for p in ("dynamic", "common")
    }, files


def parity(legacy, arm, p, x):
    k = {"B0": "prior", "R0": "loop_R0", "R1": "loop_R1"}[arm] + "_" + p
    other = legacy.loc[legacy.strategy == k]
    check(list(other.signal) == list(x.index.strftime("%Y-%m-%d")))
    check(list(other.account) == list(x.account), "Account mismatch")
    for col in ["net_bp", "gross_bp", "stress_net_bp", "after_public_bp", "traded"]:
        check(np.allclose(x[col], other[col], atol=1e-10, rtol=0), "5B drift: " + col)


def main(verify=False):
    baseline()
    decisions = read(home() / "decisions.json")
    check(
        digest(decisions) == "62b3eebb2592d529d91ffd6cdcc46fc89952af6226a7a6a87898ca78b72def6a",
        "Selection seal drift",
    )
    data, src, cal = inputs()
    root = home() / version("evaluate.py")
    db = workdb(root)
    legacy = pd.read_csv("reports/memory_v1/daily.csv")
    output = dict(
        decisions=digest(decisions),
        snapshot=src["snapshot"],
        run=str(root),
        live_requests=0,
        results={},
    )
    daily = []
    opportunities = []
    review = []
    accounts = {}
    for mode, folds in decisions.items():
        combined = {}
        for name, f in folds.items():
            check(tuple(f[k] for k in ("cut", "first", "stop")) == cal[name])
            for arm in ("B0", "R1", "R2a", "R2b"):
                check(select(f["rows"], arm) == f["choices"][arm])
            paths, accounts[mode + name] = curves(data, f, name, root / mode, db, verify)
            for r in f["rows"]:
                for j, b in enumerate(r["blocks"]):
                    review.append(
                        dict(
                            mode=mode,
                            fold=name,
                            id=r["id"],
                            seat=r["seat"],
                            signs=r["signs"],
                            conflict=r["conflict"],
                            block=j + 1,
                            **b,
                            loo=r["stable"]["loo"][j],
                            reasons=r["stable"]["reasons"],
                        )
                    )
            for p, t in paths.items():
                gains = {k: float((v.net_bp - t[None].net_bp).mean()) for k, v in t.items()}
                for k, v in t.items():
                    opportunities.append(
                        dict(
                            mode=mode,
                            fold=name,
                            sizing=p,
                            plan=k,
                            seat=f["nodes"][k]["alias"] if k else "prior",
                            gain_bp=gains[k],
                            net_bp=v.net_bp.mean(),
                            chosen="|".join(a for a, b in f["choices"].items() if b == k),
                            eligible_R1=any(r["id"] == k for r in f["rows"]),
                        )
                    )
                for arm, k in f["choices"].items():
                    x = t[k]
                    positive = [r["id"] for r in f["rows"] if gains[r["id"]] > 1e-10]
                    item = combined.setdefault((p, arm), dict(paths=[], decisions=[]))
                    item["paths"].append(x)
                    item["decisions"].append(
                        dict(
                            fold=name,
                            days=len(x),
                            seat=f["nodes"][k]["alias"] if k else "prior",
                            replace=k is not None,
                            gain=gains[k],
                            wrong=gains[k] < -1e-10,
                            good=gains[k] > 1e-10,
                            missed_keep=k is None and bool(positive),
                            positive_candidates=len(positive),
                        )
                    )
        for (p, arm), item in combined.items():
            x = pd.concat(item["paths"])
            check(x.index.is_unique and x.index.is_monotonic_increasing and len(x) == 479)
            if mode == "locked" and arm in ("B0", "R0", "R1"):
                parity(legacy, arm, p, x)
            rec = item["decisions"]
            vs = {a: paired(pd.concat(combined[p, a]["paths"]), x) for a in ("B0", "R1")}
            result = dict(
                folds=rec,
                **{
                    k: sum(int(r[k]) for r in rec)
                    for k in ("replace", "wrong", "good", "positive_candidates", "missed_keep")
                },
                metrics=summary(x),
                vs=vs,
            )
            output["results"].setdefault(mode, {}).setdefault(p, {})[arm] = result
            daily.append(x.assign(mode=mode, sizing=p, strategy=arm))
            if p == "dynamic":
                print(
                    mode,
                    arm,
                    [r["seat"] for r in rec],
                    result["wrong"],
                    result["good"],
                    x.net_bp.mean(),
                    vs["R1"]["ci95"],
                )
    check(db.execute("pragma integrity_check").fetchone()[0] == "ok")
    db.close()
    seal(root / "accounts.json", accounts)
    seal(root / "results.json", output)
    OUT.mkdir(exist_ok=True, parents=True)
    for file, table in [
        ("daily", pd.concat(daily).rename_axis("signal").reset_index()),
        ("opportunities", pd.DataFrame(opportunities)),
        ("review", pd.DataFrame(review)),
    ]:
        data_bytes = table.to_csv(index=False, lineterminator="\n").encode()
        path = OUT / (file + ".csv")
        if verify:
            check(path.read_bytes() == data_bytes)
        else:
            path.write_bytes(data_bytes)
    seal(OUT / "results.json", output)
    print("Verified 5B prior and loop R0/R1 daily parity in both sizing modes.", OUT, digest(output))
