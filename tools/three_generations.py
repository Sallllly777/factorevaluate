"""Offline entry point for the 4C development study and independent replay."""

import argparse
import json
from pathlib import Path

from offline_guard import install

DAILY = Path("reports/three_generations_daily.csv")
TRIALS = Path("reports/three_generations_actions.csv")
PAGE = Path("reports/three_generations_v1.html")
VERIFIED = Path("reports/three_generations_verified.json")


def actions(report):
    import pandas as pd

    log = []
    for name, fold in report["folds"].items():
        for arm, fit in fold["arms"].items():
            for r in fit["rounds"]:
                for row in r["candidates"]:
                    c = row.get("child", {})
                    a = row.get("action", {})
                    d = row.get("screen", {})
                    trial = (r["trial"] or {}) if row["status"] == "paired" else {}
                    t = trial.get("parent", {})
                    log.append(
                        {
                            "fold": name,
                            "arm": arm,
                            "generation": r["generation"],
                            "role": r["role"],
                            "seat": row["seat"],
                            "parent": row["parent"],
                            "child": c.get("plan_id"),
                            "depth": c.get("depth"),
                            "edit": a.get("layer"),
                            "path": str(a.get("path")),
                            "old": a.get("old"),
                            "new": a.get("new"),
                            "window": c.get("plan", {}).get("window"),
                            "status": row["status"],
                            "error": row.get("error"),
                            "rank": row.get("rank"),
                            "delta_ic": d.get("delta_ic"),
                            "delta_turn": d.get("delta_turn"),
                            "max_corr": row.get("max_corr"),
                            "accepted": trial.get("accepted"),
                            "reasons": ",".join(trial.get("reasons", [])),
                            "parent_gain_bp": t.get("net"),
                            "gross_gain_bp": t.get("gross"),
                            "fee_delta_bp": t.get("cost"),
                            "anchor_gain_bp": trial.get("anchor", {}).get("net"),
                            "submitted": c.get("plan_id") is not None
                            and c["plan_id"] == (fit["node"] or {}).get("plan_id"),
                        }
                    )
    return pd.DataFrame(log)


def page(report, daily, rows):
    trials = rows.loc[rows.status == "paired"]
    obj = {
        "dates": daily.index.strftime("%Y-%m-%d").tolist(),
        "fold": daily.fold.tolist(),
        "trials": json.loads(trials.to_json(orient="records")),
        "curves": {
            k: daily[[k + "_gross_bp", k + "_traded"]].values.tolist()
            for k in report["outcome"]["metrics"]
        },
    }
    return (
        Path("design/three_generations.html")
        .read_text(encoding="utf8")
        .replace("__DATA__", json.dumps(obj, allow_nan=False))
    )


def restore(report):
    from factor_evolution.library.hs300 import read
    from factor_evolution.search.contracts import START
    from factor_evolution.search.generations.materialize import Market, evaluate
    from factor_evolution.search.seeds import seed_source
    from factor_evolution.search.verification import rebuild

    data, _, _ = seed_source()
    market = Market(data)
    count = 0
    for name, fold in report["folds"].items():
        nodes = {
            row["child"]["id"]: row["child"]
            for fit in fold["arms"].values()
            for r in fit["rounds"]
            for row in r["candidates"]
            if "child" in row
        }
        for section, start, stop in (
            ("train", START, fold["cut"]),
            ("test", fold["start"], fold["stop"]),
        ):
            path = Path(report["archive"]) / name / section
            augmented = {**data, "ids": data["ids"].copy(), "scores": data["scores"].copy()}
            for key in fold[section]:
                plan = read(path / key[:20] / "meta.json")["plan"]
                for uid in plan["inputs"] if plan else []:
                    if uid not in augmented["ids"].values():
                        augmented["ids"][uid] = uid
                        augmented["scores"][uid] = evaluate(market, data, nodes[uid], stop)
            daily = rebuild(augmented, path, start, stop, fold[section])
            count += len(daily)
        print("Verified", name, count, flush=True)
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "verify"])
    args = parser.parse_args()
    refused = install()
    from factor_evolution.expression.contracts import digest
    from factor_evolution.expression.research import file_hash
    from factor_evolution.library.hs300 import read, write
    from factor_evolution.search.generations.study import REPORT, run

    verify = args.action == "verify"
    r, df = run(independent=verify)
    rows = actions(r)
    exports = {
        DAILY: df.to_csv(lineterminator="\n").encode("utf8"),
        TRIALS: rows.to_csv(index=False, lineterminator="\n").encode("utf-8-sig"),
        PAGE: page(r, df, rows).encode("utf8"),
    }
    if not verify:
        for path, raw in exports.items():
            path.write_bytes(raw)
    elif any(path.read_bytes() != raw for path, raw in exports.items()):
        raise ValueError("Published file drift")
    r["files"] = {p.name: file_hash(p) for p in exports}
    r["identity"] = digest({k: v for k, v in r.items() if k != "seconds"})
    if verify:
        saved = read(REPORT)
        if {k: v for k, v in saved.items() if k != "seconds"} != {
            k: v for k, v in r.items() if k != "seconds"
        }:
            raise ValueError("Results changed")
        checks = {
            "identity": r["identity"],
            "days": len(df),
            "actions": len(rows),
            "accounts": restore(r),
            "independent_ledger": True,
            "baseline_tolerance": 1e-9,
        }
        write(VERIFIED, checks)
        print(checks)
    else:
        write(REPORT, r)
        print({k: v["net_bp"] for k, v in r["outcome"]["metrics"].items()})
    print("Refused Python audit events:", dict(refused))


if __name__ == "__main__":
    main()
