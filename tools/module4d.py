"""Run, resume or independently rebuild 4D. No remote model or network."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from offline_guard import install

PREFIX = Path("reports/fourth_v1")
RESULT = PREFIX.with_suffix(".json")
CHECK = PREFIX.with_name("fourth_verification.json")


def tables(r, df):
    import pandas as pd

    rows = []
    for fold, f in r["folds"].items():
        for arm, fit in f["arms"].items():
            for turn in fit["rounds"]:
                for row in turn["rows"]:
                    p = row["proposal"]
                    d = row["screen"]
                    t = (turn["trial"] or {}) if turn["seat"] == row["seat"] else {}
                    child = row.get("child", {})
                    rows.append(
                        {
                            "fold": fold,
                            "valuation": f["valuation"],
                            "arm": arm,
                            "g": turn["g"],
                            "seat": row["seat"],
                            "action": p["action"],
                            "parameter": p["parameter"],
                            "rank": row.get("rank"),
                            "status": t.get("outcome", row["status"]),
                            "reasons": ",".join(t.get("reasons", [])) or d.get("reason"),
                            "parent": p["parent"],
                            "plan": child.get("plan_id"),
                            "submitted": bool(child and child == fit["winner"]),
                            "references": ",".join(p["evidence"]),
                            "prior_failures": row.get("prior_rejections"),
                            "delta_ic": d.get("delta_ic"),
                            "risky": d.get("risky"),
                            "target_traded": d.get("turn"),
                            "parent_gain": t.get("parent", {}).get("net"),
                            "anchor_gain": t.get("anchor", {}).get("net"),
                            "fee_delta": t.get("parent", {}).get("cost"),
                            "allocation_id": row["allocation"],
                            "decision": turn.get("decision") if t else None,
                            "hypothesis": p["hypothesis"],
                        }
                    )
    with closing(sqlite3.connect(Path(r["archive"]) / "evidence.sqlite3")) as db:
        evidence = [
            dict(id=uid, recorded_at=when, **json.loads(spec))
            for uid, when, spec in db.execute("SELECT id,inserted,spec FROM records ORDER BY rowid")
        ]
        journal = [
            dict(scope=s, key=k, attempt=a, status=state, observed_at=stamp, **json.loads(spec))
            for s, k, a, state, stamp, spec in db.execute(
                "SELECT scope,request,attempt,state,occurred,detail FROM journal ORDER BY seq"
            )
        ]
    if any(row["status"] in ("invalid", "expired", "failed") for row in rows):
        print("Some opportunities were unusable. Inspect the ledger.")
    budget = []
    for name, f in r["folds"].items():
        for arm, v in f["arms"].items():
            status = v["budget"]
            budget.append(
                dict(
                    fold=name,
                    arm=arm,
                    **status["charged"],
                    failed=status["failed"],
                    cache_hits=status["cache_hits"],
                    execution_accounts=2,
                    buffer=f["costs"][arm]["band"],
                    chosen=(v["winner"] or {}).get("alias", "fixed"),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(budget), evidence, journal


def html(r, df, actions):
    packet = {
        "dates": df.index.strftime("%Y-%m-%d").tolist(),
        "fold": df.fold.tolist(),
        "decisions": json.loads(
            actions.loc[actions.arm.eq("full") & actions.status.isin(["accepted", "rejected"])].to_json(
                orient="records"
            )
        ),
        "curves": {
            k: df[[k + "_gross_bp", k + "_traded"]].values.tolist() for k in r["totals"]["metrics"]
        },
    }
    return (
        Path("design/fourth.html")
        .read_text(encoding="utf8")
        .replace("__DATA__", json.dumps(packet, allow_nan=False))
    )


def export(r, df, verify):
    from factor_evolution.expression.contracts import digest
    from factor_evolution.expression.research import file_hash
    from factor_evolution.library.hs300 import read, write

    actions, budget, ev, journal = tables(r, df)
    blob = {
        "fourth_daily.csv": df.to_csv(lineterminator="\n"),
        "fourth_actions.csv": actions.to_csv(index=False, lineterminator="\n"),
        "fourth_budget.csv": budget.to_csv(index=False, lineterminator="\n"),
        "fourth_v1.html": html(r, df, actions),
    }
    for name, rows in [("fourth_evidence", ev), ("fourth_journal", journal)]:
        blob[name + ".jsonl"] = "".join(
            json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n" for v in rows
        )
    hashes = {}
    for name, text in blob.items():
        path = PREFIX.with_name(name)
        data = text.encode("utf-8-sig" if name.endswith(".csv") else "utf8")
        if verify:
            if path.read_bytes() != data:
                raise ValueError("Export differs: " + name)
        else:
            path.write_bytes(data)
        hashes[name] = file_hash(path)
    bundle = dict(**r, files=hashes, identity=digest([r, hashes]))
    if verify:
        if digest(read(RESULT)) != digest(bundle):
            raise ValueError("Summary changed")
        checks = {
            "identity": bundle["identity"],
            "study": r["study"],
            "days": len(df),
            "rebuilt_accounts": r["accounts"],
            "expressions": len(actions),
            "pairs": int(actions.status.isin(["accepted", "rejected"]).sum()),
            "records": len(ev),
            "journal": len(journal),
            "control_tolerance": 1e-9,
            "replayed": True,
        }
        write(CHECK, checks)
        print(checks)
    else:
        write(RESULT, bundle)
        # Physical time is not part of deterministic evidence. Keep the original measurement.
        with closing(sqlite3.connect(Path(r["archive"]) / "evidence.sqlite3")) as db:
            rows = db.execute("SELECT * FROM runtime ORDER BY rowid").fetchall()
        import pandas as pd

        runtime = PREFIX.with_name("fourth_runtime.csv")
        if (
            not runtime.exists()
            or runtime.read_text(encoding="utf8").splitlines()[1].split(",")[0] != r["study"]
        ):
            times = pd.DataFrame(rows, columns=["scope", "key", "ended_utc", "wall_seconds", "state"])
            times.insert(0, "study", r["study"])
            times.to_csv(runtime, index=False)
    print({k: round(m["net_bp"], 5) for k, m in r["totals"]["metrics"].items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "verify", "recovery"))
    args = parser.parse_args()
    rejected = install()
    from fourth.evidence import Fault, Interrupted
    from fourth.study import run

    if args.action == "recovery":
        for stage in ("reserved", "pair", "frozen"):
            try:
                run(fault=Fault(stage))
            except Interrupted as exc:
                print("Paused after", exc, flush=True)
            else:
                print("Already committed", stage, flush=True)
    verify = args.action == "verify"
    result, df = run(verify=verify)
    export(result, df, verify)
    print("Refused Python audit events", dict(rejected))


if __name__ == "__main__":
    main()
