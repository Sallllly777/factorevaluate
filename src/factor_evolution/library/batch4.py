"""Fourth-batch archive adapter and point-in-time research queries, no market experiments."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ..expression.contracts import digest
from .batch3 import DB, REPORT, fetch
from .hs300 import read, write
from .portfolios import plan_id, recipe
from .records import Records, stamp, utc

ROOT = Path(".local/library")
STORE = ROOT / "research.sqlite3"
SUMMARY = Path("reports/m4_inventory.json")


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def inventory():
    report = read(REPORT)
    with closing(readonly(ROOT / "factors.sqlite3")) as old, closing(readonly(DB)) as db:
        seed = dict(old.execute("SELECT alias,factor FROM registrations"))
        entries = db.execute(
            "SELECT alias,factor,family FROM registrations WHERE task=? ORDER BY alias",
            (report["task_id"],),
        ).fetchall()
        active = {k: f for k, f, _ in entries}
        if not seed.items() <= active.items():
            raise ValueError("Seed identity mismatch")
        overlap = set(active.values()) & set(seed.values())
        parents = {k: [] for k in active}
        for c, p in db.execute(
            "SELECT child,parent FROM edges WHERE task=? ORDER BY event,slot", (report["task_id"],)
        ):
            names = {v: k for k, v in active.items()}
            parents[names[c]].append(names[p])
        return {
            "task": report["task_id"],
            "study": report["study_id"],
            "seed": len(seed),
            "overlap": len(overlap),
            "registered": len(entries),
            "unique": len(set(active.values())),
            "families": len({f for _, _, f in entries}),
            "root_count": sum(not x for x in parents.values()),
            "seats": len(report["decisions"]["24H1"]["S0"]["members"]),
            "accepted": len(report["admissions"]),
            "parents": parents,
            "catalog": active,
            "family": {k: v for k, _, v in entries},
        }


def archive():
    # Only this audit adapter sees raw historical results. Not exposed to an agent.
    fetch("verify")
    bundle = fetch("export")
    inv = inventory()
    study = inv["study"]
    rep = read(REPORT)
    manifest = bundle["manifest"]
    if manifest["task"] != inv["task"]:
        raise ValueError("Task mismatch")
    with closing(readonly(DB)) as db:
        observed = db.execute("SELECT observed_at FROM studies WHERE id=?", (study,)).fetchone()[0]
    with Records(STORE, study) as records:
        # First local publication is independent of the market-data cutoff and the
        # simulated training date. Archival observations are never backdated.
        prior = records.db.execute(
            "SELECT spec FROM records WHERE task=? ORDER BY rowid LIMIT 1", (study,)
        ).fetchone()
        now = json.loads(prior[0])["times"]["published"] if prior else stamp(utc())
        times = {
            "disclosed": "2025-12-31T23:59:59+08:00",
            "valued": "2025-12-31T23:59:59+08:00",
            "observed": observed,
            "published": now,
        }
        items = []
        ids = inv["catalog"]
        index = {}

        def add(kind, key, refs, body, parents=()):
            body = {
                **body,
                "refs": list(refs),
                "families": sorted({inv["family"][k] for k in refs}),
                "cost_bp": rep["fee_bp"],
                "study": study,
            }
            item = {
                "key": key,
                "kind": kind,
                "body": body,
                "times": {k: stamp(v) for k, v in times.items()},
                "parents": parents,
                "category": "fact",
                "source": "local",
                "sealed": False,
                "inferred": False,
                "supersedes": None,
            }
            items.append(item)
            return digest(["record@1", study, item])

        for k in sorted(ids, key=lambda x: (bool(inv["parents"][x]), x == "cap02")):
            candidate = bundle["candidates"][k]
            if candidate["id"] != ids[k]:
                raise ValueError("Alias drift")
            index[k] = add(
                "formula", "formula/" + k, [k], candidate, [index[p] for p in inv["parents"][k]]
            )
            add(
                "result",
                "raw/" + k,
                [k],
                {
                    "metrics": rep["standalone"][k],
                    "coverage": bundle["coverage"][k],
                    "annual": bundle["annual"][k],
                    "mask": manifest["mask"],
                },
                [index[k]],
            )
        for name, obj in bundle["neighbours"].items():
            pair = name.split("|")
            add(
                "neighbour",
                "neighbour/" + name,
                pair,
                {"metrics": obj, "mask": manifest["mask"]},
                [index[k] for k in pair],
            )
        recipes = {}

        def compose(refs, op="mix", window=1, w=0.2):
            plan = recipe([ids[k] for k in refs], op, window, w)
            fid = plan_id(plan)
            if fid not in recipes:
                recipes[fid] = add(
                    "recipe", "recipe/" + fid, refs, {"id": fid, "plan": plan}, [index[k] for k in refs]
                )
            return recipes[fid]

        def artifact(prefix):
            files = {k: v for k, v in manifest["outputs"].items() if Path(k).parent == Path(prefix)}
            if not files:
                raise ValueError("No pinned artifact: " + prefix)
            return {"root": manifest["root"], "files": files}

        for tag, outcome in bundle["experiments"].items():
            refs = [outcome["parent"], outcome["component"]]
            oid = compose(refs, "center" if outcome["center"] else "mix", w=outcome["weight"])
            add(
                "pair",
                tag,
                refs,
                {
                    "metrics": outcome,
                    "mask": manifest["mask"],
                    "recipe": oid,
                    "artifacts": artifact(tag),
                    "cost_model": "fixed_side_open@1",
                },
                [index[refs[0]], oid],
            )
        for fold, plans in bundle["race"].items():
            choices = bundle["cohorts"][fold]
            for arm, row in plans.items():
                path = fold + "/" + arm
                members = row["members"]
                basket = compose(members, "basket")
                cohort = add(
                    "cohort",
                    "cohort/" + path,
                    members,
                    {
                        "fold": fold,
                        "arm": arm,
                        "valuation_cutoff": choices["valuation"],
                        "members": members,
                        "selection": choices["policies"][arm],
                        "basket": basket,
                        "basket_metrics": row["basket"],
                        "artifacts": artifact("race/" + path + "/basket"),
                    },
                    [basket],
                )
                trials = {(x["parent"], x["window"]): x["net"] for x in row["trials"]}
                selected = index["cap02"]
                for delta, k, n in row["ranked"]:
                    oid = compose(["cap02", k], window=n)
                    trial = trials.get((k, n))
                    best = row["winner"]
                    won = best is not None and (k, n) == (best["parent"], best["window"])
                    if won:
                        selected = oid
                    reason = (
                        "best_positive_net"
                        if won
                        else (
                            "tested_not_selected"
                            if trial is not None
                            else "identity"
                            if (k, n) == ("cap02", 1)
                            else "not_shortlisted"
                        )
                    )
                    add(
                        "lineage",
                        f"proposal/{path}/{k}/{n}",
                        ["cap02", k],
                        {
                            "recipe": oid,
                            "delta_ic": delta,
                            "training_net": trial,
                            "reason": reason,
                            "fold": fold,
                            "arm": arm,
                            "mask": manifest["mask"],
                        },
                        [cohort, oid],
                    )
                add(
                    "decision",
                    "decision/" + path,
                    members,
                    {
                        "fold": fold,
                        "arm": arm,
                        "selected": selected,
                        "winner": row["winner"],
                        "reason": "best_positive_net" if row["winner"] else "keep_incumbent",
                        "metrics": row["selected"],
                        "artifacts": artifact("race/" + path + "/selected"),
                        "mask": manifest["mask"],
                    },
                    [cohort, selected],
                )
        # Sensitivity runs share recipes, but their decisions are distinct evidence.
        for seed, picks in bundle["random_picks"].items():
            for fold, pick in zip(("24H1", "24H2", "25"), picks, strict=True):
                members = bundle["cohorts"][fold]["seeds"][seed]
                basket = compose(members, "basket")
                selected = (
                    compose(["cap02", pick["parent"]], window=pick["window"])
                    if pick
                    else index["cap02"]
                )
                add(
                    "decision",
                    f"sensitivity/{fold}/{seed}",
                    members,
                    {
                        "fold": fold,
                        "seed": seed,
                        "selected": selected,
                        "winner": pick,
                        "basket": basket,
                    },
                    [basket, selected],
                )
        keys = records.ingest(items)
        view = records.view(stamp(utc()))
        if len(keys) != len(set(keys)) or len(keys) != len(view):
            raise ValueError("Incomplete migration")
        result = {
            **inv,
            "as_of": max(r["inserted"] for r in view),
            "recipes": len(recipes),
            "archive_records": len(keys),
            "historical_visible": len(records.view("2025-12-31T23:59:59+08:00")),
            "records_hash": digest(keys),
            "archive_database": str(STORE),
        }
        write(SUMMARY, result)
        return result


def query(as_of, *, mode="export", ref=None, kind=None, category=None, family=None, fee_bp=None):
    if not STORE.exists():
        raise ValueError("Run batch4 import first")
    with Records(STORE, read(SUMMARY)["study"]) as lib:
        if mode == "lineage":
            return lib.lineage(as_of, ref)
        if mode == "neighbours":
            kind = "neighbour"
        if mode == "pair":
            kind = "pair"
        rows = lib.view(
            as_of,
            kind=kind,
            ref=ref if mode != "pair" else None,
            category=category,
            family=family,
            fee_bp=fee_bp,
        )
        if mode == "pair":
            rows = [r for r in rows if r["key"] == ref]
        if mode == "neighbours":
            rows.sort(key=lambda r: r["body"]["metrics"]["abs"] or 0, reverse=True)
        return rows


def verify():
    """Audit existing signal artifacts and reproduce the archived targets, without trading replays."""
    import numpy as np
    import pandas as pd

    from ..evaluation.scores import quintile_target
    from .hs300 import HERE, fixture
    from .portfolios import plan_id, render

    summary = read(SUMMARY)
    if inventory()["study"] != summary["study"]:
        raise ValueError("No matching study")
    fetch("verify")
    manifest = fetch("export")["manifest"]
    if not (HERE / "signals" / manifest["signals"] / "index.json").exists():
        raise ValueError("Required signal archive missing")
    data = fixture()
    mask = data["mask"]
    scores = {data["ids"][k]: v for k, v in data["scores"].items()}
    with Records(STORE, summary["study"]) as records:
        view = records.view(summary["as_of"])
        if digest([r["id"] for r in view]) != summary["records_hash"]:
            raise ValueError("Evidence integrity error")
        if records.view("2025-12-31T23:59:59+08:00"):
            raise ValueError("Backdated results")
    index = {r["id"]: r for r in view}
    checked = 0
    for r in view:
        body = r["body"]
        if r["kind"] == "recipe" and plan_id(body["plan"]) != body["id"]:
            raise ValueError("Changed recipe")
        if "artifacts" not in body:
            continue
        oid = body.get("basket") or body.get("selected") or body.get("recipe")
        item = index[oid]["body"]
        x = render(item["plan"], scores, mask) if "plan" in item else scores[item["id"]]
        target = quintile_target(x, x.notna())
        files = body["artifacts"]
        path = next(Path(files["root"]) / k for k in files["files"] if Path(k).name == "target.parquet")
        saved = pd.read_parquet(path)
        if not saved.columns.equals(target.columns) or not np.array_equal(
            target.loc[saved.index].to_numpy(), saved.to_numpy()
        ):
            raise ValueError("Target reconstruction failed: " + r["key"])
        checked += 1
    return {"targets": checked, "recipes": summary["recipes"], "records": len(view), "backdated": 0}


def origins():
    inv = inventory()
    mapping = read(Path("design/m4_formula_sources.json"))
    formulas = read(Path("design/m3_candidates.json"))
    rows = mapping["rows"]
    if (
        inv["study"] != mapping["study"]
        or len(rows) != inv["unique"]
        or {r["name"]: r["id"] for r in rows} != inv["catalog"]
        or any(
            r["formula"] != formulas[r["name"]] or r["parents"] != inv["parents"][r["name"]]
            for r in rows
        )
    ):
        raise ValueError("Source map must be reviewed against this study")
    return mapping


def dispatch(args):
    if args.operation == "origins":
        return origins()
    if args.operation == "import":
        return archive()
    if args.operation == "inventory":
        return inventory()
    if args.operation == "verify":
        return verify()
    return query(
        args.as_of,
        mode=args.operation,
        ref=getattr(args, "ref", None),
        kind=getattr(args, "kind", None),
        family=getattr(args, "family", None),
        category=getattr(args, "category", None),
        fee_bp=getattr(args, "fee", None),
    )
