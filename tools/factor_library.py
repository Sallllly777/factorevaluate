"""Offline CLI for the versioned local factor library. Run from the project root."""

import argparse
import json
from pathlib import Path

from offline_guard import install


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path(".local/library/factors.sqlite3"))
    p.add_argument(
        "--task", type=Path, help="Explicit TaskSpec JSON. Default is the development archive."
    )
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("import-seed")
    commands.add_parser("audit")
    b4 = commands.add_parser("batch4", help="Time-isolated research records").add_subparsers(
        dest="operation", required=True
    )
    for command in ("import", "inventory", "verify", "origins"):
        b4.add_parser(command)
    for command in ("export", "neighbours", "lineage", "pair"):
        sub = b4.add_parser(command)
        sub.add_argument("--as-of", required=True, help="ISO timestamp with UTC offset")
        if command == "export":
            sub.add_argument("--kind")
            sub.add_argument("--ref")
            sub.add_argument("--family")
            sub.add_argument("--category")
            sub.add_argument("--fee", type=float)
        else:
            sub.add_argument("ref")
    batch = commands.add_parser("batch3", help="Dedicated historical HS300 study database")
    runs = batch.add_subparsers(dest="mode", required=True)
    for mode in ("run", "screen", "compare", "export", "verify"):
        runs.add_parser(mode)
    runs.add_parser("contrast").add_argument("ref", choices=["E1", "E2", "E3"])
    runs.add_parser("cohort").add_argument("fold", choices=["24H1", "24H2", "25"])
    near = runs.add_parser("neighbours")
    near.add_argument("ref")
    near.add_argument("--fold", choices=["24H1", "24H2", "25"])
    commands.add_parser("import-results").add_argument("file", type=Path)
    commands.add_parser("snapshot")
    commands.add_parser("parts").add_argument("--kind", choices=["atom", "signal", "template"])
    sub = commands.add_parser("instantiate")
    sub.add_argument("name")
    sub.add_argument("--bindings", type=Path)
    sub.add_argument("--version", type=int, default=1)
    commands.add_parser("uses").add_argument("name")
    commands.add_parser("task")
    commands.add_parser("list").add_argument("--family")
    commands.add_parser("register").add_argument("request", type=Path)
    for name in ("show", "history", "lineage", "components", "results", "assemble"):
        sub = commands.add_parser(name)
        sub.add_argument("ref")
        if name == "assemble":
            sub.add_argument("--edits", type=Path)
    return p


def dispatch(lib, args):
    from factor_evolution.library import import_results, import_seed

    match args.action:
        case "import-seed":
            return {"imported": import_seed(lib), **lib.audit()}
        case "import-results":
            return {"imported": import_results(lib, args.file), **lib.audit()}
        case "snapshot":
            return {
                **lib.audit(),
                "parts": lib.parts(),
                "factors": [
                    {
                        **entry,
                        "definition": lib.get(entry["alias"]),
                        "parents": lib.related(entry["alias"]),
                        "children": lib.related(entry["alias"], direction="children"),
                        "evaluations": lib.evaluations(entry["alias"]),
                    }
                    for entry in lib.list()
                ],
            }
        case "parts":
            return lib.parts(args.kind)
        case "uses":
            return lib.uses(args.name)
        case "instantiate":
            bindings = (
                json.loads(args.bindings.read_text(encoding="utf-8-sig")) if args.bindings else {}
            )
            plan = lib.instantiate(args.name, bindings, args.version)
            return {"formula_id": plan.root.digest, "tree": plan.root.tree()}
        case "list":
            return lib.list(args.family)
        case "task":
            from dataclasses import asdict

            return {"task_id": lib.task_id, "spec": asdict(lib.task)}
        case "register":
            return lib.register(**json.loads(args.request.read_text(encoding="utf-8-sig")))
        case "show":
            return lib.get(args.ref)
        case "history":
            return lib.history(args.ref)
        case "lineage":
            return {
                "factor": args.ref,
                "parents": lib.related(args.ref),
                "children": lib.related(args.ref, direction="children"),
                "ancestors": lib.related(args.ref, recursive=True),
                "descendants": lib.related(args.ref, direction="children", recursive=True),
                "direct_events": [
                    {"event": e["id"], "origin": e["request"]["origin"], "status": e["outcome"]}
                    for e in lib.history(args.ref)
                ],
            }
        case "components":
            return lib.components(args.ref)
        case "results":
            return lib.evaluations(args.ref)
        case "assemble":
            edits = json.loads(args.edits.read_text(encoding="utf-8-sig")) if args.edits else []
            plan = lib.assemble(args.ref, edits)
            return {"formula_id": plan.root.digest, "tree": plan.root.tree()}
        case "audit":
            return lib.audit()
        case _:
            raise ValueError("Unknown command")


def main():
    args = parser().parse_args()
    install()
    if args.action == "batch4":
        from factor_evolution.library.batch4 import dispatch as dispatch_research

        if args.task or args.db != Path(".local/library/factors.sqlite3"):
            raise SystemExit("batch4 uses a separate research database")
        print(json.dumps(dispatch_research(args), ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.action == "batch3":
        from factor_evolution.library.batch3 import fetch, publish

        if args.task or args.db != Path(".local/library/factors.sqlite3"):
            raise SystemExit("batch3 uses the dedicated study database and frozen task")
        result = (
            publish()
            if args.mode == "run"
            else fetch(args.mode, getattr(args, "ref", None), getattr(args, "fold", None))
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    from factor_evolution.library import Library, TaskSpec, seed_task

    task = (
        TaskSpec(**json.loads(args.task.read_text(encoding="utf-8-sig"))) if args.task else seed_task()
    )
    if not args.db.exists() and args.action not in ("import-seed", "register", "task"):
        raise SystemExit("No database. Run import-seed or register first.")
    with Library(args.db, task) as lib:
        result = dispatch(lib, args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if isinstance(result, dict) and result.get("outcome") == "rejected":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
