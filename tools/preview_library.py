"""Validate a seed import against a frozen archive without mutating a library."""

import argparse
import json
from pathlib import Path

from offline_guard import install

SOURCE = Path("reports/neutral_v1.json")
SEEDS = {
    "A": ("price_reversal", None, ()),
    "B": ("close_location", None, ()),
    "V": ("relative_volume", None, ()),
    "R": ("reversal_location", "mul", ("A", "B")),
    "AV": ("reversal_volume", "mul", ("A", "V")),
    "cap02": ("reversal_volume", "delta_cap", ("AV",)),
}
STAGES = {"raw", "industry", "styles", "joint", "size", "complete", "unrestricted"}


def preview():
    from factor_evolution.expression.compiler import compile_formula
    from factor_evolution.expression.contracts import build_record, digest, metadata
    from factor_evolution.expression.derived import catalog
    from factor_evolution.expression.operators import PROFILES
    from factor_evolution.expression.research import file_hash

    run = json.loads(SOURCE.read_bytes())
    sid = run["snapshot"]
    path = Path(".local/snapshots") / sid / "manifest.json"
    meta = json.loads(path.read_bytes())
    if meta["id"] != sid or run["build"] != build_record():
        raise ValueError("Snapshot or engine mismatch. Review before importing archives.")
    if set(run["formulas"]) != SEEDS.keys() or set(run["metrics"]) != SEEDS.keys():
        raise ValueError("Missing or unknown seed")
    fields = catalog(meta, True)
    factors, components, relations, results = {}, {}, [], []
    aliases = {}
    registry = PROFILES["1.4"]
    for name, (family, op, parents) in SEEDS.items():
        formula = run["formulas"][name]
        plan = compile_formula(formula, fields, registry)
        root = plan.root
        key = root.digest
        if key in factors or compile_formula(root.tree(), fields, registry).root.digest != key:
            raise ValueError("Duplicate or unstable seed")
        aliases[name] = key
        if parents:
            ids = [aliases[p] for p in parents]
            if root.op.name != op or [x.digest for x in root.args if x.value is None] != ids:
                raise ValueError("Inferred relation does not match direct operands")
            relations.append(
                {
                    "parents": ids,
                    "child": key,
                    "op": op,
                    "basis": "reconstructed_from_formula",
                    "chronology_known": False,
                }
            )
        for node in plan.order:
            if node.op:
                components.setdefault(
                    node.digest,
                    {
                        "operator": node.op.key,
                        "inputs": [a.digest for a in node.args],
                        "contract": digest(metadata(node.op)),
                    },
                )
            elif node.field:
                components.setdefault(node.digest, {"field": node.field})
            else:
                components.setdefault(node.digest, {"value": node.value})
        factors[key] = {
            "alias": name,
            "family": family,
            "formula": formula,
            "tree": root.tree(),
            "fields": plan.fields,
            "dimension": list(root.dimension),
            "history": root.history,
            "requires_full_history": plan.stateful,
        }
        if set(run["metrics"][name]) != STAGES:
            raise ValueError("Incomplete archive")
        for stage in sorted(STAGES):
            values = run["metrics"][name][stage]
            mask = stage if stage in ("unrestricted", "complete") else "matched"
            results.append(
                {
                    "formula_id": key,
                    "stage": stage,
                    "mask": mask,
                    "transform": run["stages"].get(stage, "s"),
                    "source_pointer": f"/metrics/{name}/{stage}",
                    "metrics_digest": digest(values),
                }
            )
    return {
        "format": "seed-preview@1",
        "purpose": "development_only",
        "profile": "1.4",
        "source": str(SOURCE.as_posix()),
        "source_sha256": file_hash(SOURCE),
        "snapshot": sid,
        "calendar": [run["first"], run["last"], run["days"]],
        "aliases": aliases,
        "factors": factors,
        "nodes": components,
        "relations": relations,
        "evaluations": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    install()
    report = preview()
    with args.output.open("x", encoding="utf8", newline="\n") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    print({k: len(report[k]) for k in ["factors", "nodes", "relations", "evaluations"]})


if __name__ == "__main__":
    main()
