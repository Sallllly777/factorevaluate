"""Append-only operator contracts. Run in the locked Python environment."""

import argparse
import json
from pathlib import Path

from factor_evolution.expression.contracts import fingerprint, metadata
from factor_evolution.expression.operators import DEFAULT

LOCK = Path(__file__).resolve().parents[1] / "contracts" / "operators.lock.json"


META = LOCK.with_name("operators.meta.lock.json")


def meta_contracts():
    return {f"{name}@{v}": metadata(op) for (name, v), op in sorted(DEFAULT.entries.items())}


def contracts():
    return {
        f"{name}@{v}": {
            "inputs": list(op.inputs),
            "native": op.native,
            **{
                key: fingerprint(getattr(op, key))
                for key in ("function", "history", "dimension", "diagnostics")
            },
        }
        for (name, v), op in sorted(DEFAULT.entries.items())
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    updates = {}
    for path, current in [(LOCK, contracts()), (META, meta_contracts())]:
        old = json.loads(path.read_bytes()) if path.exists() else {}
        changed = [k for k, v in old.items() if current.get(k) != v]
        if changed:
            raise SystemExit(f"Released semantics removed or edited in {path.name}: {changed}")
        new = sorted(current.keys() - old.keys())
        if new:
            if not args.append:
                raise SystemExit(f"Unreviewed {path.name}: {new}")
            updates[path] = {**old, **{k: current[k] for k in new}}
        print(f"{path.name}: {len(current)} operators. Added {new}")
    for path, items in updates.items():
        path.write_text(json.dumps(items, indent=2, sort_keys=True) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
