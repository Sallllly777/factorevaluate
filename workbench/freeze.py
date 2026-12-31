"""Pin module five on the original machine. Never include private ledgers in the export."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "design/module5_freeze_v1.json"
MODULES = [
    "memory",
    "llm",
    "outer",
    "paths",
    "selection",
    "profit",
    "horizon",
    "recovery",
    "discovery",
    "governance",
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def inventory():
    files = list((ROOT / "docs").glob("module5*.md")) + list((ROOT / "design").glob("module5*_v1.json"))
    files += [ROOT / "docs/defense5f.md"]
    for name in MODULES:
        for base in ("modules", "reports", ".local"):
            folder = ROOT / base / (name + "_v1")
            if not folder.is_dir():
                raise ValueError("Local research archive required: " + str(folder))
            files.extend(folder.rglob("*"))
    return {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in sorted(files)
        if p.is_file()
        and p != LOCK
        and not set(p.parts) & {"__pycache__", ".pytest_cache", ".ruff_cache"}
        and p.suffix not in (".pyc", ".log")
    }


def verify(create=False):
    data = inventory()
    for name in ("5e", "5f"):
        for key, val in json.loads((ROOT / f"design/module{name}_freeze_v1.json").read_bytes()).items():
            if data.get(key) != val:
                raise ValueError("Earlier freeze mismatch " + key)
    if create and not LOCK.exists():
        with LOCK.open("x", encoding="utf8", newline="\n") as out:
            json.dump(data, out, indent=2, ensure_ascii=False)
    old = json.loads(LOCK.read_bytes())
    changed = [k for k in set(old) | set(data) if data.get(k) != old.get(k)]
    if changed:
        raise ValueError(f"Module five changed: {changed[:3]}")
    print("Module five verified", len(old), "files", digest(LOCK))


if __name__ == "__main__":
    verify(create=True)
