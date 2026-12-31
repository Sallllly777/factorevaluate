"""Freeze 5E files including source, archive and local run inputs."""

import hashlib
import json
from pathlib import Path

LOCK = Path("design/module5e_freeze_v1.json")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze():
    paths = [Path("docs/module5e.md")]
    for s in [
        "reports/recovery_v1",
        "modules/recovery_v1",
        ".local/recovery_v1",
        ".local/recovery_v1/matched",
    ]:
        paths.extend(p for p in Path(s).iterdir() if p.is_file())
    current = {p.as_posix(): sha(p) for p in sorted(paths)}
    if not LOCK.exists():
        with LOCK.open("x") as f:
            json.dump(current, f, indent=2)
    if current != json.loads(LOCK.read_bytes()):
        raise ValueError("5E changed")
    print("5E frozen", len(current), sha(LOCK))


if __name__ == "__main__":
    freeze()
