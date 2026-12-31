"""Keep long Windows paths readable without OS changes or truncating content identities."""
import os
from pathlib import Path


def _units(path: Path) -> int:
    return len(str(path.absolute()).encode("utf-16-le")) // 2


def disk_name(key: str, parents: tuple[Path, ...], *, child: str = "", suffix: str = "") -> str:
    """Choose a component that fits in both staging and final directories."""
    if os.name != "nt":
        return key + suffix
    for candidate in (key, "s-" + key[:32]):
        name = candidate + suffix
        if all(_units(parent / name / child) < 260 for parent in parents):
            return name
    raise ValueError(f"Storage path too long even for compact names: {parents[-1]}")
