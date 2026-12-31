"""Recompute without replacing any published ledgers or triggering network calls."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

guard = install()
from datetime import datetime

import report57
from fe_memory.base import check, read
from market57 import OUT, ROOT
from study57 import run

if __name__ == "__main__":
    sample = sys.argv[1]
    check(sample in ("dev", "test"))
    report57.OUT = ROOT / "reproductions" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run(sample)
    prior = read(OUT / sample / "manifest.json")
    new = read(report57.OUT / sample / "manifest.json")
    check(prior["files"] == new["files"] and prior["folds"] == new["folds"])
    check(not guard)
    print("All seven published files match", sample)
