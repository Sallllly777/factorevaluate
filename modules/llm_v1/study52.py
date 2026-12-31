"""Offline phases of the preregistered 5C.2 comparison."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
    stage = sys.argv[1]
    if stage == "search":
        from expand52 import search

        search()
    elif stage == "prepare":
        import time

        from expand52 import ROOT, inputs
        from lock52 import lock
        from score52 import run

        sample = inputs()
        for _ in range(200):
            if (ROOT / "qualified.json").exists() and Path(
                "reports/llm_v1/study52/screen.csv"
            ).exists():
                time.sleep(1)
                break
            time.sleep(3)
        else:
            raise RuntimeError("Missing qualification seal")
        lock(sample)
        run("cases", sample)
    elif stage == "lock":
        from lock52 import lock

        lock()
    elif stage in ("cases", "score"):
        from score52 import run

        run(stage)
    elif stage == "test":
        import unittest

        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.discover("modules/llm_v1/tests")
        )
        if not result.wasSuccessful():
            sys.exit(1)
    else:
        raise ValueError(stage)
    if guard:
        raise RuntimeError(dict(guard))
