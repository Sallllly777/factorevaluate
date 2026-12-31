"""Offline 5C.3. Launch only from the project root."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    denied = install()
    stage = sys.argv[1]
    if stage == "base":
        from selection53 import prepare

        prepare()
    elif stage == "jobs":
        from grammar53 import jobs

        jobs()
    elif stage == "complete":
        import time

        from evolve53 import evolve
        from selection53 import ROOT, inputs, read

        sample = inputs()
        for _ in range(120):
            if (ROOT / "status.json").exists() and read(ROOT / "status.json")["state"] in (
                "finished",
                "stopped",
            ):
                break
            time.sleep(3)
        evolve("model", sample)
        from report53 import run

        run("report", sample)
    elif stage in ("rules", "model"):
        from evolve53 import evolve

        evolve(stage)
    elif stage in ("baseline", "report"):
        from report53 import run

        run(stage)
    elif stage == "online":
        from fe_memory.base import inputs
        from online53 import supplemental

        supplemental(inputs())
    elif stage == "test":
        import unittest

        suite = unittest.defaultTestLoader.discover("modules/llm_v1/tests")
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            sys.exit(1)
    else:
        raise ValueError(stage)
    if denied:
        raise RuntimeError(dict(denied))
