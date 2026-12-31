"""5C.3 round two. Offline research entry point."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    denied = install()
    stage = sys.argv[1]
    if stage == "parents":
        from parents54 import run

        run()
    elif stage == "jobs":
        from menu54 import prepare

        prepare()
    elif stage in ("evaluate", "report", "all"):
        from fe_memory.base import inputs

        sample = inputs()
        if stage != "report":
            from evaluate54 import run

            run(sample)
        if stage != "evaluate":
            from report54 import report

            report(sample)
    else:
        raise ValueError(stage)
    if denied:
        raise RuntimeError(dict(denied))
