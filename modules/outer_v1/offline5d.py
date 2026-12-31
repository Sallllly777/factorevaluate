"""5D research entry. No live transport, child processes or filesystem links."""

import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src", "modules/llm_v1")
]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from fe_memory.base import check

if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        from panel5d import prepare

        prepare()
    elif sys.argv[1:] == ["report"]:
        from run5d import compile_results

        compile_results()
    elif sys.argv[1:] == ["verify"]:
        from verify5d import verify

        verify()
    else:
        from run5d import run

        run(sys.argv[1:])
    check(not guard)
