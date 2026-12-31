"""Run 5F offline tasks with existing audit hook."""

import sys

sys.path[:0] = [
    "tools",
    "modules/recovery_v1",
    "modules/horizon_v1",
    "modules/profit_v1",
    "modules/selection_v1",
    "modules/paths_v1",
    "src",
    "modules/outer_v1",
    "modules/llm_v1",
    "modules/memory_v1/src",
]
from offline_guard import install

blocked = install()
if __name__ == "__main__":
    from freeze_f import freeze

    freeze()
    from learn_f import learn

    if sys.argv[1] in ("dry", "worker", "verify", "first"):
        learn(sys.argv[1])
    else:
        from study_f import study

        study(sys.argv[1])
    if blocked:
        raise RuntimeError(blocked)
