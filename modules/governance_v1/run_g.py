import sys

sys.path[:0] = [
    "tools",
    "modules/discovery_v1",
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

guard = install()
if __name__ == "__main__":
    from lock_g import frozen

    frozen()
    from policy_g import plan

    plan()
    if sys.argv[1] != "plan":
        from study_g import study

        study(sys.argv[1])
    if guard:
        raise RuntimeError(guard)
