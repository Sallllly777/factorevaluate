"""5E offline dispatcher."""

import sys

sys.path[:0] = ["tools", "modules/horizon_v1", "modules/profit_v1"]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
    from inputs_e import check, prepare

    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "secondary":
        from hedge_e import run

        run(sys.argv[2])
    elif cmd == "panel":
        from panel_e import generate

        generate(sys.argv[2])
    elif cmd in ("replay", "verify", "report"):
        from run_e import main

        main(cmd)
    else:
        raise ValueError(cmd)
    check(not guard)
