"""5D.5 offline entry."""

import sys

sys.path[:0] = ["tools", "modules/profit_v1"]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
    from book_d5 import check

    cmd = sys.argv[1]
    if cmd == "diagnose":
        from book_d5 import diagnose

        diagnose()
    elif cmd == "prepare":
        from edit_d5 import prepare

        prepare()
    elif cmd == "run":
        from policy_d5 import run

        run()
    elif cmd in ("report", "verify"):
        from report_d5 import export

        export(cmd)
    else:
        raise ValueError(cmd)
    check(not guard)
