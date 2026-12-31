"""Interactive entry point. Keep balance errors in this run, never in legacy status files."""

import sys

import live57
import live_compact


def local_status(state, **kw):
    live_compact.progress(state, **kw)


if __name__ == "__main__":
    live57.progress = local_status
    try:
        live_compact.main()
    except (Exception, KeyboardInterrupt) as exc:
        live_compact.progress("stopped", error=type(exc).__name__)
        sys.exit("Stopped without retry")
