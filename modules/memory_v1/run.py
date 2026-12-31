"""Run from the factor_evolution root. Never enable network access or filesystem links."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path("tools").resolve()), str(HERE / "src"), str(Path("src").resolve())]
from offline_guard import install

if __name__ == "__main__":
    denied = install()
    import argparse
    import importlib

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["history", "ingest", "race", "audit", "test"])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--no-brain", action="store_true")
    args = parser.parse_args()
    if args.stage == "test":
        import unittest

        suite = unittest.defaultTestLoader.discover(str(HERE / "tests"))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            sys.exit(1)
    else:
        importlib.import_module("fe_memory." + args.stage).main(args)
    if denied:
        raise RuntimeError(dict(denied))
