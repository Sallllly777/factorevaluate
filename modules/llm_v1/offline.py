"""5C.1 offline CLI. Run from the factor_evolution project directory."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    denied = install()
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "race", "evaluate", "test", "mock", "pack"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.stage == "test":
        import unittest

        suite = unittest.defaultTestLoader.discover(str(HERE / "tests"))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            sys.exit(1)
    else:
        import importlib

        module = {
            "prepare": "prefix",
            "race": "reviews",
            "evaluate": "evaluate",
            "mock": "mock",
            "pack": "pack",
        }[args.stage]
        importlib.import_module(module).main(args.verify)
    if denied:
        raise RuntimeError(dict(denied))
