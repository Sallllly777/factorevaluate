"""Shared contract fingerprints for research runs and the append-only release check."""

import ast
import inspect
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from textwrap import dedent


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint(fn):
    if fn is None:
        return None
    if inspect.isbuiltin(fn):
        return fn.__module__ + "." + fn.__name__
    code = ast.dump(ast.parse(dedent(inspect.getsource(fn))))
    return sha256(code.encode()).hexdigest()


def dependencies(op):
    """Hash referenced local helpers as well as explicitly registered dependencies."""
    todo = [op.function, op.dimension, op.history, op.diagnostics, *op.helpers]
    seen = set()
    result = {}
    while todo:
        fn = todo.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        result[fn.__module__ + "." + fn.__qualname__] = fingerprint(fn)
        if inspect.isfunction(fn):
            todo.extend(
                helper
                for helper in inspect.getclosurevars(fn).globals.values()
                if inspect.isfunction(helper) and helper.__module__.startswith("factor_evolution.")
            )
    return result


def metadata(op):
    return {
        "scope": op.axis,
        "missing": op.missing,
        "rule": op.rule,
        "inputs": list(op.inputs),
        "native": op.native,
        "dependencies": dependencies(op),
    }


def build_record():
    root = Path(__file__).parent
    files = [
        "compiler.py",
        "parser.py",
        "registry.py",
        "engine.py",
        "dynamic.py",
        "derived.py",
        "state.py",
        "published.py",
        "research.py",
        "dialects/brain.py",
        "qlib_backend.py",
        "contracts.py",
        "../runner.py",
        "../data/adjustments.py",
        "../data/quality.py",
    ]
    return {
        "sources": {name: sha256((root / name).read_bytes()).hexdigest() for name in files},
        "versions": {k: version(k) for k in ("numpy", "pandas", "pyqlib", "lark")},
    }
