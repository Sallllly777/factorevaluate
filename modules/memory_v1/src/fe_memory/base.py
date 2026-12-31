import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time

from factor_evolution.expression.contracts import digest
from factor_evolution.expression.research import file_hash
from factor_evolution.library.hs300 import read
from factor_evolution.search.experiment import seal as seal
from factor_evolution.search.seeds import seed_source
from fourth.study import manifest

HERE = Path("modules/memory_v1")
CFG = read(HERE / "config.json")
FOUR = read(Path("design/fourth_v1.json"))
LOCK = read(Path("design/module4_freeze_v1.json"))
REPORT = Path("reports/memory_v1")
LOCAL = Path(".local/memory_v1")


def check(value, msg="Invariant failed"):
    if not value:
        raise ValueError(msg)


def verify_inputs():
    for path, expected in LOCK["files"].items():
        check(file_hash(Path(path)) == expected, "Frozen 4 drift: " + path)
    check(file_hash(Path(LOCK["archive"])) == LOCK["sha256"], "Archive drift")
    check(CFG["budget"] == FOUR["budget"], "Budget mismatch")


def identity(*names):
    paths = [HERE / "run.py", HERE / "config.json", HERE / "src/fe_memory/base.py"]
    paths.extend(HERE / "src/fe_memory" / (name + ".py") for name in names)
    return dict(frozen=LOCK["sha256"], code={p.as_posix(): file_hash(p) for p in paths})


def inputs():
    verify_inputs()
    data, src, cal = seed_source()
    check(digest(manifest(data, src)) == LOCK["study"], "Changed study data")
    return data, src, {k: v for k, v in cal.items() if v[1] is not None}


def workdb(root):
    root.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(root / "runtime.sqlite3", isolation_level=None)
    db.execute("CREATE TABLE IF NOT EXISTS runtime(scope,key,time,seconds,state)")
    return db


@contextmanager
def measured(log, task):
    wall, cpu = perf_counter(), process_time()
    try:
        yield
    finally:
        log.append(dict(task=task, seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu))


def save_time(root, log, verify):
    from datetime import datetime, timezone

    with (root / "timings.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), verify=verify, log=log)), file=f)


def dates(days, start, stop):
    return str(days[start].date()), str(days[stop + 1].date())
