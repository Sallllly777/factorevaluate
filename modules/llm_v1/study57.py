"""Offline research and day-ledger evaluation. Only live57 may send requests."""

import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from bank56 import ROOT as OLD
from bank56 import Bank
from evolve53 import Prefix
from fe_memory.base import check, digest, file_hash, inputs, read, seal
from fourth.portfolio import Panel
from market57 import ROOT, extend
from study55 import source55


def ensure(bank, key):
    if key not in bank.nodes:
        ensure(bank, key.rsplit("/", 1)[0])
    bank.get(key)
    bank.signature.pop(key, None)


def freeze():
    return {
        p.name: file_hash(p)
        for p in sorted(Path(__file__).parent.glob("*57.py"))
        if p.name not in ("limits57.py", "fetch57.py", "verify57.py")
    }


def run(mode):
    check(mode in ("dev", "prepare", "test", "wait"))
    old, exp, _ = source55()
    seeds = exp["seeds"]
    saved = read(OLD / "selection.json")
    check(saved["digest"] == digest(saved["plans"]))
    history = {t: {k: v[k] for k in ("R", "RM", "LM")} for t, v in saved["plans"].items()}
    print("Loading verified fixture", flush=True)
    data, _, cal = inputs()
    if mode == "dev":
        folds = old
        plans = history
        fees = {}
        market = Prefix(data, max(v[-1] for v in cal.values()))
    else:
        market, folds = extend(data, cal, seeds)
    stop = max(f["stop"] for f in folds.values())
    p = Panel(data, stop)
    bank = Bank(data, p, market, seeds, min(f["search"] for f in folds.values()))
    if mode != "dev":
        from policy57 import SPEC
        from search57 import evolve, prepare

        seal(
            ROOT / "protocol.json",
            dict(
                code=freeze(),
                spec=SPEC,
                folds=folds,
                archive=saved["digest"],
                panel=digest(read(ROOT / "data.json")),
            ),
        )
        tasks, records = prepare(bank, folds, seeds)
        if mode == "prepare":
            return
        if mode == "wait":
            until = time.monotonic() + 1500
            while time.monotonic() < until:
                path = ROOT / "status.json"
                if path.exists():
                    import json

                    try:
                        status = read(path)["state"]
                    except json.JSONDecodeError:
                        continue
                    if status == "finished":
                        break
                    check(status != "stopped", "Paid batch stopped")
                time.sleep(3)
        check(freeze() == read(ROOT / "protocol.json")["code"])
        plans, fees = evolve(bank, folds, records, tasks)
    for t, rows in plans.items():
        for r in rows.values():
            for k in r["stats"]:
                ensure(bank, k)
        print("Accounts", t, len(bank.days), flush=True)
    bank.signature.clear()
    from policy57 import evaluate

    sample = "dev" if mode == "dev" else "test"
    if sample == "test":
        for rows in list(history.values())[-3:]:
            for row in rows.values():
                for key in row["stats"]:
                    ensure(bank, key)
    evaluate(sample, bank, folds, cal, market, plans, history, fees, freeze())


if __name__ == "__main__":
    run(sys.argv[1])
    check(not guard)
