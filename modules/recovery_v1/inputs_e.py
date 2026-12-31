"""Pair three edits using the archived model's actual proposal and identically encoded local inputs."""

from pathlib import Path

import numpy as np
from archive_d4 import POOLS, load
from bank56 import ROOT as EARLY
from book_d5 import Engine, check, file_hash, old, read
from fe_memory.base import digest, seal
from market57 import ROOT as LATE
from menu56 import build
from policy_d5 import readtape, tasks
from protocol_d3 import hard

ROOT = Path(".local/recovery_v1")
OUT = Path("reports/recovery_v1")


def rule(packet):
    edge, recent, turn, *styles = packet["current"]
    if max(styles) > 0.15:
        priority = ["neutral", "attenuate", "liquid"]
    elif turn > 0.01:
        priority = ["decay5", "decay15", "liquid"]
    elif edge <= 0:
        priority = ["reverse", "contrarian", "innovation"]
    elif recent <= 0:
        priority = ["contrarian", "innovation", "decay5"]
    else:
        priority = ["decay5", "liquid", "attenuate"]
    choices = list(dict.fromkeys(k for k in priority + packet["options"] if k in packet["options"]))
    merit = {k: -0.28 * i for i, k in enumerate(choices)}
    for k, (gain, risk, cost, hits) in packet["history"]:
        if k in merit:
            merit[k] += 0.55 * np.clip(gain - 4 * risk - 5 * cost + hits - 0.5, -1, 1)
    return max(choices, key=merit.get)


def sequence(first, edit):
    # Precommitted common third transformation. No third-generation memory differences.
    second = first + "/" + edit
    last = next(k for k in ["attenuate", "decay5", "neutral"] if k not in first.split("/")[1:])
    return [first, second, second + "/" + last]


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    folder = ROOT / "matched"
    folder.mkdir(exist_ok=True, parents=True)
    old()
    frozen = tasks()
    archive = {r["t"]: r for r in load()}
    records = []
    costs = []
    for sample, source in [("dev", EARLY), ("test", LATE)]:
        e = Engine(sample)
        saved = read(source / "selection.json")
        check(saved["digest"] == digest(saved["plans"]))
        fees = saved["api"]["by_arm"]["LM"]
        costs.append(fees)
        jobs = {r["task"]: r["packet"] for r in read(source / "jobs.json")}
        check(fees["valid"] == len(e.folds))
        for t, f in e.folds.items():
            raw = archive[t]
            original = raw["paths"][POOLS["LM"]]
            first = original[0]
            packet = jobs[t + ".LM"]
            build(packet)
            action = saved["plans"][t]["LM"]["armslot"]
            check(first.endswith("/" + packet["first"]) and first + "/" + action == original[1])
            new = rule(packet)
            src = {
                "Rule": sequence(first, new),
                "Flash": sequence(first, action),
                "RM": raw["paths"]["Terminal_RM_Trend"],
            }
            check(all(len(set(v)) == 3 and v[0] == first for v in src.values()))
            plans = {}
            tape = {}
            for k, slate in src.items():
                op = slate[-1]
                x = e.getscore(t, op)
                amount = 0.0 if hard(x) else min(0.35, float(x["cap"]))
                plans[k] = dict(keys=slate, veto=x["veto"], amount=amount)
                tape[k] = e.orders(t, [(op, amount)] if amount else [])
            original_tape = readtape(frozen[t])
            for k in ("lm", "champ", "base"):
                tape[k] = original_tape[k]
            path = folder / (t + ".npz")
            if not path.exists():
                np.savez_compressed(path, **tape)
            with np.load(path, allow_pickle=False) as existing:
                check(all(np.array_equal(existing[k], v) for k, v in tape.items()))
            records.append(
                dict(
                    t=t,
                    first=f["first"],
                    end=f["stop"],
                    fold=f["fold"],
                    asof=f["cut"] + 1,
                    packet=digest(packet),
                    rule=new,
                    model=action,
                    plans=plans,
                    sha=file_hash(path),
                )
            )
            print(t, new, action, flush=True)
        del e
    seal(ROOT / "matched.json", dict(source=file_hash(Path(__file__)), records=records, costs=costs))
