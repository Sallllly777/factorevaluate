"""Bind published aliases to typed formulas. The allocator never sees the old decisions."""

from pathlib import Path

from ..expression.contracts import digest
from ..library.cn_seed import build_choices, screen, splits
from ..library.hs300 import read
from ..library.portfolios import plan_id, recipe

NEXT = Path("reports/cn_next_seeds.json")
LEGACY = Path("reports/cn_seed_v1.json")
OLD_DAILY = Path("reports/cn_seed_daily.csv")


def seed_source():
    data, _, cfg, cache = screen()
    prior = read(LEGACY)
    rows = read(NEXT)
    choices = build_choices(cfg, cache, data["ids"])
    if (
        prior["snapshot"] != data["task"].snapshot
        or prior["ids"] != data["ids"]
        or prior["screen_key"] != cache["key"]
        or prior["config"] != cfg
        or data["task"].cost_bp != 5
        or prior["choices"] != choices
    ):
        raise ValueError("Fold reconstruction failed")
    calendar = splits(data["mask"].index)
    for fold, (cut, first, stop) in calendar.items():
        days = data["mask"].index
        if (
            str(days[cut - 1].date()) != choices[fold]["last_signal"]
            or str(days[cut + 1].date()) != choices[fold]["valuation"]
            or (first is not None and not cut + 1 < first < stop <= len(days) - 2)
        ):
            raise ValueError("Date leakage")
    meta = {}
    for k, f in data["formulas"].items():
        p = data["task"].compile(f)
        meta[k] = {
            "formula": f,
            "id": p.root.digest,
            "history": p.root.history,
            "fields": p.fields,
            "complexity": len(p.order),
            "stateful": p.stateful,
        }
    src = {
        "choices": choices,
        "export": rows,
        "lanes": cfg["lanes"],
        "snapshot": data["task"].snapshot,
        "experiment": prior["uid"],
        "meta": meta,
        "screen_key": cache["key"],
    }
    for arm in ("S1", "S2", "S3"):
        load_seeds(src, "next", choices["next"]["valuation"], arm)
    return data, src, calendar


def load_seeds(source, fold, cutoff, arm="rolling"):
    info = source["choices"][fold]
    if (
        info["valuation"] != cutoff
        or not info["last_signal"] < cutoff
        or (info["first_test"] and cutoff >= info["first_test"])
    ):
        raise ValueError("Wrong seed clock")
    if fold == "next" and arm == "rolling":
        arm = "S3"
    keys = info["policies"][arm]["members"]
    meta = source["meta"]
    control = meta["cap02"]
    if len(keys) != 6 or len({meta[k]["id"] for k in keys}) != 6 or "cap02" in keys:
        raise ValueError("Invalid six-seat roster")
    seeds = []
    for family, k in zip(source["lanes"], keys, strict=True):
        if k not in source["lanes"][family]:
            raise ValueError("Family mismatch")
        plan = recipe([control["id"], meta[k]["id"]])
        seeds.append({**meta[k], "alias": k, "family": family, "plan": plan, "plan_id": plan_id(plan)})
    if fold == "next":
        packet = source["export"]
        if (
            packet["identity"] != digest({k: v for k, v in packet.items() if k != "identity"})
            or packet["version"] != "cn-six@1"
            or packet["status"] != "development_only"
            or (packet["experiment"], packet["snapshot"], packet["data_cutoff"], packet["last_signal"])
            != (source["experiment"], source["snapshot"], cutoff, info["last_signal"])
            or any(packet["control"][k] != control[k] for k in ("id", "formula"))
        ):
            raise ValueError("Invalid handoff")
        for actual, want in zip(packet["cohorts"][arm], seeds, strict=True):
            if actual["role"] != want["family"] or any(
                actual[k] != want[k] for k in ("alias", "formula", "id")
            ):
                raise ValueError("Changed seed or seat")
    return seeds
