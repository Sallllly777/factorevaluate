"""Offline adapters for the two experiments used in the demonstration."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
C = "reports/llm_v1/study5c4/"
G = "reports/governance_v1/"
F = "reports/discovery_v1/learning.json"
SOURCES = [C + f + ".csv" for f in ["lineage", "actions", "retrieval", "decisions"]]
SOURCES += [F, "design/m4_formula_sources.json", "design/cn12_v1.json", "contracts/operators.lock.json"]
POOLS = ["hs300", "old400", "mid400", "tail400"]


def read(name):
    return json.loads((ROOT / name).read_bytes())


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def lineage():
    paths = {}
    seeds = {r["name"]: r["formula"] for r in read("design/m4_formula_sources.json")["rows"]}
    seeds.update({k: v["formula"] for k, v in read("design/cn12_v1.json").items()})
    for d in rows(C + "decisions.csv"):
        k = d["period"], d["arm"]
        check(k not in paths, "duplicate chain")
        paths[k] = dict(**d, formula=seeds[d["seed"]], steps=[])
    actions = {(a["period"], a["arm"], a["plan"]): a for a in rows(C + "actions.csv")}
    nodes = {}
    for x in rows(C + "lineage.csv"):
        key = x["period"], x["arm"]
        parent = paths[key]
        steps = parent["steps"]
        target = (*key, x["child"])
        a = actions.pop(target)
        check(
            x["source"] == (steps[-1]["child"] if steps else parent["seed"])
            and x["child"] == x["source"] + "/" + x["operation"]
            and a["parent"] == x["source"]
            and a["op"] == x["operation"]
            and int(x["generation"]) == len(steps) + 1 == int(a["gen"])
            and (a["deployed"] == "True") == (x["child"] == parent["deploy"])
            and x["eligible"] == a["admitted"],
            "broken chain " + str(key),
        )
        nodes[target] = x
        steps.append(dict(**x, action=a, memory=[]))
    check(not actions and len(paths) == 96 and len(nodes) == 286, "lineage coverage")
    periods = list(dict.fromkeys(p for p, _ in paths))
    for m in rows(C + "retrieval.csv"):
        p, a, g = m["period"], m["arm"], int(m["generation"])
        q = m["source_period"]
        src = nodes[q, a, m["source"]]
        check(
            a in ("LM", "RM")
            and g > 1
            and ((q == p) == (m["current"] == "True"))
            and (periods.index(q), int(src["generation"])) < (periods.index(p), g),
            "unavailable memory",
        )
        for x, y in [
            ("net_change", "repair_bp_day"),
            ("risk_change", "risk_change"),
            ("turn_change", "turn_change"),
        ]:
            check(abs(float(m[x]) - float(src[y])) < 1e-6, "memory attribution")
        paths[p, a]["steps"][g - 1]["memory"].append(dict(**m, fromGen=int(src["generation"])))
    for d in paths.values():
        check(len(d["steps"]) == int(d["trial"]), "missing generation")
    return list(paths.values())


def context():
    ledger = read(F)
    counts = defaultdict(int)
    out = {}
    for i, item in enumerate(ledger):
        day = item["day"]
        check(item["known"] < day and (i == 0 or ledger[i - 1]["day"] < day), "timing")
        evidence = []
        groups = defaultdict(list)
        for past in ledger[:i]:
            h = past["groups"]["evolve"]
            allowed = [j for j, mark in enumerate(h["marks"]) if mark < day]
            if not allowed:
                continue
            for f, series, trial in zip(h["families"], h["reward"][1:], h["trials"], strict=True):
                gain = mean(series[j] for j in allowed)
                groups[f].append(gain)
                evidence.append(
                    {
                        "period": past["t"],
                        "last": h["marks"][allowed[-1]],
                        "days": len(allowed),
                        "family": f,
                        "formula": trial["formula"],
                        "gain": gain,
                    }
                )
        stats = [
            [k, len(v), round(mean(v), 3), round(mean(t > 0 for t in v), 3)]
            for k, v in sorted(groups.items())
        ]
        check(stats == item["memory"], "5F memory mismatch")
        scores = {k: max(-2, min(2, n * r / (n + 3))) for k, n, r, _ in stats}
        priority = (
            max(range(1, 5), key=lambda k: scores.get(k, 0) + 6 / math.sqrt(1 + counts[k])) if i else 0
        )
        counts[priority] += 1
        out[item["t"]] = {
            "day": day,
            "known": item["known"],
            "diag": item["diag"],
            "memory": stats,
            "priority": priority,
            "evidence": evidence,
        }
    return out


def search():
    contexts = context()
    offers = read(G + "proposals.json")
    options = defaultdict(list)
    for r in rows(G + "proposals_eval.csv"):
        options[r["t"], r["mode"], r["rep"]].append(r)
    decisions = []
    for d in rows(G + "decisions.csv"):
        k = d["t"], d["mode"], d["rep"]
        opts = options[k]
        i = list(contexts).index(d["t"])
        ctx = contexts[d["t"]]
        check(
            (ctx["day"], ctx["known"]) == (d["day"], d["known"])
            and len(opts) + 1 == int(d["used"])
            and int(d["used"]) <= 3,
            "budget or information date",
        )
        check(
            d["selected"] == "anchor"
            or any(o["formula"] == d["selected"] and o["eligible"] == "True" for o in opts),
            "unavailable selection",
        )
        rep = int(d["rep"])
        proposed = offers[3 * (i - 1) + rep] if i and rep >= 0 else {}
        if rep >= 0:
            for o in opts:
                if o["source"].startswith("model_"):
                    check(proposed[o["source"][-1]] == o["formula"], "wrong model attribution")
        decisions.append(dict(**d, options=opts, offered=proposed))
    return {"contexts": contexts, "decisions": decisions}


def load_data():
    chains = lineage()
    return dict(
        chains=chains,
        **search(),
        billing=read(G + "billing.json"),
        summary=list(rows(G + "summary.csv")),
        paired=list(rows(G + "paired.csv")),
        controls=list(rows(G + "controls.csv")),
        mapping=list(rows(G + "mapping.csv")),
    )


def validate(cfg, data):
    base = read("workbench/config.json")
    check(
        set(cfg) == set(base)
        and all(type(cfg[k]) is type(v) for k, v in base.items())
        and cfg["schema"] == 1
        and cfg["experiment"] in ("5G", "5C.4")
        and cfg["sample"] in POOLS
        and cfg["weight"] in (10, 25)
        and cfg["fee"] in (0, 5, 10, 15)
        and cfg["period"] in data["contexts"]
        and cfg["rep"] in ("mean", "0", "1", "2", "-1"),
        "unknown config, sample, period or unsupported fee",
    )
    chain = next(
        (d for d in data["chains"] if (cfg["lineage"], cfg["arm"]) == (d["period"], d["arm"])), None
    )
    check(
        chain and type(cfg["generation"]) is int and 1 <= cfg["generation"] <= len(chain["steps"]),
        "unavailable generation",
    )
    keys = [
        v["arm"]
        for v in data["mapping"]
        if (v["mode"], v["policy"], v["weight"]) == (cfg["mode"], cfg["policy"], str(cfg["weight"]))
        and cfg["rep"] in ("mean", v["rep"])
    ]
    check(keys, "unavailable experiment")
    return chain, keys


def replay(cfg, data):
    chain, keys = validate(cfg, data)
    if cfg["experiment"] == "5C.4":
        return {"chain": chain, "focus": chain["steps"][cfg["generation"] - 1]}
    from .analytics import analysis

    attribution = analysis(cfg, data)
    by_day = defaultdict(list)
    ref = "memory" if cfg["sample"] == "old400" else "rule"
    reference = ref + "_fixed" + str(cfg["weight"])
    for r in rows(G + cfg["sample"] + "_daily.csv"):
        if r["arm"] in keys or r["arm"] == reference:
            val = float(r["gross_bp"]) - cfg["fee"] * float(r["traded"])
            by_day[r["signal"]].append((r["arm"], val, r["period"]))
    net = peak = dd = control = 0
    daily = []
    for day, entries in sorted(by_day.items()):
        values = {k: v for k, v, _ in entries}
        check(len(entries) == len(values) == len(set(keys + [reference])), "unbalanced daily ledger")
        gain = mean(values[k] for k in keys)
        net += gain
        control += values[reference]
        peak = max(peak, net)
        dd = max(dd, peak - net)
        daily.append([day, entries[0][2], gain, values[reference], net, control])
    selected = [
        d
        for d in data["decisions"]
        if (d["t"], d["mode"], d["policy"]) == (cfg["period"], cfg["mode"], cfg["policy"])
        and cfg["rep"] in ("mean", d["rep"])
    ]
    check(len(selected) == len(keys), "decision linkage")
    check(
        abs(attribution["risk"]["net"] - net) < 1e-6 and abs(attribution["risk"]["dd"] - dd) < 1e-6,
        "daily mismatch",
    )
    return {
        "attribution": attribution,
        "net": net,
        "benchmark": control,
        "delta": net - control,
        "drawdown": dd,
        "days": len(daily),
        "decisions": selected,
        "context": data["contexts"][cfg["period"]],
        "daily": daily,
    }
