"""Three funded trials. Only development screens and already observed direct pairs may affect a choice."""

import numpy as np

from factor_evolution.expression.contracts import digest
from factor_evolution.library.budget import Budget
from factor_evolution.library.population import rank_ic
from factor_evolution.library.portfolios import plan_id, recipe
from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import START
from factor_evolution.search.experiment import seal
from factor_evolution.search.generations.edits import register
from factor_evolution.search.generations.engine import STYLES, balance, gates
from factor_evolution.search.report import metrics

from .evidence import Trail, invoke, measured, validate


def seed_node(lib, seed, panel):
    k = seed["alias"]
    tree = lib.task.compile(seed["formula"]).root.tree()
    uid = register(lib, k, tree, seed["family"], "seed/" + k, "rolling")
    if uid != panel.ids[k]:
        raise ValueError("Seed drift")
    plan = recipe([panel.fixed, uid])
    return {
        "alias": k,
        "id": uid,
        "tree": tree,
        "family": seed["family"],
        "plan": plan,
        "plan_id": plan_id(plan),
        "depth": 0,
    }


def propose(p, arm, g, memory, overshoot=False):
    refs = [k for k, v in memory.items() if v["seat"] == p["alias"]]
    negative = [memory[k]["packet"] for k in refs if memory[k]["packet"]["outcome"] == "rejected"]
    if g == 1:
        edit, x, why = "decay", 10, "平滑分量，降低换手"
    elif g == 2 and arm != "no_weight":
        edit, x, why = (
            "weight",
            0.05 if negative or overshoot else 0.10,
            "预筛超限或已被拒绝时降低至5%，其余降低至10%",
        )
    elif g == 3 and arm != "no_structure":
        edit, x, why = "structure", "cs_style_neut", "剔除规模、波动率、Beta 和成交额的线性暴露"
    else:
        edit, x, why = "decay", 3 if g == 2 else 5, "保持搜索预算一致的窗口对照"
    return {"parent": p["plan_id"], "action": edit, "parameter": x, "hypothesis": why, "evidence": refs}


def modify(lib, p, act, key):
    op, x = act["action"], act["parameter"]
    tree = p["tree"]
    uid = p["id"]
    w = p["plan"]["weight"]
    n = p["plan"]["window"]
    if op == "structure":
        tree = {"op": x, "version": 1, "args": [tree, *[{"field": k} for k in STYLES]]}
        new = lib.assemble(uid, [{"path": [], "value": tree}])
        if new.root.tree() != tree or new.stateful or new.root.history > 80:
            raise ValueError("Invalid child")
        uid = register(
            lib,
            p["alias"] + "-" + new.root.digest[:20],
            tree,
            p["family"],
            key,
            act["hypothesis"],
            [p["id"]],
        )
    elif op == "weight":
        w = x
    elif op == "decay":
        n = x
    else:
        raise ValueError("Unknown action")
    plan = recipe([p["plan"]["inputs"][0], uid], weight=w, window=n)
    return {
        **p,
        "id": uid,
        "tree": tree,
        "depth": p["depth"] + 1,
        "origin": p["plan_id"],
        "plan": plan,
        "plan_id": plan_id(plan),
    }


def diagnose(panel, node, cfg):
    key = node["plan_id"]
    if key in panel.diagnostics:
        return panel.diagnostics[key]
    target = panel.target(node)
    score = panel.score(node)
    if not hasattr(panel, "base_ic"):
        panel.base_ic = rank_ic(panel.anchor.iloc[START:], panel.labels)
    ic = rank_ic(score.iloc[START:], panel.labels) - panel.base_ic
    component = panel.scores[node["id"]]
    coverage = float(
        component.iloc[START:].notna().to_numpy().sum()
        / max(1, panel.mask.iloc[START:].to_numpy().sum())
    )
    if (
        coverage < cfg["min_coverage"]
        or ic.count() < len(ic) * 0.8
        or not np.isfinite(ic.mean())
        or component.iloc[START:].nunique(axis=1).gt(1).mean() < 0.8
    ):
        return {"status": "insufficient_support"}
    base = panel.target(None)

    def style(t, z):
        return float((t * z).sum(axis=1).iloc[START:].abs().mean())

    excess = {k: style(target, z) - style(base, z) for k, z in panel.z.items()}
    t = target.diff().abs().sum(axis=1).iloc[START:]
    result = {
        "status": "ready",
        "delta_ic": float(ic.mean()),
        "coverage": coverage,
        "turn": float(t.mean()),
        "style_delta": excess,
        "risky": any(x > cfg["gate"]["style_abs_add"] for x in excess.values()),
        "score_hash": panel_hash(score),
    }
    panel.diagnostics[key] = result
    return result


def allocate(rows, memory):
    options = []
    for row in rows:
        d = row["screen"]
        row["status"] = d.get("status", "failed")
        if row["status"] != "ready":
            continue
        rejected = [
            m["packet"]
            for m in memory.values()
            if m["seat"] == row["seat"] and m["packet"]["outcome"] == "rejected"
        ]
        row["prior_rejections"] = len(rejected)
        # A targeted weight repair is allowed. Otherwise prefer a fresh branch.
        penalty = len(rejected) if row["proposal"]["action"] != "weight" else 0
        row["priority"] = [int(d["risky"]), penalty, -d["delta_ic"], d["turn"], row["seat"]]
        options.append(row)
    options.sort(key=lambda r: r["priority"])
    for i, r in enumerate(options):
        r["rank"] = i + 1
        r["status"] = "paired" if not i else "unfunded"
    return options[0] if options else None


def compute_pair(bank, meter, g, p, c, fault, verify):
    keys = []
    for side, n in (("parent", p), ("child", c)):

        def evaluate(n=n):
            key = bank.get(bank.panel.target(n))
            return {"key": key, "stamp": bank.files[key]}

        a = invoke(
            meter,
            f"{g}/{side}",
            {"plan": n["plan_id"], "protocol": bank.protocol},
            "accounts",
            evaluate,
            fault,
        )
        if "failed" in a:
            return {"outcome": "failed", "reason": a["failed"]}
        if a != evaluate():
            raise ValueError("Changed account receipt")
        keys.append(a["key"])
        if side == "parent":
            fault("pair")
    return {"keys": keys, "parent": bank.pair(*keys)}


def evolve(lib, store, study, cfg, fold, arm, bank, seeds, valuation, root, fault, verify):
    scope = fold + "/" + arm
    panel = bank.panel
    meter = Budget(store.db, study, arm, fold, cfg["budget"])
    trail = Trail(store, scope, valuation, digest(bank.protocol))
    pop = {}
    for s in seeds:
        k = s["alias"]
        n = invoke(
            meter,
            "seed/" + k,
            {"id": s["id"]},
            "expressions",
            lambda s=s: seed_node(lib, s, panel),
            fault,
            verify,
        )
        if "failed" in n:
            raise ValueError("Seed unavailable")
        pop[k] = n
    seen = {n["plan_id"] for n in pop.values()}
    if len(pop) != 6 or len(seen) != 6:
        raise ValueError("Repeated alias or seed")
    base = bank.get(panel.target(None))
    rounds = []
    accepted = {}
    for g in (1, 2, 3):
        memory = {} if arm == "no_memory" else trail.memory(g)
        rows = []
        for k, p in pop.items():
            overshoot = any(
                r["seat"] == k and r["screen"].get("risky", False)
                for record in rounds
                for r in record["rows"]
            )
            proposal = validate(
                propose(p, arm, g, memory, overshoot), p["plan_id"], cfg["actions"], memory
            )
            a = trail.add(g, k, "proposal", proposal, parents=proposal["evidence"])
            req = f"{scope}/{g}/{k}"

            def work(p=p, proposal=proposal, req=req):
                try:
                    child = modify(lib, p, proposal, req)
                    d = (
                        {"status": "duplicate"}
                        if child["plan_id"] in seen
                        else diagnose(panel, child, cfg)
                    )
                    return {"child": child, "screen": d}
                except (ValueError, KeyError, TypeError) as err:
                    return {"screen": {"status": "invalid", "reason": str(err)}}

            def timed(work=work, req=req):
                return measured(store.db, scope, req, work)

            result = invoke(meter, req, proposal, "expressions", timed, fault, verify)
            if "failed" in result:
                result = {"screen": {"status": "failed", "reason": result["failed"]}}
            if "child" in result:
                seen.add(result["child"]["plan_id"])
            b = trail.add(g, k, "screen", result, parents=[a])
            rows.append(dict(seat=k, proposal=proposal, **result, ref=b))
        top = allocate(rows, memory)
        for row in rows:
            row["allocation"] = trail.add(
                g,
                row["seat"],
                "allocation",
                {k: row.get(k) for k in ("rank", "priority", "status", "prior_rejections")},
                parents=[row["ref"]],
            )
        seal(root / f"queue-{g}.json", rows)
        record = {"g": g, "before": pop.copy(), "rows": rows, "seat": None, "trial": None}
        if top:
            k = top["seat"]
            child = top["child"]
            t = compute_pair(bank, meter, g, pop[k], child, fault, verify)
            if "keys" in t:
                key = t["keys"][1]
                t["anchor"] = bank.pair(base, key)
                t["metrics"] = metrics(bank.cache[key])
                checks = dict(**t["anchor"], control=metrics(bank.cache[base]), treatment=t["metrics"])
                reasons = gates(t["parent"], checks, cfg["gate"])
                t.update(outcome="rejected" if reasons else "accepted", reasons=reasons)
                if not reasons:
                    accepted[k] = t["anchor"]["net"]
                    pop[k] = child
            ref = trail.add(g, k, "pair", t, parents=[top["allocation"]])
            packet = {name: t.get(name) for name in ("outcome", "reasons", "reason")}
            packet.update(
                plan=child["plan_id"],
                gain=t.get("parent", {}).get("net"),
                delta_fee=t.get("parent", {}).get("cost"),
                vs_fixed=t.get("anchor", {}).get("net"),
            )
            decision = trail.add(
                g,
                k,
                "decision",
                packet,
                "fact" if t["outcome"] == "accepted" else "counterexample",
                [ref],
            )
            record.update(seat=k, trial=t, decision=decision)
        record.update(after=pop.copy(), balance=balance(meter, g))
        seal(root / f"round-{g}.json", record)
        rounds.append(record)
    status = meter.status()
    if (
        status["charged"]["expressions"] != 24
        or status["charged"]["accounts"] > 6
        or any(status["reserved"].values())
    ):
        raise ValueError("Budget drift")
    winner = min(accepted, key=lambda k: (-accepted[k], k), default=None)
    return {"rounds": rounds, "winner": pop.get(winner), "budget": status}
