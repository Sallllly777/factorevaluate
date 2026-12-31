"""Three bounded, feedback-dependent rounds. No future outcome enters selection."""

from dataclasses import replace
from math import isfinite

from ...library.budget import Budget
from ...library.portfolios import plan_id, recipe
from ..accounts import contrast
from ..contracts import LIMITS, START
from ..diagnostics import component, diagnose, similarities
from ..experiment import seal
from .edits import action, mutate, parent
from .materialize import ensure

STYLES = ("log_size", "beta60", "vol20", "log_amount20")


def gates(pair, anchor, limits):
    if not limits:
        return ["shadow_only"]
    x, b = anchor["treatment"], anchor["control"]
    failures = []
    if not pair["net"] > 0:
        failures.append("no_parent_gain")
    if not x["net_bp"] > 0:
        failures.append("negative_net")
    if not anchor["net"] >= 0:
        failures.append("below_anchor")
    ceilings = {
        "drawdown_bp": b["drawdown_bp"] * limits["drawdown_ratio"],
        "industry_l1": b["industry_l1"] + limits["industry_l1_add"],
    }
    for k in STYLES:
        ceilings[k + "_abs"] = b[k + "_abs"] + limits["style_abs_add"]
        ceilings[k + "_missing"] = limits["style_missing"]
    for k, limit in ceilings.items():
        if not isfinite(limit) or not 0 <= x[k] <= limit:
            failures.append(k)
    return failures


def priority(rows, role):
    valid = [r for r in rows if r["status"] == "ready"]
    fallback = False

    def scoring(r):
        d = r["screen"]
        if role == "execution":
            if (
                d["delta_ic"] < 0
                or d["common_delta_ic"] is None
                or d["common_delta_ic"] < 0
                or d["delta_turn"] is None
                or d["delta_turn"] >= 0
            ):
                return None
            return d["delta_turn"]
        if role == "exploration":
            return r["max_corr"]
        if role != "prediction":
            raise ValueError("Unknown role")
        return -d["delta_ic"]

    for r in valid:
        r["priority"] = scoring(r)
    pool = [r for r in valid if r["priority"] is not None]
    if not pool and valid:
        fallback = True
        pool = valid
        for r in pool:
            r["priority"] = -r["screen"]["delta_ic"]
    for r in valid:
        r["status"] = "unfunded" if r["priority"] is not None else "role_ineligible"
    pool.sort(key=lambda r: (r["priority"], r["seat"]))
    for rank, r in enumerate(pool, 1):
        r["rank"] = rank
    if pool:
        pool[0]["status"] = "paired"
    return (pool[0] if pool else None), fallback


def screen(node, view, bank, cfg, market):
    stamp = ensure(market, bank, node)
    k = node["alias"]
    # Stage the leg once. The static 4B screen restricts its own windows to 1/3/10.
    w = node["plan"]["window"]
    leg = component(bank.scores[node["id"]], w)
    v = replace(
        view,
        scores={k: leg, "cap02": view.scores["cap02"]},
        ids={k: node["id"], "cap02": view.ids["cap02"]},
    )
    d = diagnose(node, v, 1)
    plan = recipe(d["plan"]["inputs"], window=w)
    d.update(
        key=f"{k}/{w}",
        window=w,
        history=node["history"] + w - 1,
        plan=plan,
        plan_id=plan_id(plan),
        revisit=False,
    )
    if d["plan_id"] != node["plan_id"]:
        raise ValueError("Mismatched recipe")
    ok = d["delta_ic"] is not None and d["coverage"] >= cfg["min_coverage"]
    return {"screen": d, "score_hash": stamp, "status": "ready" if ok else "low_support"}


def novelty(rows, pop, bank):
    def leg(n):
        return component(bank.scores[n["id"]], n["plan"]["window"]).iloc[START:]

    panels = {k: leg(p) for k, p in pop.items()}
    panels["cap02"] = bank.scores[bank.data["ids"]["cap02"]].iloc[START:]
    pending = [r for r in rows if r["status"] == "ready"]
    corr = similarities({**panels, **{"new/" + r["seat"]: leg(r["child"]) for r in pending}})
    for r in pending:
        other = {k: corr["new/" + r["seat"]][k]["abs_rho"] for k in panels if k != r["seat"]}
        r["correlations"] = other
        r["max_corr"] = max(other.values()) if None not in other.values() else None


def propose(lib, p, g, req, cfg, seen, view, bank, market):
    result = {"seat": p["alias"], "parent": p["plan_id"]}
    try:
        a = action(cfg, p, g)
        result["action"] = a
        c = mutate(lib, p, a, req, cfg)
        result["child"] = c
        if c["plan_id"] in seen:
            return {**result, "status": "duplicate"}
        return {**result, **screen(c, view, bank, cfg, market)}
    except (ValueError, KeyError, TypeError) as err:
        return {**result, "status": "invalid", "error": str(err)}


def feedback(rows, rounds):
    # Use only outcomes of already funded training pairs, never any forward result.
    for prior in rounds:
        t = prior["trial"]
        if t and any(
            k.endswith(("_abs", "_missing")) or k in ("drawdown_bp", "industry_l1")
            for k in t["reasons"]
        ):
            for row in rows:
                if row["seat"] == prior["selected"] and row["status"] == "ready":
                    row["status"] = "risk_cooldown"
    if not rounds or not rounds[-1]["trial"] or not rounds[-1]["trial"]["accepted"]:
        return
    last = rounds[-1]["selected"]
    if any(r["seat"] == last and r["status"] == "ready" for r in rows):
        for r in rows:
            if r["seat"] != last and r["status"] == "ready":
                r["status"] = "continue_last_lineage"


def balance(meter, g):
    """Reconstruct the prefix of the journal, including on a completed-run replay."""
    used = {k: 0 for k in LIMITS}
    for event in meter.history():
        key = event["request"].split("/")
        if key[0] != "seed" and int(key[-2]) > g:
            continue
        if event["state"] in ("done", "cache", "failed", "expired"):
            for k, v in event["detail"]["charge"].items():
                used[k] += v
    return {"charged": used, "remaining": {k: n - used[k] for k, n in LIMITS.items()}}


def evolve(lib, db, uid, arm, fold, bank, seeds, view, market, cfg, folder):
    meter = Budget(db, uid, "dynamic/" + arm, fold, LIMITS)
    meter.recover()
    pop = {}
    for s in seeds:
        k = s["alias"]
        pop[k] = meter.run("seed/" + k, s, {"expressions": 1}, lambda s=s: parent(lib, s))
        if lib.resolve(k) != pop[k]["id"]:
            raise ValueError("Missing parent")
    seen = {x["plan_id"] for x in pop.values()}
    if len(seen) != 6:
        raise ValueError("Invalid roster")
    base = bank.compute(None)
    rounds = []
    active = {}
    extra = arm == cfg["diagnostic"]["name"]
    roles = cfg["diagnostic"]["roles"] if extra else cfg["arms"][arm]
    for g, role in enumerate(roles, 1):
        rows = []
        for k, p in pop.items():
            req = f"{fold}/{arm}/{g}/{k}"

            def evaluate(req=req, p=p, g=g):
                return propose(lib, p, g, req, cfg, seen, view, bank, market)

            row = meter.run(
                req,
                {"parent": p["plan_id"], "g": g, "view": view.context},
                {"expressions": 1},
                evaluate,
            )
            if "child" in row:
                seen.add(row["child"]["plan_id"])
            if "score_hash" in row and ensure(market, bank, row["child"]) != row["score_hash"]:
                raise ValueError("Changed candidate signal")
            rows.append(row)
        if role == "exploration":
            novelty(rows, pop, bank)
        if extra:
            feedback(rows, rounds)
        choice, fallback = priority(rows, role)
        record = {
            "generation": g,
            "role": role,
            "before": pop.copy(),
            "candidates": rows,
            "fallback": fallback,
            "selected": choice["seat"] if choice else None,
        }
        seal(folder / f"queue-{g}.json", record)
        trial = None
        if choice:
            k = choice["seat"]
            p, c = pop[k], choice["child"]
            prev = bank.charged(meter, f"{g}/parent", p["plan"])
            next_day = bank.charged(meter, f"{g}/child", c["plan"])
            pair = contrast(prev, next_day, bank.context)
            anchor = contrast(base, next_day, bank.context)
            fail = gates(pair, anchor, cfg.get("gate"))
            trial = {"parent": pair, "anchor": anchor, "reasons": fail, "accepted": not fail}
            if not fail:
                pop[k] = c
                active[k] = anchor["net"]
        record.update(after=pop.copy(), trial=trial, budget=balance(meter, g))
        seal(folder / f"decision-{g}.json", record)
        rounds.append(record)
    if len(rounds) != 3 or meter.status()["charged"] != {
        **LIMITS,
        "accounts": 2 * sum(r["trial"] is not None for r in rounds),
    }:
        raise ValueError("Budget mismatch")
    key = min(active, key=lambda k: (-active[k], k), default=None)
    return {"rounds": rounds, "winner": key, "node": pop.get(key), "budget": meter.status()}
