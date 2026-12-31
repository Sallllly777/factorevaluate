"""Bounded, deterministic parent replacement for a frozen research task.

The caller supplies development-only proposal, screening and account adapters.
No trading or forward evaluation happens on import.
"""

from math import isfinite

from ..expression.contracts import digest
from .budget import Budget
from .models import require_text
from .records import CLOCKS, stamp

LIMITS = {"expressions": 24, "accounts": 6, "tokens": 0, "model_calls": 0, "micro_cny": 0}
ROLES = ("prediction", "execution", "exploration")
CONTEXT = ("snapshot", "mask", "dates", "cost_bp", "risk", "execution", "valuation")


def number(x):
    return type(x) in (int, float) and isfinite(x)


def pair(control, treatment, protocol):
    """Refuse non-comparable observations, including mismatched as-of and coverage."""
    for record in (control, treatment):
        if any(record[k] != protocol[k] for k in CONTEXT) or not number(record["net_bp"]):
            raise ValueError("Incompatible paired evidence")
        if stamp(record["valuation"]) > stamp(protocol["cutoff"]):
            raise ValueError("Future evaluation")
    return treatment["net_bp"] - control["net_bp"]


def allocate(candidates, mode, round_no, used):
    if mode not in {"ic", "diverse", "roles"} or round_no not in range(3):
        raise ValueError("Policy mismatch")

    def priority(row):
        first = 0
        if mode == "diverse":
            first = int(row["family"] not in used)
        if mode == "roles":
            first = int(row["role"] == ROLES[round_no])
        return (-first, -row["score"], row["id"])

    return min(candidates, key=priority, default=None)


def gate(plan, result):
    """Pure confirmation gate, no access to sealed data or automatic order placement."""
    if result is None:
        return "pending"
    if result["plan"] != digest(plan) or result["selected"] != plan["selected"]:
        raise ValueError("Not the registered challenger")
    if not (stamp(plan["frozen"]) < stamp(result["start"]) <= stamp(result["end"])):
        raise ValueError("Not an independent confirmation period")
    keys = ("drawdown_bp", "exposure", "net_bp", "gain_lower_bp")
    if not all(number(result[k]) for k in keys) or not plan["selected"]:
        return "rollback"
    ok = (
        0 <= result["drawdown_bp"] <= plan["max_drawdown_bp"]
        and 0 <= result["exposure"] <= plan["max_exposure"]
        and result["gain_lower_bp"] > 0
        and result["net_bp"] > 0
        and result["feasible"] is True
    )
    return "eligible" if ok else "rollback"


def candidate_id(candidate):
    if isinstance(candidate, dict) and "plan" in candidate:
        from .portfolios import plan_id

        return plan_id(candidate["plan"])
    return digest(candidate)


def evolve(store, protocol, seeds, propose, screen, account, *, retry=False):
    """Six roots, three generations, one paired opportunity per generation.

    Callbacks must be deterministic, side-effect-free and versioned in the protocol.
    Resume replays the journal and never evaluates completed requests twice.
    """
    mode = protocol["policy"]
    require_text(protocol["version"], protocol["arm"], protocol["fold"])
    if (
        mode not in {"ic", "diverse", "roles"}
        or len(seeds) != 6
        or len({candidate_id(x) for x in seeds}) != 6
    ):
        raise ValueError("Expected six distinct seeds and a supported policy")
    if not all(
        number(protocol[k]) and protocol[k] >= 0 for k in ("max_drawdown_bp", "max_exposure", "cost_bp")
    ):
        raise ValueError("Missing risk constraints")
    if stamp(protocol["valuation"]) > stamp(protocol["cutoff"]) or stamp(protocol["cutoff"]) > stamp(
        store.clock()
    ):
        raise ValueError("Future protocol")
    context = {k: protocol[k] for k in CONTEXT}
    key = digest([store.task, protocol, seeds])
    budget = Budget(store.db, store.task, protocol["arm"], protocol["fold"], LIMITS, clock=store.clock)
    budget.recover()

    def log(name, kind, body, parents=()):
        # The first journaled protocol fixes the run clock across restarts.
        old = store.db.execute(
            "SELECT id,spec FROM records WHERE task=? AND key=?", (store.task, key + "/" + name)
        ).fetchone()
        if old:
            import json

            prior = json.loads(old["spec"])
            if digest(body) != digest(prior["body"]) or prior["parents"] != list(parents):
                raise ValueError("Replay drift")
            return old["id"]
        times = {k: stamp(store.clock()) for k in CLOCKS}
        times.update(disclosed=protocol["cutoff"], valued=context["valuation"])
        return store.put(key=key + "/" + name, kind=kind, body=body, times=times, parents=parents)

    source = log("protocol", "policy", {"protocol": protocol, "seeds": seeds})

    def execute(name, op, x, fn):
        return budget.run(
            name, {"run": key, "op": op, "candidate": x}, {op: 1}, lambda: fn(x), retry=retry
        )

    def evaluate(x, name, parents):
        uid = candidate_id(x)

        def checked(expr):
            meta = screen(expr)
            if not number(meta["score"]) or meta["role"] not in ROLES:
                raise ValueError("Invalid screen")
            require_text(meta["family"])
            return {k: meta[k] for k in ("score", "role", "family")}

        meta = execute(name, "expressions", x, checked)
        row = {**meta, "id": uid, "candidate": x}
        row["record"] = log(name, "lineage", row, parents)
        return row

    pool = [evaluate(s, f"seed/{i}", [source]) for i, s in enumerate(seeds)]
    seen = {r["id"] for r in pool}
    used = set()
    steps = []
    for gen in range(3):
        available = []
        for i, old in enumerate(pool):
            x = propose(old["candidate"], gen, i)
            row = evaluate(x, f"child/{gen}/{i}", [old["record"]])
            row["slot"] = i
            if row["id"] in seen:
                log(
                    f"revisit/{gen}/{i}",
                    "note",
                    {"reason": "duplicate", "id": row["id"]},
                    [row["record"]],
                )
                continue
            seen.add(row["id"])
            available.append(row)
        chosen = allocate(available, mode, gen, used)
        if not chosen:
            steps.append({"round": gen, "reason": "no_unique_child"})
            continue
        parent = pool[chosen["slot"]]
        used.add(chosen["family"])

        def checked_account(x):
            value = account(x)
            pair(value, value, protocol)
            return value

        base = execute(f"base/{gen}", "accounts", parent["candidate"], checked_account)
        test = execute(f"test/{gen}", "accounts", chosen["candidate"], checked_account)
        gain = pair(base, test, protocol)
        passed = gain > 0 and test["net_bp"] > 0
        step = {
            "round": gen,
            "parent": parent["id"],
            "child": chosen["id"],
            "change_bp": gain,
            "control": base,
            "treatment": test,
            "accepted_development": passed,
        }
        log(f"pair/{gen}", "pair", step, [parent["record"], chosen["record"]])
        if passed:
            pool[chosen["slot"]] = chosen
        steps.append(step)
    winners = [r for r in steps if r.get("accepted_development")]
    selected = max(winners, key=lambda r: r["treatment"]["net_bp"])["child"] if winners else None
    previous = store.db.execute(
        "SELECT spec FROM records WHERE task=? AND key=?", (store.task, key + "/freeze")
    ).fetchone()
    if previous:
        import json

        frozen = json.loads(previous[0])["body"]["frozen"]
    else:
        frozen = stamp(store.clock())
    plan = {
        "run": key,
        "selected": selected,
        "frozen": frozen,
        "max_drawdown_bp": protocol["max_drawdown_bp"],
        "max_exposure": protocol["max_exposure"],
        "fallback": seeds,
        "members": [r["id"] for r in pool],
    }
    log("freeze", "decision", plan, [r["record"] for r in pool])
    return {"plan": plan, "rounds": steps, "budget": budget.status(), "confirmation": gate(plan, None)}
