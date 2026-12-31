"""Deterministic allocation, without labels, accounts, historical winners or look-ahead."""

from ..expression.contracts import digest


def allocate(table, policy):
    if policy not in ("P1", "P2", "family"):
        raise ValueError("Unknown allocation rule")
    if table["identity"] != digest({k: v for k, v in table.items() if k != "identity"}):
        raise ValueError("Candidate drift")

    def tie(x):
        return x["parent"], x["window"]

    usable = sorted(
        [r for r in table["rows"] if r["delta_ic"] is not None], key=lambda x: (-x["delta_ic"], tie(x))
    )
    stats = {
        r["key"]: {"ic_rank": None, "steps": [], "selected": False, "reason": "insufficient_ic"}
        for r in table["rows"]
    }
    for i, r in enumerate(usable):
        stats[r["key"]].update(ic_rank=i + 1, reason="below_budget_cut")
    schedule = {
        "P1": ["prediction"] * 3,
        "P2": ["prediction", "execution", "exploration"],
        "family": ["family"] * 3,
    }[policy]
    selected = []
    used = set()
    for purpose in schedule:
        pool = [r for r in usable if r["parent"] not in used]
        if not pool:
            break
        fallback = False
        metric = {}
        blocked = {}
        for r in pool:
            key = r["key"]
            if purpose == "execution":
                if r["delta_ic"] < 0 or r["common_delta_ic"] is None or r["common_delta_ic"] < 0:
                    blocked[key] = "negative_or_unknown_ic"
                elif r["delta_turn"] is None or r["delta_turn"] >= 0:
                    blocked[key] = "no_turnover_saving"
                else:
                    metric[key] = r["delta_turn"]
            elif purpose == "exploration":
                values = [
                    table["corr"][key][k]["abs_rho"] for k in ["cap02", *[s["key"] for s in selected]]
                ]
                if None in values:
                    blocked[key] = "unknown_similarity"
                else:
                    metric[key] = max(values)
            elif purpose == "family" and any(s["family"] == r["family"] for s in selected):
                blocked[key] = "family_used"
            else:
                metric[key] = -r["delta_ic"]
        active = [r for r in pool if r["key"] in metric]
        if not active:
            active = pool
            fallback = True
        else:
            active.sort(key=lambda x: (metric[x["key"]], tie(x)))
        ranks = {r["key"]: i + 1 for i, r in enumerate(active)}
        chosen = active[0]
        for r in table["rows"]:
            k = r["key"]
            reason = (
                "already_allocated"
                if r["parent"] in used
                else ("insufficient_ic" if r["delta_ic"] is None else blocked.get(k, "lower_rank"))
            )
            if k == chosen["key"]:
                reason = "p1_fallback" if fallback else "best_eligible"
            stats[k]["steps"].append(
                {
                    "purpose": purpose,
                    "rank": ranks.get(k),
                    "priority": metric.get(k),
                    "reason": reason,
                    "fallback": fallback,
                }
            )
        stats[chosen["key"]].update(selected=True, reason="p1_fallback" if fallback else purpose)
        used.add(chosen["parent"])
        selected.append(
            {
                "key": chosen["key"],
                "family": chosen["family"],
                "purpose": purpose,
                "fallback": fallback,
                "parent": chosen["parent"],
                "window": chosen["window"],
            }
        )
    for r in usable:
        record = stats[r["key"]]
        if not record["selected"] and r["parent"] in used:
            record["reason"] = "other_window_chosen"
    return {
        "table_id": table["identity"],
        "strategy": policy,
        "selected": selected,
        "candidates": stats,
    }
