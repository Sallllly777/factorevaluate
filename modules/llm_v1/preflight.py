"""5C.0 offline interface fixtures. No model client, held-out performance or deployment."""

import json
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def prices(cfg):
    require(
        not cfg["enabled"]
        and all(cfg[k] == 0 for k in ("call_limit", "token_limit", "micro_cny_limit")),
        "offline only",
    )
    plan = cfg["roles"].values()
    n = sum(x[0] for x in plan)
    inp = sum(x[0] * x[1] for x in plan)
    out = sum(x[0] * x[2] for x in plan)
    quotes = {}
    for model, rate in cfg["rates_per_million"].items():
        lines = {}
        for k, v in rate.items():
            if isinstance(v, list):
                a, b = map(Decimal, v)
                lines[k] = str((a * inp + b * out) / Decimal(1000000))
        quotes[model] = dict(currency=rate["currency"], list_price_only=lines)
    return dict(planned_calls=n, input_ceiling=inp, output_ceiling=out, quotes=quotes)


def gate(rounds):
    decisions = []
    for t in rounds:
        p = t["pair"]
        if not p["accepted"]:
            continue
        r = next(x for x in t["rows"] if x["seat"] == t["seat"])
        receipt = r["receipt"]
        require(
            p["child"] == r["child"]["plan_id"] and p["end"] == t["query"]["end"], "clock / identity"
        )
        require(set(receipt["support"] + receipt["counter"]) <= set(t["visible"]), "invisible evidence")
        # Exploratory comparator. No statistical generalization from two opportunities.
        action = "keep" if receipt["state"] == "conflict" else "pass_to_existing_gate"
        decisions.append(
            dict(
                seat=t["seat"], g=p["g"], signs=receipt["signs"], state=receipt["state"], action=action
            )
        )
    return decisions


def probe(data, src, cut):
    from fourth.evolve import seed_node
    from fourth.portfolio import Panel

    from factor_evolution.library.registry import Library
    from factor_evolution.library.study import panel_hash
    from factor_evolution.search.contracts import START
    from factor_evolution.search.generations.materialize import Market, evaluate
    from factor_evolution.search.seeds import load_seeds

    market = Market(data)
    panel = Panel(data, cut)
    seeds = load_seeds(src, "24H1", src["choices"]["24H1"]["valuation"])
    # All three edits are handwritten test fixtures, not model outputs.
    fixtures = {
        "AV": ([1, 0], "ts_rank", 20),
        "CN08": ([0], "ts_decay_linear", 5),
        "CN02": ([0, 0], "ts_zscore", 20),
    }
    report = []
    with Library(":memory:", data["task"]) as lib:
        for seed in seeds:
            name = seed["alias"]
            if name not in fixtures:
                continue
            print("Materializing", name, flush=True)
            parent = seed_node(lib, seed, panel)
            path, op, w = fixtures[name]
            old = parent["tree"]
            for pos in path:
                old = old["args"][pos]
            if name == "CN02":
                require(old["op"] == "ts_std", "unexpected CN02")
                old_input = old["args"][0]
            else:
                old_input = old
            new = dict(op=op, version=1, args=[old_input, w])
            plan = lib.assemble(parent["id"], [dict(path=path, value=new)])
            require(
                not plan.stateful and plan.root.history <= 80 and plan.root.digest != parent["id"],
                "plan",
            )
            node = dict(formula=plan.root.tree(), id=plan.root.digest, history=plan.root.history)
            values = evaluate(market, data, node, cut)
            mask = panel.mask.iloc[START:]
            require(values.index[-1] < data["mask"].index[cut], "future leakage")
            coverage = float(values.iloc[START:].notna().to_numpy().sum() / mask.to_numpy().sum())
            common = panel.scores[parent["id"]].iloc[START:]
            different = (values.iloc[START:] - common).abs().gt(1.0e-10)
            require(different.any().any(), "unchanged ranks")
            report.append(
                dict(
                    parent=name,
                    path=path,
                    op=op,
                    window=w,
                    history=node["history"],
                    coverage=coverage,
                    rank_changed_days=int(different.any(axis=1).sum()),
                    observed_days=len(mask),
                    formula_id=node["id"],
                    signal_id=panel_hash(values),
                )
            )
    require(len(report) == 3, "missing fixture")
    return report


def main():
    from fe_memory import race
    from fe_memory.base import digest, inputs

    cfg = json.loads((HERE / "pilot.json").read_text(encoding="utf8"))
    result = prices(cfg)
    print("Validating the offline baseline", flush=True)
    data, src, cal = inputs()
    grid = race.catalog()
    origin = race.home(grid)
    uid = digest(race.spec(grid))
    require(uid.startswith("4bd90eb1d35c923e6f24"), "review version changed")
    evidence = {}
    for fold in cal:
        entry = json.loads((origin / fold / "loop/R1.json").read_text(encoding="utf8"))
        evidence[fold] = gate(entry["rounds"])
    require(sum(map(len, evidence.values())) == 2, "regression")
    details = dict(
        phase=cfg["phase"],
        research_api_calls=0,
        actual_model_paid_cny="0",
        training_cutoff=src["choices"]["24H1"]["valuation"],
        source=uid,
        exploratory_veto=evidence,
        training_only_fixtures=probe(data, src, cal["24H1"][0]),
        tariff_scenarios=result,
    )
    path = Path("reports/llm_v1/preflight.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    encoded = json.dumps(details, indent=2, ensure_ascii=False, allow_nan=False)
    if path.exists():
        require(json.loads(path.read_text(encoding="utf8")) == details, "fixture drift")
    else:
        path.write_text(encoded, encoding="utf8")
    print(encoded)


if __name__ == "__main__":
    refused = install()
    main()
    require(not refused, "unexpected offline action")
