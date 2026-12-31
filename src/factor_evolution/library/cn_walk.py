"""Same-budget historical replay of localized populations. No test feedback into selection."""

from contextlib import closing
from pathlib import Path

from ..evaluation.incremental import compare, simulate, summary
from ..expression.contracts import digest
from ..expression.research import file_hash
from .budget import Budget
from .cn_seed import build_choices, screen, splits
from .hs300 import read, write
from .population import rank_ic
from .portfolios import recipe, render
from .race import shortlist, winner
from .records import connect
from .study import persist

LIMITS = {"expressions": 24, "accounts": 6}


def shortlist_fold(members, values):
    if len(set(members)) != 6 or "cap02" in members:
        raise ValueError("Invalid cohort")
    ranked = [(values(k, n), k, n) for k in members for n in (1, 3, 10)]
    if any(x[0] is None for x in ranked):
        raise ValueError("Incomplete development IC")
    selected = shortlist(ranked)
    if len(selected) != 3:
        raise ValueError("Missing trial")
    return sorted(ranked, reverse=True), selected


def fit_fold(data, paths, choice, cut, name, db, uid):
    ids = data["ids"]
    mask = data["mask"].iloc[:cut]
    scores = {ids[k]: x.iloc[:cut] for k, x in data["scores"].items()}
    labels = data["label"].iloc[:cut]
    anchor = scores[ids["cap02"]]
    ic0 = rank_ic(anchor, labels).iloc[60:]
    control = simulate(data, anchor.reindex(data["mask"].index), 60, cut, uid + name)
    persist(paths / "fit_control", control)
    values = {}
    trials = {}

    def plan(k, n):
        return recipe([ids["cap02"], ids[k]], window=n)

    def score(k, n):
        return render(plan(k, n), scores, mask)

    def ic(k, n):
        if (k, n) not in values:
            diff = rank_ic(score(k, n), labels).iloc[60:] - ic0
            values[k, n] = float(diff.mean()) if diff.count() >= 0.8 * len(ic0) else None
        return values[k, n]

    def trial(k, n):
        if (k, n) not in trials:
            x = score(k, n).reindex(data["mask"].index)
            account = simulate(data, x, 60, cut, uid + name)
            persist(paths / "fit" / f"{k}_{n}", account, x)
            net = account.daily.net_bp - control.daily.net_bp
            trials[k, n] = {
                "parent": k,
                "window": n,
                "net": float(net.mean()),
                "plan": plan(k, n),
                "gross": float((account.daily.gross_bp - control.daily.gross_bp).mean()),
            }
        return trials[k, n]

    result = {}
    for arm, rec in choice["policies"].items():
        members = rec["members"]
        meter = Budget(db, uid, arm, name, LIMITS)

        def train(members=members):
            ranked, pairs = shortlist_fold(members, ic)
            rows = [trial(k, n) for k, n in pairs]
            return {
                "ranked": ranked,
                "trials": rows,
                "winner": winner(rows),
                "basket": recipe([ids[k] for k in members], op="basket"),
            }

        decision = meter.run("select", {"members": members, "cut": cut}, LIMITS, train)
        result[arm] = dict(**decision, budget=meter.status())
    return result, {"fit_variants": len(trials), "screen_variants": len(values)}


def test_fold(data, paths, fit, start, stop, context):
    ids = data["ids"]
    scores = {ids[k]: x.iloc[:stop] for k, x in data["scores"].items()}
    mask = data["mask"].iloc[:stop]

    def replay(plan, folder):
        x = render(plan, scores, mask) if plan else scores[ids["cap02"]]
        x = x.reindex(data["mask"].index)
        a = simulate(data, x, start, stop, context)
        persist(paths / folder, a, x)
        ic = rank_ic(x.iloc[start:stop], data["label"].iloc[start:stop])
        return a, float(ic.mean())

    base, _ = replay(None, "base")
    for n in (3, 10):
        replay(recipe([ids["cap02"]] * 2, window=n), f"self{n}")
    rows = {}
    for arm, r in fit.items():
        plan = r["winner"]["plan"] if r["winner"] else None
        a, ic = replay(plan, arm + "/selected")
        b, bic = replay(r["basket"], arm + "/basket")
        rows[arm] = {
            "fit": r,
            "selected": compare(base, a),
            "selected_ic": ic,
            "basket": summary(b.daily),
            "basket_ic": bic,
        }
    return rows


def walk():
    data, root, cfg, cache = screen()
    choices = build_choices(cfg, cache, data["ids"])
    source = Path(__file__)
    versions = {
        p.name: file_hash(p)
        for p in (
            source,
            source.with_name("portfolios.py"),
            source.with_name("budget.py"),
            source.with_name("records.py"),
        )
    }
    uid = digest([cache["key"], versions, choices, data["task"].id])
    out = root / uid[:16]
    out.mkdir(exist_ok=True)
    path = out / "walk.json"
    if path.exists():
        doc = read(path)
        if (
            doc["uid"] != uid
            or doc["choices"] != choices
            or digest(doc["folds"]) != doc["results_hash"]
        ):
            raise ValueError("Input drift")
        return out, doc
    result = {}
    counts = {}
    days = data["mask"].index
    with closing(connect(out / "budget.sqlite3")) as db:
        for name, (cut, start, stop) in splits(days).items():
            if start is None:
                continue
            info = choices[name]
            if days[cut + 1] >= days[start] or str(days[cut + 1].date()) != info["valuation"]:
                raise ValueError("Leakage")
            folder = out / name
            fit, counts[name] = fit_fold(data, folder, info, cut, name, db, uid)
            write(folder / "decision.json", fit)
            result[name] = test_fold(data, folder, fit, start, stop, uid + name)
            print(
                name,
                [
                    (
                        k,
                        v["fit"]["winner"] and v["fit"]["winner"]["parent"],
                        round(v["selected"]["net"], 4),
                    )
                    for k, v in result[name].items()
                ],
                flush=True,
            )
    doc = {
        "uid": uid,
        "versions": versions,
        "choices": choices,
        "counts": counts,
        "folds": result,
        "results_hash": digest(result),
        "config": cfg,
        "screen_key": cache["key"],
        "snapshot": data["task"].snapshot,
        "ids": data["ids"],
    }
    doc["files"] = {
        p.relative_to(out).as_posix(): file_hash(p)
        for p in out.glob("*/*")
        if p.name == "decision.json"
    }
    doc["files"].update({p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob("*.parquet")})
    write(path, doc)
    return out, doc
