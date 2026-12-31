"""Immutable review corpus. This DB is never attached to the simulated research race."""

import csv
import json
from collections import Counter
from pathlib import Path

from factor_evolution.library.hs300 import read

from .base import LOCAL, LOCK, REPORT, check, digest, file_hash, identity, seal, verify_inputs
from .store import Store, classify, edge


def brain_inputs():
    root = Path("../../worldquant-brain/mining")
    files = {}
    for batch in ("o0_matched_12", "vma_profit_turn_inventory"):
        paths = list(root.glob("*/v14/" + batch))
        check(len(paths) == 1, "Ambiguous BRAIN export")
        for name in ("analysis.json", "round1.json", "round2.json", "results.csv"):
            files[batch + "/" + name] = paths[0] / name
    return files


def brain(files, store):
    results = {}
    for batch in sorted({k.split("/")[0] for k in files}):

        def path(name, batch=batch):
            return files[batch + "/" + name]

        a = read(path("analysis.json"))
        check(a["same_pool"] and not a["failures"], "Unmatched pools")
        with path("results.csv").open(encoding="utf-8-sig") as fh:
            csv_rows = {r["code"]: r for r in csv.DictReader(fh)}
        controls = [a["root"]] if "root" in a else list(a["controls"].values())
        lookup = {r["key"]: r for r in controls}
        clocks = a.get("asof", a.get("dates"))
        settings = read(path("round1.json"))["settings"]
        check(settings["region"] == "USA" and settings["universe"] == "TOP3000")
        check(len(clocks) == 2 and clocks[0] <= clocks[1] and len(csv_rows) == 12)
        for i, rows in enumerate(a["rounds"]):
            plan = read(path(f"round{i + 1}.json"))
            check(plan["settings"] == settings)
            for item, r in zip(plan["experiments"], rows, strict=True):
                code = r["code"]
                export = csv_rows[code]
                check(
                    item["key"] == r["key"]
                    and item["expression"] == r["expression"]
                    and export["alpha"] == r["alpha"]
                    and r["state"] == "done",
                    code,
                )
                parents = item["parents"]
                prior = lookup[parents[0]] if parents else None
                if prior:
                    check(prior["span"] == r["span"] and r["control"] == prior["alpha"], code)
                check(all(lookup[k]["span"] == r["span"] for k in parents), code)
                labels = []
                if r["corr_result"] == "FAIL" or (r["self_corr"] is not None and r["self_corr"] >= 0.70):
                    labels.append("pool_redundancy")
                elif r["corr_result"] != "PASS":
                    labels.append("correlation_unknown")
                if "unit" in r["warning"].lower():
                    labels.append("unit_warning")
                out = dict(
                    use="review",
                    market="USA",
                    metric="fitness",
                    settings=settings,
                    span=r["span"],
                    checked_at=r.get("checked_at"),
                    recorded_at=clocks[i],
                    same_pool=True,
                    tags=labels,
                    code=code,
                    parents=[digest(p) for p in parents],
                    formula=digest(r["expression"]),
                    corr=r["self_corr"],
                    failed=r["fail"],
                )
                for split in ("train", "test"):
                    val = r["metrics"][split]["fitness"]
                    check(abs(val - float(export[split + "_fitness"])) < 1e-8, code)
                    if prior:
                        delta = round(val - prior["metrics"][split]["fitness"], 6)
                        check(abs(delta - float(export["delta_" + split + "_fitness"])) < 1e-6, code)
                        out[split + "_parent"] = delta
                    if "root" in a:
                        out[split + "_root"] = round(val - a["root"]["metrics"][split]["fitness"], 6)
                k = digest([batch, item["key"]])
                store.put("source_event", k, out)
                store.put(
                    "edit_edge",
                    k,
                    dict(
                        parents=out["parents"],
                        child=digest(item["key"]),
                        changes=item.get("params", {}),
                        added=r.get("added"),
                        weight=r["weight"],
                        hypothesis=r["idea"],
                        code=code,
                    ),
                )
                if prior:
                    store.put("comparison", k, out)
                store.put("experience", k, dict(state="hypothesis_only", source=k, tags=labels))
                results[code] = out
                lookup[item["key"]] = r
    check(results["O09_window"]["test_parent"] == -0.09 and results["O09_window"]["test_root"] == 0.37)
    check("correlation_unknown" in results["O04_amp"]["tags"])
    check("pool_redundancy" in results["O05_earn"]["tags"])
    return results


def ledger(store):
    events = {}
    for line in Path("reports/fourth_evidence.jsonl").read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        spec = {k: v for k, v in r.items() if k not in ("recorded_at", "id")}
        check(digest(["record@1", LOCK["study"], spec]) == r["id"], "Evidence drift")
        check(not r["sealed"] and not r["inferred"] and r["source"] == "local")
        check(len(r["times"]) == 4 and all(t and t <= r["recorded_at"] for t in r["times"].values()))
        store.put("source_event", r["id"], dict(use="review", event=r))
        events[r["id"]] = r
    check(len(events) == 720 and all(p in events for r in events.values() for p in r["parents"]))
    return events


def local(store, study, events):
    d = study == "4D"
    name = "fourth" if d else "three_generations"
    report = read(Path("reports/" + name + "_v1.json"))
    status = Counter()
    pairs = {}
    attempts = []
    for fold, f in report["folds"].items():
        for arm, v in f["arms"].items():
            for i, r in enumerate(v["rounds"], 1):
                for row in r["rows" if d else "candidates"]:
                    seat = row["seat"]
                    p, c = r["before"][seat], row["child"]
                    ed = edge(p, c)
                    eid = digest(ed)
                    store.put("edit_edge", eid, ed)
                    key = f"{study}/{fold}/{arm}/{i}/{seat}"
                    ev = dict(
                        edit=eid,
                        scope=key,
                        valuation=f["valuation"],
                        use="review",
                        screen=row["screen"],
                        status=row["status"],
                        rank=row.get("rank"),
                    )
                    if d:
                        ev["allocation"] = row["allocation"]
                        check(row["allocation"] in events)
                    if row["status"] == "paired":
                        t = r["trial"]
                        check(r.get("seat", r.get("selected")) == seat)
                        if d:
                            decision = events[r["decision"]]
                            check(events[decision["parents"][0]]["body"]["packet"] == t)
                            accounts = t["keys"]
                            ev["decision"] = r["decision"]
                        else:
                            accounts = [f["train"][k] for k in (p["plan_id"], c["plan_id"])]
                        pair = dict(
                            use="review",
                            study=study,
                            market="CN",
                            unit="bp/day",
                            cost_bp=5,
                            task=report["study"],
                            fold=fold,
                            end=f["valuation"],
                            seat=seat,
                            edit=eid,
                            parent=p["plan_id"],
                            child=c["plan_id"],
                            accounts=accounts,
                            anchor="mix" if d else "cap02",
                            parent_gain=t["parent"]["net"],
                            anchor_gain=t["anchor"]["net"],
                            gross=t["parent"]["gross"],
                            cost=t["parent"]["cost"],
                            reasons=t["reasons"],
                            accepted=not t["reasons"],
                        )
                        k = digest([study, fold, p["plan_id"], c["plan_id"]])
                        store.put("comparison", k, pair)
                        store.put(
                            "experience", k, dict(state="local_review", labels=classify(pair), source=k)
                        )
                        pairs[k] = pair
                        ev.update(comparison=k, status="accepted" if pair["accepted"] else "rejected")
                    status[ev["status"]] += 1
                    attempts.append(ev)
                    store.put("choice_log", key, ev)
                    if not d:
                        store.put("source_event", key, ev)
    return dict(
        attempts=len(attempts),
        status=dict(status),
        unique=len(pairs),
        admitted=sum(x["accepted"] for x in pairs.values()),
    )


def main(args):
    verify_inputs()
    files = {} if args.no_brain else brain_inputs()
    spec = identity("store", "ingest") | dict(inputs={k: file_hash(v) for k, v in files.items()})
    uid = digest(spec)
    root = LOCAL / "review" / uid[:20]
    if args.verify:
        check((root / "summary.json").exists(), "No prior ingestion")
    root.mkdir(parents=True, exist_ok=True)
    store = Store(root / "review.sqlite3")
    events = ledger(store)
    reviews = {s: local(store, s, events) for s in ("4C", "4D")}
    check([reviews[s]["unique"] for s in reviews] == [18, 17])
    check(reviews["4D"]["status"]["unfunded"] == 180)
    extra = brain(files, store) if files else {}
    # Realized holdout contrasts stay in the review-only database.
    import pandas as pd

    x = pd.read_csv("reports/fourth_attribution.csv", index_col="signal").loc["2025-01-01":]
    repair = dict(
        use="review",
        metric="net_bp",
        seat="CN02",
        split="2025",
        peer="same_scale",
        parent_gain=float((x.signal_net_bp - x.parent_net_bp).mean()),
        anchor_gain=float((x.signal_net_bp - x.prior_net_bp).mean()),
    )
    check(repair["parent_gain"] > 0 > repair["anchor_gain"])
    store.put("comparison", "CN02/review", repair)
    store.put(
        "experience", "CN02/review", dict(source="CN02/review", labels=["repair_only"], state="review")
    )
    stats = store.verify()
    out = dict(spec=spec, uid=uid, review=reviews, counts=stats, brain=extra, cn02=repair)
    seal(root / "summary.json", out)
    seal(REPORT / ("review-" + uid[:20] + ".json"), out)
    store.close()
    print(root, reviews, stats)
