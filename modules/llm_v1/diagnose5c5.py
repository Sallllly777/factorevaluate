"""Post-selection attribution only. Links independent trials to actual continuous accounts."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path("reports/llm_v1/study5c5")


def analyze(sample):
    home = ROOT / sample
    manifest = json.loads((home / "manifest.json").read_bytes())

    def rows(k):
        p = home / (k + ".csv")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest["files"][p.name]
        with p.open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    memory = rows("memory")
    candidates = rows("scores")
    periods = {z["period"]: z for z in rows("periods")}
    chosen = {(z["period"], z["arm"]): z for z in rows("choices") if z["method"] == "Mix"}
    actions = []
    trends = []
    stats = []
    for arm in ("R", "RM", "LM"):
        decisions = [v for (_, k), v in chosen.items() if k == arm]
        actual = []
        for q in decisions:
            t = q["period"]
            current = [v for v in memory if v["arm"] == arm and v["period"] == t]
            use = q["keys"].split("|") if q["keys"] else []
            for v in current:
                score = next(
                    s
                    for s in candidates
                    if s["arm"] == arm and s["period"] == t and s["key"] == v["child"]
                )
                actual.append(
                    dict(
                        **v,
                        generation=v["child"].count("/"),
                        selected=v["child"] in use,
                        positive=float(v["buffer_bp"]) > 0,
                        gain=float(v["parent_bp"]) > 0,
                        reason=score["veto"],
                        value=float(score["robust"])
                        + float(score["shift"])
                        + 0.6 * float(score["prior"]),
                    )
                )
            p = periods[t]

            def net(k, p=p):
                return float(p[k]) - float(p["Buffer"])

            trends.append(
                dict(
                    period=t,
                    arm=arm,
                    state=q["state"],
                    n=q["n"],
                    keys=q["keys"],
                    weights=q["weights"],
                    terminal=current[-1]["child"],
                    terminal_selected=current[-1]["child"] in use,
                    terminal_bp=net("Terminal_" + arm),
                    deployed_bp=net("Mix_" + arm),
                    vs_first=net("Terminal_" + arm) - net("First_" + arm),
                )
            )
        actions.extend(actual)
        new = [x for x in actual if x["generation"] > 1]
        deployed = [x for x in new if x["selected"]]
        steps = [x for x in trends if x["arm"] == arm]
        one = dict(
            arm=arm,
            edits=len(actual),
            unique=len(set(x["child"] for x in actual)),
            later=len(new),
            profitable=sum(x["positive"] for x in new),
            beat_parent=sum(x["gain"] for x in new),
            selected=len(deployed),
            profitable_selected=sum(x["positive"] for x in deployed),
            terminal_kept=sum(x["terminal_selected"] for x in steps),
            active=sum(int(x["n"]) > 0 for x in decisions),
            multiple=sum(int(x["n"]) > 1 for x in decisions),
            carry=sum(int(x["old"]) for x in decisions),
            slots=sum(int(x["n"]) for x in decisions),
            mean_weight=mean(float(x["total"]) for x in decisions),
        )
        stats.append(one)
        print(sample, one)
        if arm == "LM":
            print("Market states", Counter(z["state"] for z in steps))
            for z in steps:
                print(
                    z["period"],
                    z["state"],
                    z["terminal"],
                    z["keys"] or "KEEP",
                    round(z["terminal_bp"], 1),
                    round(z["deployed_bp"], 1),
                )
    for name, x in (("edits", actions), ("transfer", trends), ("efficiency", stats)):
        with (home / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=x[0].keys())
            w.writeheader()
            w.writerows(x)


if __name__ == "__main__":
    for sample in sys.argv[1:]:
        analyze(sample)
