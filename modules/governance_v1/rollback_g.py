"""Post-hoc stress: inherit a non-default policy and measure removal on the same real offers."""

import pandas as pd
from api_g import O
from engine_g import old, transfer
from inputs_e import check, read
from learn_f import E
from policy_g import PREV, Gate, advantages
from study_g import SAMPLES, compact, write


def stress():
    trace = read(O / "history.json")
    opts = pd.read_csv(O / "proposals_eval.csv")
    opts = opts[opts["mode"] == "joint"].set_index(["rep", "t", "seat"])
    choices = {v["t"]: {"anchor": ("anchor", 0.0)} for v in PREV}
    events = []
    for j in range(3):
        hist = [h for h in trace if h["mode"] == "joint" and h["rep"] == j]
        for m in [1, 2]:
            g = Gate()
            g.live = m
            for i, h in enumerate(hist):
                day = PREV[i]["day"]
                q, action = g.step(advantages(hist[:i], day))
                events.append(dict(rep=j, t=h["t"], signal=day, initial=m, event=action, active=q))
                for branch, k in [("hold", m), ("protect", q)]:
                    pick = h["pick"][k]
                    choices[h["t"]][f"{branch}{m}r{j}"] = (
                        (opts.at[(j, h["t"], pick), "formula"], 1.0) if pick else ("anchor", 0.0)
                    )
    plans, aliases = compact(choices)
    clock = pd.read_csv(E / "old_signals.csv").set_index("signal")
    report = []
    for s in SAMPLES:
        d = old(choices, clock, plans) if s == "hs300" else transfer(choices, clock, plans, s)
        nets = d.groupby("arm").net_bp.sum()
        for j in range(3):
            for m in [1, 2]:
                for weight in (10, 25):
                    keep = nets[aliases[f"hold{m}r{j}"] + str(weight)]
                    guarded = nets[aliases[f"protect{m}r{j}"] + str(weight)]
                    report.append(
                        dict(
                            sample=s,
                            rep=j,
                            initial=m,
                            w=weight,
                            hold=keep,
                            rollback=guarded,
                            delta=guarded - keep,
                        )
                    )
        check(len(d) > 0)
    x = pd.DataFrame(events)
    out = pd.DataFrame(report)
    write("rollback_events", x)
    write("rollback_stress", out)
    print(x[x.event == "rollback"].to_string(index=False))
    print(
        out[out.w == 10].groupby(["sample", "initial"])[["hold", "rollback", "delta"]].mean().round(2)
    )
