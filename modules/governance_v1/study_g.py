"""Equal-cap replay, no selection across replicate ledgers."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from api_g import D, O, audit, jobs
from engine_g import old, transfer
from freeze_f import sha
from grammar_f import tree
from inputs_e import Engine, check
from learn_f import BASE, METHODS, E, analyze, summarize
from live_f import publish
from policy_g import PREV, SETS, F, Gate, advantages, shape, slate

SAMPLES = ["hs300", "old400", "mid400", "tail400"]


def write(k, d):
    p = O / (k + ".csv")
    b = d.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    if not p.exists():
        p.write_bytes(b)
    check(p.read_bytes() == b, k)


def recipes():
    return [
        (mode, j)
        for mode in SETS + ["cached", "one"]
        for j in (range(3) if mode in ("joint", "llm", "explore") else [-1])
    ]


def key(mode, j):
    return mode + (str(j) if j >= 0 else "")


def learn(proposals):
    prior = defaultdict(list)
    seen = defaultdict(Counter)
    gates = defaultdict(Gate)
    current = ""
    trace = []
    options = []
    picks = {}
    switches = []
    last = {}
    for i, r in enumerate(PREV):
        t = r["t"]
        day = r["day"]
        if current != t[:2]:
            current = t[:2]
            e = Engine("dev" if current == "25" else "test")
        a, b = [e.folds[t][k] for k in ["first", "stop"]]
        check(str(e.m.days[a].date()) == day)
        mask = e.pack.p.mask
        ret = e.pack.fields["returns"]
        context = (ret.iloc[a - 302 : b], mask.iloc[a - 302 : b], mask.to_numpy(bool))
        lag = BASE.reindex(e.m.days[a - 122 : a - 2].strftime("%Y-%m-%d"))
        check(lag.valuation.dropna().max() < day)
        cache = {}
        picks[t] = {"anchor": ("anchor", 0.0)}
        for mode, j in recipes():
            name = key(mode, j)
            history = prior[name]
            ans = proposals[3 * (i - 1) + j] if i and j >= 0 else {}
            priority = jobs()[i - 1]["priority"] if i else 0
            if mode in ("cached", "one"):
                pg = slate("rule", i, {}, seen[name], priority)
                mem = slate("memory", i, {}, seen[name], priority)
                q = [v for v in mem if v[0] == 5 and v[1] != pg[0][1]] if pg else []
                candidates = pg[:1] if mode == "one" else (pg[:1] + q[:1] if q else pg)
            else:
                candidates = slate(mode, i, ans, seen[name], priority)
            check(len(candidates) <= 2 and len(set(v[1] for v in candidates)) == len(candidates))
            hist = analyze(
                e, t, a, b, [(k, s) for k, s, _ in candidates], context, lag.net_bp.values, cache
            )
            for idx, (family, formula, source) in enumerate(candidates, 1):
                form = shape(tree(formula))
                q = hist["trials"][idx - 1]
                x = cache[formula][2]
                y = cache[candidates[0][1]][2]
                cos = (
                    float(np.sum(x * y) / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-9))
                    if idx == 2
                    else None
                )
                options.append(
                    dict(
                        t=t,
                        mode=mode,
                        rep=j,
                        seat=idx,
                        family=family,
                        formula=formula,
                        shape=form,
                        source=source,
                        eligible=q["eligible"],
                        cosine=q["cosine"],
                        pair_cos=cos,
                        prior_count=seen[name][form],
                        review=q["review"],
                        forward_vs_anchor=sum(hist["reward"][idx]),
                    )
                )
                seen[name][form] += 1
            diffs = advantages(history, day)
            method, event = gates[name].step(diffs)
            fast = summarize(history, day)[2]
            for label, which, action in [
                ("fixed", 0, "fixed"),
                ("fast", fast, "adaptive"),
                ("gate", method, event),
            ]:
                m = name + "_" + label
                pick = hist["pick"][which]
                base = hist["pick"][0]
                k, f, source = candidates[pick - 1] if pick else (0, "anchor", "anchor")
                picks[t][m] = (f, float(bool(pick)))
                delta = sum(hist["reward"][pick]) - sum(hist["reward"][base])
                trace.append(
                    dict(
                        t=t,
                        day=day,
                        known=r["known"],
                        mode=mode,
                        rep=j,
                        policy=label,
                        method=METHODS[which],
                        event=action,
                        slots=3,
                        used=1 + len(candidates),
                        switched=int(which != last.get(m, 0)),
                        override=int(pick != base),
                        harm=int(delta < -1e-7),
                        gain=int(delta > 1e-7),
                        delta=delta,
                        selected=f,
                        source=source,
                        family=k,
                        stable_obs=len(diffs[1]),
                        short_obs=len(diffs[2]),
                    )
                )
                last[m] = which
            history.append(hist)
            switches.append(
                dict(
                    t=t,
                    mode=mode,
                    rep=j,
                    marks=hist["marks"],
                    reward=hist["reward"],
                    pick=hist["pick"],
                    method=method,
                    event=event,
                )
            )
        print(t, len(cache), flush=True)
    return picks, pd.DataFrame(trace), pd.DataFrame(options), switches


def compact(picks):
    # One execution for exact same whole-history formula paths. No duplicate portfolio gets a second vote.
    refs = {}
    aliases = {}
    for k in next(iter(picks.values())):
        history = tuple(x[k] for x in picks.values())
        aliases[k] = refs.setdefault(history, k)
    plans = {k + str(w): (k, w) for k in refs.values() for w in (10, 25)}
    return plans, aliases


def aliases_meta(aliases):
    out = []
    for mode, j in recipes():
        for method in ("fixed", "fast", "gate"):
            for w in (10, 25):
                out.append(
                    dict(
                        mode=mode,
                        rep=j,
                        policy=method,
                        weight=w,
                        arm=aliases[key(mode, j) + "_" + method] + str(w),
                    )
                )
    return pd.DataFrame(out)


def compare_reference(sample, d, aliases):
    if sample not in SAMPLES[:2]:
        return
    ref = pd.read_csv(F / ("hs300_daily.csv" if sample == "hs300" else "new400_daily.csv"))
    for name, j in [
        ("rule_fixed", "rule"),
        ("rule_fast", "rule_update"),
        ("memory_fixed", "evolve_static"),
        ("memory_fast", "evolve"),
    ]:
        for w in ("10", "25"):
            a = d[d.arm == aliases[name] + w]
            b = ref[ref.arm == j + w]
            check(
                a.signal.tolist() == b.signal.tolist()
                and np.allclose(a.net_bp, b.net_bp, rtol=0, atol=1e-6),
                (name, w, sample),
            )


def study(cmd):
    check(cmd in ("run", "verify", "report"))
    props, bill = audit()
    check(len(bill["balance"]) == 1)
    publish(O / "billing.json", bill)
    publish(O / "proposals.json", props)
    if cmd != "report":
        picks, tr, opts, history = learn(props)
        plans, aliases = compact(picks)
        write("decisions", tr)
        write("proposals_eval", opts)
        publish(O / "history.json", history)
        publish(D / "picks.json", picks)
        write("mapping", aliases_meta(aliases))
        clock = pd.read_csv(E / "old_signals.csv").set_index("signal")
        for s in SAMPLES:
            print("start", s, len(plans), flush=True)
            d = old(picks, clock, plans) if s == "hs300" else transfer(picks, clock, plans, s)
            compare_reference(s, d, aliases)
            write(s + "_daily", d)
        publish(
            O / "run.json",
            dict(
                hashes={
                    p.name: sha(p)
                    for p in sorted(Path(__file__).parent.glob("*.py"))
                    if p.stem in ["study_g", "engine_g", "policy_g", "api_g", "extra_g"]
                },
                inputs=sha(D / "picks.json"),
            ),
        )
    if cmd != "run":
        from results_g import report

        report()
