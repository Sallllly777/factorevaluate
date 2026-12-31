"""Paired full-book replay and independent transferred sleeve with the frozen 5E clock."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from audit_f import audit
from bank56 import drawdown
from freeze_f import sha
from inputs_e import ROOT, check, read
from learn_f import BASE, METHODS, NAMES, SLATE, D, E, O, spec, summarize, target
from live_f import publish
from report57 import paired
from rules_e import orders
from run_e import panel_chunks, record, save_daily, simulate, targets, tasks

from factor_evolution.evaluation.replay import rebalance

ARMS = ["anchor", *NAMES, "guard"]
PLANS = {k + str(w): (k, w) for w in [10, 25] for k in ARMS}


def select(logs):
    selected = {}
    trace = []
    trials = []
    for i, row in enumerate(logs):
        t = row["t"]
        check(row["known"] < row["day"] and SLATE[i] == t)
        selected[t] = {"anchor": ("anchor", 0.0)}
        for k, h in row["groups"].items():
            if not i:
                continue
            for j, c in enumerate(h["trials"], 1):
                trials.append(
                    dict(
                        t=t,
                        source=k,
                        slot=j,
                        family=c["family"],
                        formula=c["formula"],
                        eligible=c["eligible"],
                        cosine=c["cosine"],
                        review_mean_bp=c["review"],
                        after_bp=sum(h["reward"][j]),
                        picked=h["pick"][0] == j,
                        updated=h["pick"][h["method"]] == j,
                    )
                )
        for arm in NAMES:
            origin = arm.split("_")[0]
            h = row["groups"][origin]
            s = row["selected"][arm].copy()
            if arm == "rule_update":
                _, _, idx, _ = summarize([v["groups"]["rule"] for v in logs[1:i]], row["day"])
                pos = h["pick"][idx]
                s = dict(
                    index=pos,
                    method=METHODS[idx],
                    formula=h["trials"][pos - 1]["formula"] if pos else "anchor",
                )
            if i == 0:
                s = dict(index=0, method="loss", formula="anchor")
            chosen = s["index"]
            family = h["families"][chosen - 1] if chosen else 0
            selected[t][arm] = (s["formula"], float(bool(chosen)))
            trace.append(
                dict(
                    t=t,
                    arm=arm,
                    day=row["day"],
                    known=row["known"],
                    slots=3,
                    valid=len(h["trials"]) if i else 0,
                    priority=row["priority"] if origin == "evolve" else None,
                    family=family,
                    diagnosis=str(row["diag"]),
                    **s,
                )
            )
            if arm == "evolve":
                ok = any(x[0] == family and x[2] > 0 for x in row["memory"])
                selected[t]["guard"] = (s["formula"], 0.3 if ok else 0.0)
    return selected, pd.DataFrame(trace), pd.DataFrame(trials)


def paths(r, mask, a, b, choice):
    cache = {}

    def signal(formula):
        if formula not in cache:
            cache[formula] = target(formula, r.iloc[a - 302 : b], mask.iloc[a - 302 : b])[302:]
            check(np.isfinite(cache[formula]).all())
        return cache[formula]

    z = signal("anchor")
    return {k: (1 - v) * z + v * signal(f) for k, (f, v) in choice.items()}


def old(picks, clock):
    daily = []
    rows = {r["t"]: r for r in read(ROOT / "matched.json")["records"]}
    for e, slots in panel_chunks("old", rows, BASE):
        tape = targets("old", e, slots, rows, tasks())
        mask = e.pack.p.mask
        books = {k: {} for k in PLANS}
        for t, _ in slots:
            a, b = [e.folds[t][k] for k in ("first", "stop")]
            on = clock.loc[e.m.days[a:b].strftime("%Y-%m-%d")].fixed.to_numpy(bool)
            check((t in picks) == (not on[0]))
            z = paths(e.pack.fields["returns"], mask, a, b, picks[t]) if t in picks else {}
            for arm, (k, w) in PLANS.items():
                raw = (
                    np.where(on[:, None], tape[t]["base"], w * 0.01 * z[k])
                    if z
                    else np.where(on[:, None], tape[t]["lm"], 0.0)
                )
                y = simulate(e, t, raw, mask.to_numpy(bool), books[arm])
                save_daily(daily, e, t, arm, y)
    df = pd.DataFrame(daily)
    orig = pd.read_csv(E / "old_daily.csv")
    for k, j in [("anchor10", "lm_fixed_hedge10"), ("anchor25", "lm_fixed_momentum")]:
        u, v = df[df.arm == k], orig[orig.arm == j]
        check(u.signal.tolist() == v.signal.tolist())
        for col in ["gross_bp", "net_bp", "traded", "gross_position"]:
            check(np.allclose(u[col], v[col], rtol=0, atol=1e-6), col)
    return df


def transfer(picks, clock, trials, exclusion=None):
    p = D / "external.npz"
    check(sha(p) == spec()["external"]["sha"])
    with np.load(p, allow_pickle=False) as f:
        z = dict(f)
    days = pd.DatetimeIndex(pd.to_datetime(z["days"], format="%Y%m%d"))
    r = pd.DataFrame(z["ret"], index=days)
    if exclusion is not None:
        remove = exclusion(days, z["names"])
        check(remove.shape == z["mask"].shape)
        z["mask"] &= ~remove
    mask = pd.DataFrame(z["mask"], index=days)
    stub = SimpleNamespace(folds={}, m=SimpleNamespace(days=days))

    def run(ix, raw, before, tail):
        o, tail = orders(raw, tail, z["mask"][ix])
        obs = []
        stale = []
        for i, goal in zip(ix, o, strict=True):
            d = i + 1
            pos, up, dn = rebalance(before, np.where(z["st"][d], 0, goal), z["buy"][d], z["sell"][d])
            after = pos * z["growth"][d + 1]
            gross = (after - pos).sum() * 1e4
            trade = abs(pos - before).sum()
            stale.append(abs(pos[z["last"] < d]).sum())
            obs.append((gross, trade, gross - 5 * trade, up.sum(), dn.sum(), abs(pos).sum()))
            before = after
        fields = ["gross", "traded", "net", "up", "down", "gross_position"]
        return dict(zip(fields, np.array(obs).T, strict=True)), before, tail, stale

    books = {}
    daily = []
    fwd = {}
    for t, block in BASE[BASE.period >= SLATE[0]].groupby("period", sort=False):
        ix = days.get_indexer(block.index)
        check(
            ix.min() >= 302
            and (np.diff(ix) == 1).all()
            and (days[ix + 2].strftime("%Y-%m-%d") == block.valuation).all()
        )
        a, b = ix[0], ix[-1] + 1
        stub.folds[t] = record(a, b, t[:2])
        on = clock.loc[block.index].fixed.to_numpy(bool)
        zero = np.zeros(mask.shape[1])
        if t in picks:
            # Evaluate locked proposals for attribution only. No transfer result is fed back.
            cand = set(trials.loc[trials.t == t, "formula"])
            allsign = paths(r, mask, a, b, picks[t] | {f: (f, 1.0) for f in cand})
            for f in cand | {"anchor"}:
                fwd[t, f] = float(run(ix, allsign[f], zero, None)[0]["net"].sum())
        for arm, (k, w) in PLANS.items():
            prior, tail = books.get((arm, t[:2]), (zero, None))
            raw = (
                np.where(on[:, None], 0, w * 0.01 * allsign[k])
                if t in picks
                else np.zeros((len(ix), len(zero)))
            )
            y, pos, tail, stale = run(ix, raw, prior, tail)
            books[arm, t[:2]] = pos, tail
            save_daily(daily, stub, t, arm, y)
            for line, v in zip(daily[-len(ix) :], stale, strict=True):
                line["stale"] = v
    trials["new_bp"] = [fwd[x.t, x.formula] - fwd[x.t, "anchor"] for x in trials.itertuples()]
    return pd.DataFrame(daily)


def report(frames, trace, trials):
    results = []
    diff = []
    dec = []
    for sample, d in frames.items():
        check((d.signal < d.entry).all() and (d.entry < d.valuation).all())
        check(np.allclose(d.net_bp, d.gross_bp - 5 * d.traded, rtol=0, atol=1e-7))
        arms = {k: u.set_index("signal", drop=False) for k, u in d.groupby("arm")}
        for k, a in arms.items():
            name, w = PLANS[k]
            years = a.groupby(a.signal.str[:4]).net_bp.sum()
            ref = arms["anchor" + str(w)]
            results.append(
                dict(
                    sample=sample,
                    arm=k,
                    days=len(a),
                    net=a.net_bp.sum(),
                    gross=a.gross_bp.sum(),
                    fee=5 * a.traded.sum(),
                    y24=years.get("2024"),
                    y25=years.get("2025"),
                    y26=years.get("2026"),
                    dd=drawdown(a.net_bp),
                    stress=a.net_bp.sum() - 5 * a.traded.sum(),
                    delta=(a.net_bp - ref.net_bp).sum(),
                    avg_exposure=a.gross_position.mean(),
                    stale=a.stale.max() if "stale" in a else None,
                )
            )
            dlt = (a.net_bp - ref.net_bp).groupby(a.period).sum()
            dec.extend(dict(sample=sample, arm=k, t=t, delta=v) for t, v in dlt.items())
            for rival in (
                {"anchor", "rule", "plain", "diag", "evolve_static", "diag_update"}
                if name == "evolve"
                else ["anchor"]
            ):
                if rival == name:
                    continue
                b = arms[rival + str(w)]
                check(a.index.equals(b.index) and a.index.is_unique)
                diff.append(dict(sample=sample, arm=k, against=rival + str(w), **paired(a, b)))
    data = dict(
        summary=pd.DataFrame(results),
        paired=pd.DataFrame(diff).sort_values(["sample", "arm", "against"]),
        decisions=trace,
        candidates=trials,
        periods=pd.DataFrame(dec),
    )
    data.update({k + "_daily": v for k, v in frames.items()})
    return data


def study(cmd):
    check(cmd in ("run", "check"))
    check(
        spec() == read(O / "design.json")
        and sha(Path(__file__).with_name("resume_f.py")) == read(O / "amendment.json")["client"]
    )
    bill = audit()
    logs = read(D / "research.json")
    picks, trace, trials = select(logs)
    check(len(logs) == 16)
    clock = pd.read_csv(E / "old_signals.csv").set_index("signal")
    frames = {"hs300": old(picks, clock), "new400": transfer(picks, clock, trials)}
    data = report(frames, trace, trials)
    files = ["design.json", "amendment.json", "billing.json", "learning.json"]
    for name, df in data.items():
        path = O / (name + ".csv")
        content = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if cmd == "run" and not path.exists():
            path.write_bytes(content)
        check(path.read_bytes() == content, name)
        files.append(path.name)
    for k, v in [("billing", bill), ("learning", logs)]:
        if cmd == "run":
            publish(O / (k + ".json"), v)
        check(read(O / (k + ".json")) == v)
    hashes = {k: sha(O / k) for k in files}
    if cmd == "run":
        publish(O / "manifest.json", hashes)
    check(hashes == read(O / "manifest.json"))
    print("checked", len(hashes), bill)
    print(
        data["summary"][["sample", "arm", "net", "y25", "dd", "delta", "stress"]]
        .round(2)
        .to_string(index=False)
    )
