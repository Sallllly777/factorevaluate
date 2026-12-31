"""After seeing primary results. Keep chronology and slates fixed; vary lag and fallback."""

import sys
from pathlib import Path

sys.path.insert(0, "tools")
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from archive_d4 import LOCAL, REPORT, Engine, check, file_hash, np, pd, read, seal
from bank56 import drawdown
from protocol_d3 import hard
from report57 import paired
from run5d import save_daily
from sizing import decide


def stagger(target, tail, mask, n):
    # Carry only eligible instruments. Contract immediately on a side budget reduction.
    lag = np.repeat(target[:1], n - 1, axis=0) if tail is None else tail
    tape = np.vstack((lag, target))
    tmp = sum(tape[i : i + len(target)] for i in range(n - 1))
    orders = (target + np.where(mask, tmp, 0)) / n
    for sign in (1, -1):
        budget = np.maximum(sign * target, 0).sum(axis=1)
        used = np.maximum(sign * orders, 0).sum(axis=1)
        ratio = np.minimum(1.0, budget / np.maximum(used, 1e-15))
        orders = np.where(sign * orders > 0, orders * ratio[:, None], orders)
    return orders, tape[1 - n :]


def fallback(z):
    for x in reversed(z):
        if not hard(x):
            return {x["key"]: min(0.35, x["cap"])}
    return {}


def relative(r, fc):
    # Center noisy common drift at zero, keeping the conditional gain component.
    centered = {k: dict(v, net=v["net"] - v["mean"]) for k, v in fc.items()}
    return decide(r, centered, [], "cost")[0]


def run():
    from archive_d4 import POOLS, dataset, load
    from experiment import spec

    rows = load()
    original = read(LOCAL / "results.json")
    check(original["design"] == spec())
    old = {(x["arm"], x["t"]): x for x in original["decisions"]}
    wide = {x["t"]: x for x in dataset() if x["pool"] == "Wide"}
    forecasts = {
        (a["t"], a["key"]): a
        for a in read(LOCAL / "forecast.json")
        if a["pool"] == "Wide" and a["expand"]
    }
    names = [
        "Champion",
        "Wide_tree",
        "Wide_relative",
        "LM_cap",
        "LM_parent",
        "LM_all",
        "R_cap",
        "R_parent",
        "CashCore",
    ]
    seal(
        REPORT / "posthoc.json",
        dict(
            posthoc=True,
            arms=names,
            days=[2, 3, 5],
            code=file_hash(Path(__file__)),
        ),
    )
    states = {}
    daily = []
    choices = []
    for sample in ("dev", "test"):
        eng = Engine(sample)
        for t, f in eng.folds.items():
            row = next(z for z in rows if z["t"] == t)
            mask = eng.pack.p.mask.iloc[f["first"] : f["stop"]].fillna(False).to_numpy(dtype=bool)
            for a in names:
                pool = a.split("_")[0] if a.startswith(("LM_", "R_")) else "Wide"
                keys = row["paths"][POOLS[pool]]
                if a.endswith("_parent"):
                    pos = fallback([row["items"][k] for k in keys])
                elif a == "Wide_relative":
                    view = dict(
                        wide[t],
                        candidates=[
                            {k: v for k, v in z.items() if k not in ("y", "cost")}
                            for z in wide[t]["candidates"]
                        ],
                    )
                    pos = relative(view, {k: forecasts[t, k] for k in keys})
                else:
                    z = old[a, t]
                    pos = (
                        dict(
                            zip(z["keys"].split("|"), map(float, z["weights"].split("|")), strict=True)
                        )
                        if z["keys"]
                        else {}
                    )
                check(sum(pos.values()) <= 0.500001 and all(0 < w <= 0.350001 for w in pos.values()))
                target = eng.orders(t, list(pos.items()))
                choices.append(
                    dict(
                        t=t,
                        arm=a,
                        keys="|".join(pos),
                        weights="|".join(map(str, pos.values())),
                        g3=pos.get(keys[-1], 0),
                    )
                )
                for n in (2, 3, 5):
                    name = a + "_" + str(n)
                    key = name, f["fold"]
                    last, tail = states.get(key, (eng.empty, None))
                    order, tail = stagger(target, tail, mask, n)
                    y = eng.play(t, order, last)
                    states[key] = (y["end"], tail)
                    save_daily(daily, eng, t, name, y)
        del eng
    d = pd.DataFrame(daily)
    o = pd.DataFrame(original["daily"])
    by = {a: z.set_index("signal") for a, z in d.groupby("arm")}
    stats = []
    pairs = []
    for a, x in by.items():
        arm, ns = a.rsplit("_", 1)
        if ns == "2" and arm in set(o.arm):
            check(np.allclose(x.net_bp, o[o.arm == arm].net_bp, rtol=0, atol=1e-7))
        full = x.net_bp.sum()
        cost = x.traded.sum() * 5
        late = x[x.fold == "26"].net_bp.sum()
        stats.append(
            dict(
                arm=a,
                source=arm,
                days=int(ns),
                net=full,
                early=full - late,
                late=late,
                dd=drawdown(x.net_bp.to_numpy()),
                fees=cost,
                stress=full - cost,
                gross=full + cost,
                exposure=x.gross_position.mean(),
                lift=full - by["CashCore_" + ns].net_bp.sum(),
            )
        )
        for ref in dict.fromkeys(
            ["Champion_2", "Wide_tree_2", "Champion_" + ns, "Wide_tree_" + ns, arm + "_2"]
        ):
            if a != ref:
                pairs.append(dict(arm=a, base=ref, **paired(x, by[ref])))
    hashes = {}
    for name, df in [
        ("probe_daily", d),
        ("probe_summary", pd.DataFrame(stats)),
        ("probe_pairs", pd.DataFrame(pairs)),
        ("probe_decisions", pd.DataFrame(choices)),
    ]:
        path = REPORT / (name + ".csv")
        blob = df.to_csv(index=False, lineterminator="\n").encode("utf8")
        if not path.exists():
            path.write_bytes(blob)
        check(path.read_bytes() == blob)
        hashes[path.name] = file_hash(path)
    hashes["posthoc.json"] = file_hash(REPORT / "posthoc.json")
    seal(REPORT / "probe_manifest.json", hashes)
    print("Post hoc", len(stats), len(d))


if __name__ == "__main__":
    run()
    check(not guard)
