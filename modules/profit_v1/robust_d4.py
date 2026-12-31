"""Adjacent lags, full terminal counterfactual and coverage attribution, diagnostics only."""

import sys
from pathlib import Path

sys.path.insert(0, "tools")
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from archive_d4 import POOLS, REPORT, Engine, check, file_hash, load, np, pd, read, seal
from bank56 import drawdown
from execution_d4 import stagger
from run5d import save_daily


def run():
    for k, h in read(REPORT / "probe_manifest.json").items():
        check(file_hash(REPORT / k) == h)
    old = pd.read_csv(REPORT / "probe_decisions.csv", keep_default_na=False)
    paths = {
        (z.arm, z.t): list(zip(z.keys.split("|"), map(float, z.weights.split("|")), strict=True))
        if z.keys
        else []
        for z in old.itertuples()
    }
    ref = pd.read_csv(REPORT / "probe_daily.csv")
    rows = {r["t"]: r for r in load()}
    states = {}
    logs = []
    for sample in ("dev", "test"):
        e = Engine(sample)
        for t, f in e.folds.items():
            r = rows[t]
            mask = e.pack.p.mask.iloc[f["first"] : f["stop"]].fillna(False).to_numpy(dtype=bool)
            parts = {
                a: paths[a, t]
                for a in ["Champion", "Wide_tree", "CashCore", "LM_cap", "LM_all", "R_cap"]
            }
            for p in ("LM", "R"):
                g3 = r["paths"][POOLS[p]][-1]
                parts[p + "_raw100"] = [(g3, 1.0)]
                parts[p + "_raw35"] = [(g3, 0.35)]
            for a, alloc in parts.items():
                target = e.orders(t, alloc)
                for n in (4, 5, 6):
                    key = a + "_" + str(n)
                    idx = key, f["fold"]
                    before, tail = states.get(idx, (e.empty, None))
                    orders, tail = stagger(target, tail, mask, n)
                    y = e.play(t, orders, before)
                    states[idx] = y["end"], tail
                    save_daily(logs, e, t, key, y)
        del e
    d = pd.DataFrame(logs)
    summary = []
    for a, x in d.groupby("arm"):
        src, ns = a.rsplit("_", 1)
        if a in set(ref.arm):
            check(np.allclose(x.net_bp, ref[ref.arm == a].net_bp, rtol=0, atol=1e-7))
        base = d[d.arm == "CashCore_" + ns].net_bp.sum()
        lift = x.net_bp.sum() - base
        family = src.split("_")[0]
        retained = None
        if family in ["LM", "R"]:
            retained = lift / (d[d.arm == family + "_raw100_" + ns].net_bp.sum() - base)
        summary.append(
            dict(
                arm=a,
                source=src,
                lag=int(ns),
                diagnostic="raw" in a,
                net=x.net_bp.sum(),
                early=x[x.fold != "26"].net_bp.sum(),
                late=x[x.fold == "26"].net_bp.sum(),
                fees=5 * x.traded.sum(),
                stress=x.net_bp.sum() - 5 * x.traded.sum(),
                dd=drawdown(x.net_bp.to_numpy()),
                lift=lift,
                retained=retained,
            )
        )
    hashes = {"robust.json": None}
    seal(
        REPORT / "robust.json",
        dict(
            diagnostic=True,
            lag=[4, 5, 6],
            code=file_hash(Path(__file__)),
            engine=file_hash(Path(__file__).with_name("execution_d4.py")),
        ),
    )
    hashes["robust.json"] = file_hash(REPORT / "robust.json")
    for name, frame in [("robust_daily", d), ("robust_summary", pd.DataFrame(summary))]:
        path = REPORT / (name + ".csv")
        blob = frame.to_csv(index=False, lineterminator="\n").encode("utf8")
        if not path.exists():
            path.write_bytes(blob)
        check(path.read_bytes() == blob)
        hashes[path.name] = file_hash(path)
    seal(REPORT / "robust_manifest.json", hashes)
    print("Diagnostics", len(d))


if __name__ == "__main__":
    run()
    check(not guard)
