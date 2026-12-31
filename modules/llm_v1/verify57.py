"""Independent reconciliation without opening a connection or running any LLM."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

guard = install()
import numpy as np
import pandas as pd
from bank56 import ROOT as OLD
from fe_memory.base import check, digest, file_hash, read
from market57 import OUT, ROOT, SRC, periods26
from menu56 import build
from policy57 import SPEC, regimes, retrieve, select
from protocol import canonical
from study57 import freeze


def units():
    rng = np.random.default_rng(5)
    x = pd.DataFrame(rng.normal(0, 0.01, (360, 4)))
    mask = x.notna()
    a = regimes(x, mask)
    x.iloc[260:] = 1
    check(a.iloc[:261].equals(regimes(x, mask).iloc[:261]))
    event = dict(maturity=105, op="reverse", state=1, family="F", forward=-2, train=3, review=1)
    check(retrieve([event], 105, "reverse", "F", 1, True) == (0.0, 0, -1))
    check(
        retrieve([event], 106, "reverse", "F", 1, True)[0]
        < retrieve([event], 106, "reverse", "F", 0, True)[0]
        < 0
    )
    check(retrieve([event], 106, "neutral", "F", 1, True) == (0.0, 0, -1))

    def row(k):
        return dict(
            key=k,
            robust=1.0,
            veto="",
            shift=0.0,
            prior=0.0,
            plain=0.0,
            family=k,
            cap=0.3,
            series=rng.normal(size=120),
        )

    r = row("a")
    q = [
        r,
        dict(r, key="b", family="other"),
        dict(row("c"), family="a"),
        dict(row("d"), veto="dd"),
        row("e"),
        row("f"),
    ]
    check([z["key"] for z in select(q, "Mix")] == ["a", "e"])
    check(sum(z["weight"] for z in select(q, "Mix")) <= 0.5)
    check(not select([dict(r, prior=-2.0)], "Memory") and select([dict(r, prior=-2.0)], "State"))
    check(len(periods26(969, 1186)) == 12)
    job = read(OLD / "jobs.json")[0]["packet"]
    for bad in [dict(job, code="SH600000"), dict(job, seed="bad"), dict(job, current=["bad"] * 7)]:
        try:
            build(bad)
        except ValueError:
            continue
        raise AssertionError("packet not rejected")
    print("Lag, maturity, memory, risk, correlation, family, cap, calendar and privacy checks passed")


def verify(sample):
    dest = OUT / sample
    info = read(dest / "manifest.json")
    for k, v in info["files"].items():
        check(file_hash(dest / k) == v)
    for k in ("policy57.py", "report57.py"):
        check(info["code"][k] == freeze()[k])
    d = pd.read_csv(dest / "daily.csv")
    s = pd.read_csv(dest / "summary.csv").set_index("arm")
    p = pd.read_csv(dest / "pairs.csv")
    c = pd.read_csv(dest / "choices.csv")
    e = pd.read_csv(dest / "scores.csv")
    m = pd.read_csv(dest / "memory.csv")
    folds = info["folds"]
    check(len(s) == 39 and len(c) == len(folds) * 15 and not d.duplicated(["arm", "signal"]).any())
    check(set(d.period) == set(folds) and (d.signal < d.entry).all() and (d.entry < d.valuation).all())
    check(np.allclose(d.net_bp, d.gross_bp - 5 * d.traded, atol=1e-7))
    check(np.allclose(d.groupby("arm").net_bp.sum().reindex(s.index), s.net, atol=1e-7))
    check(
        (c.n <= SPEC["slots"]).all() and (c.total <= 0.500001).all() and (c["corr"] <= 0.550001).all()
    )
    check((e.last_read < e["first"]).all() and not e.duplicated(["period", "arm", "key"]).any())
    check(len(m) == int(e.current.sum()))
    for t, f in folds.items():
        check(f["search"] + 1 < f["review"][0][0] and f["cut"] + 1 < f["first"])
        check((m.loc[m.period == t, "maturity"] == f["stop"] + 1).all())
        check(len(d[d.period == t]) == len(s) * (f["stop"] - f["first"]))
    check(np.allclose(p.delta, s.net.loc[p.arm].values - s.net.loc[p.control].values, atol=1e-6))
    for r in c[c.n > 0].itertuples():
        sel = e[(e.period == r.period) & (e.arm == r.arm)].set_index("key").loc[r.keys.split("|")]
        check(sel.family.is_unique and sel.veto.isna().all())
        check(
            all(
                w <= min(0.35, k) + 1e-8
                for w, k in zip(map(float, r.weights.split("|")), sel.cap, strict=True)
            )
        )
    if sample == "test":
        from live57 import jobs, receipts
        from protocol import sha

        jobs0 = jobs()
        check(read(ROOT / "protocol.json")["code"] == freeze())
        check(digest(read(ROOT / "data.json")) == read(ROOT / "protocol.json")["panel"])
        for k, h in read(ROOT / "data.json")["files"].items():
            check(file_hash(SRC / k) == h)
        check(read(ROOT / "batch.json")["jobs"] == sha(jobs0))
        check(
            len(receipts()[0]) == 12
            and max(len(canonical(build(j["packet"])).encode()) for j in jobs0) <= 2744
        )
        check(pd.read_csv(OUT / "dev" / "daily.csv").valuation.max() < d.signal.min())
    print(
        sample,
        len(d),
        "ledger rows",
        len(c),
        "decisions",
        len(e),
        "scores",
        len(m),
        "edits",
        len(s),
        "arms",
    )


if __name__ == "__main__":
    units()
    for sample in sys.argv[1:]:
        verify(sample)
    check(not guard)
