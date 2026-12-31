"""Post-run controls. Fixed proposals and clocks. Common usable slots, hybrid book and date attribution."""

import sys

sys.path.insert(0, "modules/discovery_v1")

import numpy as np
import pandas as pd
from freeze_f import sha
from inputs_e import check, read
from learn_f import D, E, O
from live_f import publish
from study_f import drawdown, old, paired, select, transfer


def write(k, x):
    p = O / (k + ".csv")
    b = x.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    if not p.exists():
        p.write_bytes(b)
    check(p.read_bytes() == b)


def compare():
    logs = read(D / "research.json")
    clock = pd.read_csv(E / "old_signals.csv").set_index("signal")
    picks, _, trials = select(logs)
    counts = []
    for i, row in enumerate(logs):
        t = row["t"]
        n = min(len(v["trials"]) for v in row["groups"].values())
        counts.append(n)
        for name in picks[t]:
            origin = name.split("_")[0]
            if origin not in row["groups"]:
                continue
            h = row["groups"][origin]
            ratings = [h["anchor_rating"][0]] + [c["ratings"][0] for c in h["trials"][:n]]
            ix = int(np.argmax(ratings))
            picks[t][name] = (h["trials"][ix - 1]["formula"], 1.0) if ix else ("anchor", 0.0)
    print("usable matched", counts, sum(counts))
    out = []
    comparisons = []
    periods = []
    for sample, df in [("hs300", old(picks, clock)), ("new400", transfer(picks, clock, trials))]:
        base = pd.read_csv(O / (sample + "_daily.csv"))
        data = {k: v.set_index("signal") for k, v in base.groupby("arm")}
        for w in ("10", "25"):
            for x, y in [
                ("evolve_static", "diag"),
                ("diag", "plain"),
                ("evolve_static", "plain"),
                ("evolve_static", "rule"),
                ("evolve", "evolve_static"),
                ("rule_update", "rule"),
            ]:
                a, b = data[x + w], data[y + w]
                comparisons.append(dict(sample=sample, arm=x + w, against=y + w, **paired(a, b)))
                for t, v in (a.net_bp - b.net_bp).groupby(a.period).sum().items():
                    if abs(v) > 1e-6:
                        periods.append(dict(sample=sample, arm=x + w, against=y + w, period=t, delta=v))
        for name, u in df.groupby("arm"):
            if name.rstrip("0123456789") not in ["anchor", "rule", "plain", "diag", "evolve_static"]:
                continue
            w = name[-2:]
            v = u.set_index("signal")
            out.append(
                dict(
                    sample=sample,
                    arm=name,
                    slots=sum(counts),
                    net=v.net_bp.sum(),
                    dd=drawdown(v.net_bp),
                    delta=(v.net_bp - data["anchor" + w].net_bp).sum(),
                )
            )
    write("matched", pd.DataFrame(out))
    write("ablation", pd.DataFrame(comparisons))
    write("changes", pd.DataFrame(periods))
    # Two separate books. Keep idle capital uninvested in the old book. No inter-book netting.
    cash = pd.read_csv(E / "old_daily.csv").query("arm=='lm_fixed_idle'").set_index("signal")
    hybrid = []
    new = pd.read_csv(O / "new400_daily.csv")
    for name, v in new.groupby("arm"):
        a = v.set_index("signal")
        core = cash.loc[a.index]
        check((a.valuation == core.valuation).all())
        s = core.net_bp + a.net_bp
        hybrid.append(
            dict(
                arm=name,
                days=len(a),
                core=core.net_bp.sum(),
                net=s.sum(),
                dd=drawdown(s),
                fees=5 * (a.traded + core.traded).sum(),
                max_gross=(core.gross_position + a.gross_position).max(),
            )
        )
    write("hybrid", pd.DataFrame(hybrid))
    with np.load(D / "external.npz", allow_pickle=False) as z:
        names = {("SH" if n.endswith("XSHG") else "SZ") + n[:6] for n in z["names"]}
    seen = {}
    for k, p in [
        ("hs300", __import__("pathlib").Path(".local/llm_v1/holdout26/members")),
        ("csi500", __import__("pathlib").Path(".local/recovery_v1/csi500/members")),
    ]:
        for f in sorted(p.glob("*.csv")):
            x = pd.read_csv(f)
            if x.updateDate.max() <= "2026-11-30":
                seen[k, x.updateDate.max()] = set(x.code.str.upper().str.replace(".", "", regex=False))
    print(
        "future members",
        [
            len(names & set.union(*(v for (index, day), v in seen.items() if index == k)))
            for k in ("hs300", "csi500")
        ],
    )
    publish(
        O / "post.json",
        dict(
            sha=sha(__import__("pathlib").Path(__file__)),
            files={k: sha(O / (k + ".csv")) for k in ["matched", "ablation", "changes", "hybrid"]},
            slots=counts,
        ),
    )
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    compare()
