"""Secondary complementarity experiment opened after development results. Locked before transfer."""

from pathlib import Path

import numpy as np
import pandas as pd
from inputs_e import OUT, ROOT, check, file_hash, read, seal
from rules_e import ALTS, alternatives, route
from run_e import panel_chunks, prepare_review, save_daily, simulate, spec, targets, tasks


def complement(x, ref):
    # trailing base losses, normalized conditional reward; require 20 such observations
    down = ref < 0
    if down.sum() < 20:
        return "cash"
    v = x[down].mean(axis=0) / np.maximum(x.std(axis=0), 1e-6)
    return ALTS[int(v.argmax())] if v.max() > 0 else "cash"


def run(sample):
    cfg = {
        f"{src}_fixed_{style}{weight}": (src, style, weight)
        for src in ["lm", "champ", "Rule", "Flash"]
        for style in ["momentum", "hedge"]
        for weight in [10, 25]
    }
    seal(
        OUT / "secondary.json",
        dict(
            methods=list(cfg),
            source=file_hash(Path(__file__)),
            status="Exploratory after CSI300 and December. Pre-transfer.",
        ),
    )
    data = read(ROOT / (sample + "_run.json"))
    check(data["spec"] == spec())
    base = pd.DataFrame(data["daily"])
    signals = pd.DataFrame(data["signals"]).set_index("signal")
    dates = base[base.arm == "base"]
    rows = {v["t"]: v for v in read(ROOT / "matched.json")["records"]}
    d5 = tasks()
    log = []
    out = []
    for e, slots in panel_chunks(sample, rows, dates):
        tape = targets(sample, e, slots, rows, d5)
        books = {k: {} for k in cfg}
        mask = e.pack.p.mask.to_numpy(bool)
        candidates = alternatives(e.pack.fields["returns"], e.pack.p.mask)
        for t, _ in slots:
            a, b = [e.folds[t][k] for k in ["first", "stop"]]
            days = e.m.days[a:b].strftime("%Y-%m-%d")
            on = signals.loc[days].fixed.to_numpy(bool)
            mandate = "normal" if on[0] else "reserve"
            pick = "cash"
            if not on[0]:
                lag = dates[dates.valuation < days[0]].tail(120).set_index("signal").net_bp
                hist = prepare_review(e, mask, candidates, a)
                ref = lag.reindex(e.m.days[a - 122 : a - 2].strftime("%Y-%m-%d")).to_numpy()
                pick = complement(hist, ref)
            for arm, (src, style, w) in cfg.items():
                k = ("momentum" if style == "momentum" else pick) if not on[0] else "cash"
                z = candidates[k][a:b] * (w / 25) if k != "cash" else np.zeros_like(tape[t]["base"])
                raw = route(tape[t][src], tape[t]["base"], z, on, mandate, style)
                y = simulate(e, t, raw, mask, books[arm])
                save_daily(out, e, t, arm, y)
                log.append(
                    dict(
                        t=t,
                        arm=arm,
                        clock="fixed",
                        source=src,
                        method=style + str(w),
                        mandate=mandate,
                        slots=3,
                        selected=k,
                        first=a,
                        latest=a - 1,
                        days=b - a,
                        paused=int((~on).sum()),
                        deployed=int((~on).sum()) if k != "cash" else 0,
                        net=float(y["net"].sum()),
                        fees=float(5 * y["traded"].sum()),
                    )
                )
    d = pd.DataFrame(out)
    check(
        np.allclose(
            d[d.arm == "lm_fixed_momentum25"].net_bp,
            base[base.arm == "lm_fixed_momentum"].net_bp,
            atol=1e-7,
            rtol=0,
        )
    )
    seal(ROOT / (sample + "_secondary.json"), dict(daily=out, decisions=log))
    print(sample, "secondary", len(out))


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
