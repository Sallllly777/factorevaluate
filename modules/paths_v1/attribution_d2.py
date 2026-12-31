"""Regenerate 5D.1 sleeve outcomes without new searches. Validate against its official PnL."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import pandas as pd
import study_d2 as driver
from audit5d import record
from fe_memory.base import check, file_hash, read, seal
from route_d2 import utility


def load_rows():
    src = read(driver.DEST / "ref.json")
    check(all(file_hash(driver.OUT / f) == h for f, h in read(driver.OUT / "manifest.json").items()))
    rows = (
        read(driver.DEST / "rule.json")["edits"]
        + read(driver.DEST / "anchor.json")["edits"]
        + read(driver.DEST.parent / "round2/model.json")["edits"]
    )
    actors = {a: driver.Lane() for a in ("WideFixed", "WideE")}
    for sample in ("dev", "test"):
        eng = driver.Engine(sample)
        for r in src["decisions"]:
            if r["arm"] not in actors or r["period"] not in eng.folds:
                continue
            parts = (
                list(zip(r["keys"].split("|"), map(float, r["weights"].split("|")), strict=True))
                if r["keys"]
                else []
            )
            a = r["arm"]
            d, extra, _ = record(
                eng, r["period"], r["i"], actors[a], a, parts, r["generation"].split("|")
            )
            check(
                all(abs(d[k] - r[k]) < 1e-7 for k in ("net", "stress", "lift", "reuse"))
                and len(actors[a].history) == r["i"] + 1
            )
            rows.extend(extra)
        del eng
    return rows


def main():
    rows = load_rows()
    profiles = pd.read_csv(driver.OUT / "decisions.csv", keep_default_na=False)
    idx = {
        (r.arm, r.period, k): j
        for r in profiles.itertuples()
        for j, k in enumerate(r.generation.split("|"), 1)
    }
    route = pd.read_csv(driver.OUT / "routes.csv")
    score = {
        (r.mode, r.period, j): v
        for r in route.itertuples()
        for j, v in [(2, r.slot2_value), (3, r.slot3_value)]
    }
    for r in rows:
        slot = idx.get((r["arm"], r["period"], r["child"]), 0)
        r.update(slot=slot, predicted=score.get((r["arm"], r["period"], slot)), realized=utility(r))
    info = pd.DataFrame(rows)
    report = []
    for a, g in info.groupby("arm"):
        b = g[g.slot >= 2]
        check(len(b) == 72)
        funded = b[b.weight > 0]
        old = g[g.old]
        check(len(g[g.slot > 0]) == 108)
        report.append(
            dict(
                arm=a,
                dual=((b.buffer_bp > 0) & (b.parent_bp > 0)).sum(),
                beat_parent=(b.parent_bp > 0).sum(),
                beat_buffer=(b.buffer_bp > 0).sum(),
                positive=(b.marginal > 0).sum(),
                admitted=len(funded),
                winning=(funded.marginal > 0).sum(),
                old_sleeves=len(old),
                old_losing=(old.marginal < 0).sum(),
                corr=b.predicted.rank().corr(b.realized.rank()) if b.predicted.notna().all() else None,
            )
        )
    result = pd.DataFrame(report)
    print(result.round(3).to_string(index=False))
    dest = driver.OUT / "attribution"
    dest.mkdir(exist_ok=True, parents=True)
    for k, d in [("sleeves", info), ("funnel", result)]:
        d.to_csv(dest / (k + ".csv"), index=False, encoding="utf-8-sig")
    seal(
        dest / "files.json",
        {p.name: file_hash(p) for p in [dest / "sleeves.csv", dest / "funnel.csv", Path(__file__)]},
    )


if __name__ == "__main__":
    main()
    check(not guard)
