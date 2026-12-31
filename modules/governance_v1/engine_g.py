"""Parameterized 5F replay, isolated from frozen files. Accept any set of frozen paths and apply to disjoint panels."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from api_g import D as GD
from freeze_f import sha
from inputs_e import ROOT, check, read
from learn_f import BASE, SLATE, D, E, spec
from rules_e import orders
from run_e import panel_chunks, record, save_daily, simulate, targets, tasks
from study_f import paths

from factor_evolution.evaluation.replay import rebalance


def old(picks, clock, plans):
    daily = []
    rows = {r["t"]: r for r in read(ROOT / "matched.json")["records"]}
    for e, slots in panel_chunks("old", rows, BASE):
        tape = targets("old", e, slots, rows, tasks())
        mask = e.pack.p.mask
        books = {k: {} for k in plans}
        for t, _ in slots:
            a, b = [e.folds[t][k] for k in ("first", "stop")]
            on = clock.loc[e.m.days[a:b].strftime("%Y-%m-%d")].fixed.to_numpy(bool)
            check((t in picks) == (not on[0]))
            z = paths(e.pack.fields["returns"], mask, a, b, picks[t]) if t in picks else {}
            for arm, (k, w) in plans.items():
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


def transfer(picks, clock, plans, sample):
    p = (D / "external.npz") if sample == "old400" else GD / "extra.npz"
    check(
        sha(p) == (spec()["external"]["sha"] if sample == "old400" else read(GD / "extra.json")["sha"])
    )
    with np.load(p, allow_pickle=False) as f:
        sl = {"old400": slice(None), "mid400": slice(0, 400), "tail400": slice(400, None)}[sample]
        z = {k: (f[k] if k == "days" else f[k][..., sl]) for k in f.files}
        check(len(z["names"]) == 400)
    days = pd.DatetimeIndex(pd.to_datetime(z["days"], format="%Y%m%d"))
    r = pd.DataFrame(z["ret"], index=days)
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
            allsign = paths(r, mask, a, b, picks[t])
        for arm, (k, w) in plans.items():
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
    return pd.DataFrame(daily)
