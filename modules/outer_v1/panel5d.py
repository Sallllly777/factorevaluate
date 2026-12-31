"""Read the frozen sources, materialize two causal panels, never use pickle."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from evolve53 import Prefix
from expand52 import simulate
from fe_memory.base import check, digest, file_hash, inputs, read, seal
from fourth.portfolio import Panel
from market57 import OUT as PREV
from market57 import ROOT as OLD
from market57 import extend
from policy57 import regimes
from study55 import source55

from factor_evolution.evaluation.replay import Market
from factor_evolution.search.contracts import START

BASE = Path(".local/outer_v1")
OUT = Path("reports/outer_v1")


def save(name, data, market, folds, cal, seeds):
    dest = BASE / name
    dest.mkdir(parents=True, exist_ok=True)
    use = {k: cal[k] for k in dict.fromkeys(f["fold"] for f in folds.values())}
    stop = max(x[2] for x in use.values())
    p = Panel(data, stop)
    raw = simulate(data, p, p.target(None), START, p.stop)
    trend = (
        (0.5 + 0.5 * raw.net_bp.shift(2).rolling(60).mean().gt(0).astype(float))
        .rolling(5)
        .mean()
        .reindex(p.mask.index)
    )
    state = regimes(market.fields["returns"], p.mask)
    m = data["market"]
    ids = {k: data["ids"][k] for k in [*seeds, "cap02"]}
    risk = {k: v.to_numpy() for k, v in p.risk.items()}
    codes = pd.factorize(risk["industry"].ravel())[0].reshape(risk["industry"].shape)
    risk["industry"] = np.where(codes == -1, np.nan, codes.astype(float))
    panel = dict(
        days=m.days.to_numpy(),
        names=np.array(list(m.names), dtype=str),
        mask=data["mask"].to_numpy(),
        size=data["size"].to_numpy(),
        buy=data["permits"][0],
        sell=data["permits"][1],
        growth=m.growth,
        st=m.st,
        active=m.active,
        returns=market.fields["returns"].to_numpy(),
        state=state.to_numpy(),
        trend=trend.to_numpy(),
        **risk,
        **{k: p.scores[u].to_numpy() for k, u in ids.items()},
    )
    check(not any(x.dtype.hasobject for x in panel.values()))
    temp = dest / "data.tmp.npz"
    np.savez(temp, **panel)
    final = dest / "data.npz"
    if final.exists():
        check(file_hash(final) == file_hash(temp))
    temp.replace(final)
    meta = json.loads(
        json.dumps(
            dict(
                stop=stop,
                cal=use,
                folds=folds,
                seeds=seeds,
                ids=ids,
                risk=list(risk),
                exchanges=m.exchanges,
                records=m.records,
                sha=file_hash(final),
                source=digest(read(PREV / name / "manifest.json")),
            ),
            default=lambda o: o.item(),
        )
    )
    seal(dest / "meta.json", meta)
    print(name, stop, meta["sha"], flush=True)


def prepare():
    folds, exp, _ = source55()
    seeds = exp["seeds"]
    data, _, cal = inputs()
    save("dev", data, Prefix(data, max(v[2] for v in cal.values())), folds, cal, seeds)
    market, new = extend(data, cal, seeds)
    save("test", data, market, new, cal, seeds)
    seal(
        BASE / "source.json",
        dict(old=digest(read(OLD / "protocol.json")), panel=digest(read(OLD / "data.json"))),
    )


def load(name):
    src = BASE / name
    meta = read(src / "meta.json")
    check(file_hash(src / "data.npz") == meta["sha"])
    check(meta["source"] == digest(read(PREV / name / "manifest.json")))
    with np.load(src / "data.npz", allow_pickle=False) as f:
        x = dict(f)
    days = pd.DatetimeIndex(x["days"], name="date")
    names = pd.Index(x["names"], name="symbol")

    def trans(k):
        return {int(a): b for a, b in meta[k].items()}

    m = Market(days, names, x["growth"], x["st"], x["active"], trans("exchanges"), trans("records"))

    def frame(k):
        return pd.DataFrame(np.ascontiguousarray(x[k]), index=days[: len(x[k])], columns=names)

    data = dict(
        market=m,
        permits=(x["buy"], x["sell"]),
        size=frame("size"),
        mask=frame("mask"),
        task=None,
        raw=frame("mask"),
        label=pd.DataFrame(),
        panels={},
        risk={k: frame(k) for k in meta["risk"]},
        ids=meta["ids"],
        scores={k: frame(k) for k in meta["ids"]},
    )
    p = Panel(data, meta["stop"])
    return SimpleNamespace(
        meta=meta,
        p=p,
        data=data,
        fields=dict(returns=frame("returns")),
        state=pd.Series(x["state"], index=p.mask.index),
        trend=pd.Series(x["trend"], index=p.mask.index),
    )
