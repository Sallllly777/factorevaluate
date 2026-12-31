"""Evaluate marginal costs from the identical opening book. These labels mature at stop+1."""

from dataclasses import dataclass, field

from fe_memory.base import check
from policy5d import choose_parts, propose, visible


@dataclass
class Lane:
    queue: list = field(default_factory=list)
    history: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    pos: object = None
    fold: str = ""

    def book(self, engine, fold):
        if self.fold != fold:
            self.pos = engine.empty
            self.fold = fold
        return self.pos


def record(engine, t, i, actor, name, parts, current, trend=True):
    f = engine.folds[t]
    prior = actor.book(engine, f["fold"])
    start, end = f["first"], f["stop"]
    expiry = end + 1
    base = engine.orders(t, [], trend)
    o = engine.orders(t, parts, trend)
    y = engine.play(t, o, prior)
    net = float(y["net"].sum())

    def value(orders):
        return float(engine.play(t, orders, prior)["net"].sum())

    keep = value(base)
    old = [k for k, w in parts if k not in current]
    fresh = [(k, w) for k, w in parts if k in current]
    delta = net - keep if parts else 0.0
    reuse = net - value(engine.orders(t, fresh, trend)) if old else 0.0
    weights = dict(parts)
    detail = []

    def stand(k):
        key = (t, k, trend)
        if key not in engine.memo:
            raw = engine.orders(t, [] if k == "B0" else [(k, 1.0)], trend)
            engine.memo[key] = float(engine.play(t, raw, engine.empty)["net"].sum())
        return engine.memo[key]

    for k in dict.fromkeys([*current, *weights]):
        w = weights.get(k, 0.0)
        # Leave one out, returning its weight to the reference. For unused edits
        # run a fixed 1/4 shadow sleeve by scaling other weights, never fund it.
        if w:
            marginal = net - value(engine.orders(t, [(a, x) for a, x in parts if a != k], trend))
        else:
            marginal = value(0.75 * o + 0.25 * engine.orders(t, [(k, 1.0)], trend)) - net
        parent = k.rsplit("/", 1)[0]
        detail.append(
            dict(
                period=t,
                i=i,
                arm=name,
                state=int(engine.pack.state.iloc[start]),
                child=k,
                parent=parent,
                weight=w,
                old=k in old,
                proposed=k in current,
                parent_bp=stand(k) - stand(parent),
                buffer_bp=stand(k) - stand("B0"),
                marginal=marginal,
                maturity=expiry,
            )
        )
    nominated = next((r for r in detail if r["child"] == current[-1]), None) if current else None
    row = dict(
        period=t,
        i=i,
        arm=name,
        fold=f["fold"],
        first=start,
        stop=end,
        maturity=expiry,
        net=net,
        stress=net - 5 * float(y["traded"].sum()),
        keep=keep,
        lift=delta,
        count=len(parts),
        old=len(old),
        error=int(delta < -1e-7),
        loss=max(0.0, -delta),
        reuse=reuse,
        reuse_error=int(reuse < -1e-7),
        reuse_loss=max(0.0, -reuse),
        missed=sum(r["weight"] == 0 and r["marginal"] > 1e-7 for r in detail),
        worst=min([0.0] + [r["marginal"] for r in detail if r["weight"] > 0]),
        parent_bp=nominated["parent_bp"] if nominated else 0.0,
        buffer_bp=nominated["buffer_bp"] if nominated else 0.0,
        keys="|".join(weights),
        weights="|".join(str(w) for _, w in parts),
        generation="|".join(current),
    )
    actor.history.append(row)
    actor.queue.append(current)
    actor.evidence.extend(detail)
    actor.pos = y["end"]
    return row, detail, y


def decision(engine, t, i, actor, name, policy, mode, forced=None):
    f = engine.folds[t]
    check(f["cut"] + 1 < f["first"] and max(b for _, b in f["review"]) == f["cut"])
    settled = visible(actor.evidence, f["first"])
    first = next(iter(engine.baseline[t]["R"]["stats"]))
    if forced is None:
        child, ranking = propose(engine, t, i, policy, first, actor.queue, settled)
        current = [first, child]
    else:
        current = forced
        ranking = {}
    parts, traces = choose_parts(engine, t, i, policy, mode, current, actor.queue, settled)
    check(all(x["last_read"] < f["first"] for x in traces))
    check(sum(w for k, w in parts) <= 0.50000001 and len(parts) <= 3)
    row, detail, y = record(engine, t, i, actor, name, parts, current)
    row.update(
        policy=policy.uid(),
        last_evidence=max((x["maturity"] for x in settled), default=-1),
        branch=current[-1],
        parent=current[-1].rsplit("/", 1)[0],
        options=len(ranking),
    )
    return (
        row,
        detail,
        y,
        [
            dict(
                arm=name,
                period=t,
                parent_rank=ranking.get(z["key"]),
                chosen=z["key"] in dict(parts),
                **z,
            )
            for z in traces
        ],
    )
