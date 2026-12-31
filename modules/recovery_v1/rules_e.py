"""Strategy clock and budgeted switch to a separate defensive research mandate."""

import numpy as np
import pandas as pd
from allocator_d5 import fixed_book
from fourth.portfolio import score_target
from inputs_e import check

ALTS = ["momentum", "reversal", "lowvol"]


def clocks(daily):
    # Every observation becomes available only after its valuation session.
    daily = daily.sort_values("signal")
    check(daily.signal.is_unique and daily.valuation.is_monotonic_increasing)
    p = daily.net_bp.to_numpy()
    ix = np.searchsorted(daily.valuation.to_numpy(), daily.signal.to_numpy(), side="left")
    sums = np.r_[0, p.cumsum()]
    candidates = {}
    for n in (60, 100, 120, 140):
        candidates[n] = np.where(ix >= n, sums[ix] - sums[np.maximum(ix - n, 0)], 0.0)
    # Expert updates use only completed shadow P&L. Penalize trading the state.
    ns = [60, 100, 120, 140]
    live = np.array([candidates[n] >= 0 for n in ns], float).T
    pnl = live * p[:, None] - 10 * np.abs(np.diff(live, axis=0, prepend=live[:1]))
    score = np.vstack([np.zeros(len(ns)), pnl.cumsum(axis=0)])
    active = True
    logs = []
    for i, n in enumerate(ix):
        scores = score[n] - score[max(0, n - 120)]
        logits = np.clip(scores / 250, -4, 4)
        w = np.exp(logits) * np.array([1, 1, 2, 1])
        vote = float(w @ live[i] / w.sum())
        prev = active
        if vote < 0.4:
            active = False
        elif vote > 0.6:
            active = True
        logs.append(
            dict(
                signal=daily.signal.iloc[i],
                known=daily.valuation.iloc[n - 1] if n else "",
                obs=int(n),
                fixed=bool(live[i, 2]),
                adaptive=active,
                consensus=vote,
                switch="restart" if active and not prev else "stop" if prev and not active else "",
                preferred=ns[int(np.argmax(w))],
                **{"p" + str(k): candidates[k][i] for k in ns},
            )
        )
    return pd.DataFrame(logs)


def alternatives(ret, mask):
    mom = ret.rolling(60, min_periods=45).sum().shift(5)
    rev = -ret.rolling(5).sum()
    vol = -ret.rolling(60, min_periods=45).std()
    result = {}
    for k, s in zip(ALTS, [mom, rev, vol], strict=True):
        x = score_target(s.where(mask), mask)
        result[k] = x.to_numpy()
    return result


def select(net):
    # Three 40-signal blocks, one observation per candidate per session.
    check(net.shape == (120, 3))
    blocks = net.reshape(3, 40, 3).sum(axis=1)
    rating = blocks.mean(0) - 0.25 * blocks.std(0)
    ok = (blocks > 0).sum(0) >= 2
    idx = int(np.argmax(np.where(ok, rating, -np.inf)))
    chosen = ALTS[idx] if ok[idx] and rating[idx] > 0 else "cash"
    return chosen, dict(zip(ALTS, rating.tolist(), strict=True))


def ticket(active, paused_policy):
    return "normal" if active or paused_policy == "cash" else "reserve"


def route(primary, base, reserve, on, budget, mode):
    if budget == "normal":
        return np.where(on[:, None], primary, 0.0)
    return np.where(on[:, None], base, 0.0 if mode == "idle" else 0.25 * reserve)


def orders(target, prev, mask):
    return fixed_book(target, prev, mask, 5)
