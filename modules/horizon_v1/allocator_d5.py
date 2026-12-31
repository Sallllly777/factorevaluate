"""Causal allocation. All predictors end before the first decision. No current P&L inputs."""

import numpy as np
from book_d5 import check
from execution_d4 import stagger

HORIZONS = (3, 5, 8, 12)


def choose_horizon(target, mask, growth):
    # Estimate the average remaining gross alpha at each signal age. Mark is T+2.
    check(len(target) == len(mask) == len(growth) and len(target) >= 136)
    r = growth[-120:] - 1
    ages = []
    for j in range(max(HORIZONS)):
        q = target[len(target) - 120 - j : len(target) - j]
        ages.append((np.where(mask[-120:], q, 0) * r).sum(1) * 1e4)
    # Relative to five days. Costs use trailing target changes, no future transaction assumptions.
    values = {}
    for n in HORIZONS:
        orders, _ = stagger(target, None, mask, n)
        fee = 5 * np.abs(np.diff(orders, axis=0)[-120:]).sum(1)
        values[n] = np.mean(ages[:n], axis=0) - fee
    score = {}
    for n in HORIZONS:
        edge = (values[n] - values[5]).reshape(3, 40).mean(1)
        score[n] = float(0.5 * edge.mean() + 0.5 * np.median(edge) - 0.25 * edge.std())
    pick = max((5, 3, 8, 12), key=score.get)
    return pick, dict(
        fresh=float(np.mean(ages[0])),
        stale=float(np.mean(ages[-1])),
        **{"edge" + str(n): score[n] for n in HORIZONS},
    )


def fixed_book(target, tail, mask, n):
    # Common history length permits an instantaneous switch in the rolling target horizon.
    prev = np.repeat(target[:1], 11, axis=0) if tail is None else tail
    y, _ = stagger(target, prev[1 - n :], mask, n)
    return y, np.vstack((prev, target))[-11:]


def cohorts(target, queue, mask, n):
    # Each date opens 1/n notional, with its own immutable expiry. Never reactivate an excluded stock.
    batches = [(age, target[0] / n) for age in range(1, n)] if queue is None else list(queue)
    out = []
    for z, m in zip(target, mask, strict=True):
        batches.append((n, z / n))
        batches = [(left, np.where(m, x, 0.0)) for left, x in batches]
        v = sum(x for _, x in batches)
        for side in [1, -1]:
            active = v * side > 0
            v[active] *= min(1.0, np.maximum(z * side, 0).sum() / max(1e-12, abs(v[active]).sum()))
        out.append(v)
        batches = [(left - 1, x) for left, x in batches if left > 1]
    return np.array(out), batches


def features(z, delta, risk, cost):
    return [delta, risk, cost, z["coverage"], z["turn"], z["risk"], z["direct"], z["blocks"]]


def reviews(r, tape, mask, growth):
    outcome = {}
    for k in ("base", "g1", "g2", "g3"):
        q, _ = stagger(tape["train_" + k], None, mask, 5)
        daily = (q * (growth - 1)).sum(1) * 10000
        cost = np.abs(np.diff(q, axis=0, prepend=q[:1])).sum(1) * 5
        outcome[k] = (daily - cost, cost)
    xs = []
    for j, z in enumerate(r["items"], 1):
        k = "g" + str(j)
        a = (outcome[k][0] - outcome["base"][0])[-120:]
        c = (outcome[k][1] - outcome["base"][1])[-120:]
        xs.append(
            features(z, float(np.median(a.reshape(3, 40).mean(1))), float(a.std()), float(c.mean()))
        )
    return xs


def estimate(hist, xs):
    # Every observation is relative to the same five-day trend book from an identical opening inventory.
    if len(hist) < 12:
        return [0.0] * len(xs)
    x = np.array([z["x"] for z in hist])
    y = np.clip([z["y"] for z in hist], -80, 80)
    sd = x.std(0)

    def scale(a):
        return np.clip((a - x.mean(0)) / np.where(sd > 1e-6, sd, 1.0), -3, 3)

    h = scale(x)
    # Shrink the common component to zero as different generations share a market path.
    coef = np.linalg.solve(h.T @ h + 60 * np.eye(h.shape[1]), h.T @ (y - y.mean()))
    return (scale(np.array(xs)) @ coef + y.mean() * len(hist) / (len(hist) + 60)).tolist()


def allocate(r, tape, mask, growth, hist):
    past = [z for z in hist if z["maturity"] < r["first"]]
    xs = reviews(r, tape, mask, growth)
    pred = estimate(past, xs)
    menu = []
    rows = []
    for j, (v, x) in enumerate(zip(pred, xs, strict=True), 1):
        k = "g" + str(j)
        feasible = bool(r["alloc"][k])
        score = v - 0.2 * x[1] - 0.5 * max(0, x[2]) * 20
        if feasible:
            menu.append((score, j))
        rows.append(
            dict(
                t=r["t"],
                key=r["items"][j - 1]["key"],
                slot=j,
                first=r["first"],
                maturity=r["maturity"],
                last=max([u["maturity"] for u in past], default=-1),
                n=len(past),
                eligible=feasible,
                forecast=v,
                score=score,
                x=x,
            )
        )
    # Gradual transfer out of the terminal sleeve, no shorting a negative forecast.
    w = np.zeros(3)
    if r["alloc"]["g3"]:
        w[2] = 1
    if menu and len(past) >= 12:
        best, j = max(menu)
        if best > 0 and (not w[2] or best > rows[2]["score"]):
            frac = min(1.0, max(0.25, (best - max(0.0, rows[2]["score"])) / 8))
            w *= 1 - frac
            w[j - 1] += frac
        elif best < 0:
            w *= max(0.25, 1 + best / 10)
    return w, rows


def hedge(z, ok, ind, styles, mode, mom):
    if mode == "none":
        return z
    # Project target onto the complement of industry and/or beta exposures.
    w = z[ok]
    if not len(w) or not np.any(w):
        return z
    _, group = np.unique(ind[ok], return_inverse=True)

    def center(x):
        if mode == "beta":
            return x - x.mean()
        return x - (np.bincount(group, weights=x) / np.bincount(group))[group]

    residual = center(w)
    if mode != "industry":
        x = styles[ok, 1]
        a = center(x)
        residual -= a * (residual @ a) / (a @ a + 1e-8)
    if mode == "strength":
        # Avoid concentrated net shorts during strong cross-sectional momentum.
        m = mom[ok]
        strength = np.maximum(0, m)
        residual = np.where(residual < 0, residual * (1 - 0.65 * strength), residual)
    share = 0.5 if mode == "half" else 1.0
    proposed = (1 - share) * w + share * residual
    proposed = np.clip(proposed, -abs(w).max(), abs(w).max())
    # No gross or directional leverage increase. Target equal legs.
    limit = min(
        np.maximum(w, 0).sum(),
        np.maximum(-w, 0).sum(),
        np.maximum(proposed, 0).sum(),
        np.maximum(-proposed, 0).sum(),
    )
    for s in (-1, 1):
        leg = proposed * s > 0
        proposed[leg] *= limit / max(1e-12, abs(proposed[leg]).sum())
    new = np.zeros_like(z)
    new[ok] = proposed
    return new
