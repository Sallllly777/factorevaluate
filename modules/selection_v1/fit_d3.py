"""Small-sample expanding window learners. No global refit or label interpolation."""

from pathlib import Path

import numpy as np
from study_d3 import POOLS, ROOT, check, file_hash, read, seal

COLS = "depth train review direct blocks recent vol risk turn shift opmem rootmem last decay".split()
MIN = 18


def features(z):
    return (
        [float(z[k]) for k in COLS]
        + [int(z["op"] == k) for k in range(1, 9)]
        + [int(z["state"] == k) for k in range(4)]
    )


def design(rows, test):
    a = np.array([features(r) for r in rows])
    b = np.array([features(r) for r in test])
    mu = a.mean(0)
    sd = a.std(0)
    return [np.clip((x - mu) / np.where(sd > 1e-6, sd, 1), -3, 3) for x in (a, b)]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -25, 25)))


def logistic(x, y, test):
    base = (sum(y) + 4) / (len(y) + 8)
    offset = np.log(base / (1 - base))
    w = np.zeros(x.shape[1])
    for _ in range(10):
        p = sigmoid(offset + x @ w)
        h = x.T @ ((p * (1 - p))[:, None] * x) + 24 * np.eye(len(w))
        w -= np.linalg.solve(h, x.T @ (p - y) + 24 * w)
    return sigmoid(offset + test @ w)


def children(past):
    labels = []
    for j, r in enumerate(past[:-3]):
        nxt = [u for f in past[j + 1 : j + 4] for u in f["candidates"]]
        for c in r["candidates"]:
            match = [u for u in nxt if u["key"].rsplit("/", 1)[0] == c["key"]]
            if match:
                labels.append(dict(c, hit=int(any(x["y"] > 1e-7 for x in match))))
    return labels


def fit(past, current):
    rows = [x for f in past for x in f["candidates"]]
    n = len(rows)
    child = children(past)
    seed = [
        dict(
            base_p=0.5,
            logit=0.5,
            ridge=0.0,
            loss=0.0,
            knn=0.5,
            expected=0.0,
            prob=0.5,
            child_p=None,
            n=n,
            n_child=len(child),
        )
        for z in current
    ]
    if n < MIN:
        return seed
    x, test = design(rows, current)
    y = np.clip([r["y"] for r in rows], -80, 80)
    win = (y > 1e-7).astype(float)
    mean = (sum(win) + 4) / (n + 8)
    prob = logistic(x, win, test)
    outcomes = np.column_stack((y, np.maximum(-y, 0)))
    mu = outcomes.mean(0)
    coef = np.linalg.solve(x.T @ x + 80 * np.eye(x.shape[1]), x.T @ (outcomes - mu))
    estimate = mu + test @ coef
    future = [None] * len(test)
    if len(child) >= 12:
        a, b = design(child, current)
        future = logistic(a, np.array([v["hit"] for v in child]), b).tolist()
    for j, tmp in enumerate(test):
        order = np.argsort(np.square(x - tmp).sum(1), kind="stable")[:12]
        knn = (win[order].sum() + 6 * mean) / (len(order) + 6)
        nn = (y[order].sum() + 6 * mu[0]) / (len(order) + 6)
        gain, loss = estimate[j]
        p = 0.5 * prob[j] + 0.25 * knn + 0.25 * sigmoid(gain / 14)
        seed[j].update(
            logit=float(prob[j]),
            base_p=float(mean),
            ridge=float(gain),
            knn=float(knn),
            expected=float(0.75 * gain + 0.25 * nn),
            loss=float(max(0, loss)),
            prob=float(p),
            child_p=future[j],
        )
    return seed


def dataset():
    data = read(ROOT / "pools.json")
    check(data["code"] == file_hash(Path(__file__).with_name("study_d3.py")))
    return data["rows"]


def walk(data):
    for name in POOLS:
        rows = [r for r in data if r["pool"] == name]
        for i, r in enumerate(rows):
            past = [s for s in rows[:i] if s["maturity"] < r["first"]]
            check(i == r["i"])
            yield past, r


def train():
    out = []
    for past, r in walk(dataset()):
        test = r["candidates"]
        values = fit(past, test)
        last = max([x["maturity"] for x in past], default=-1)
        for z, a in zip(test, values, strict=True):
            out.append(
                dict(pool=r["pool"], t=r["t"], i=r["i"], slot=z["slot"], key=z["key"], last=last, **a)
            )
    check(len(out) == 216)
    seal(
        ROOT / "forecast.json",
        dict(code=file_hash(Path(__file__)), data=file_hash(ROOT / "pools.json"), pred=out),
    )
    print("Forecasts", len(out))
