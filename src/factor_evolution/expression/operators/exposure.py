"""Equal-weight, same-date industry transforms and Frisch-Waugh-Lovell residuals."""

import numpy as np
import pandas as pd

from ..registry import Operator, ratio


def grouped(x, group, method):
    # A day's raw codes are only comparable inside that date.
    n, k = x.shape
    df = pd.DataFrame(
        {"x": x.to_numpy().ravel(), "g": group.to_numpy().ravel(), "t": np.repeat(np.arange(n), k)}
    )
    df = df.dropna()
    df = df[df.g.ne("")]
    by = df.groupby(["t", "g"], sort=False).x
    count = by.transform("count")
    if method == "rank":
        val = by.rank(method="average", pct=True)
    else:
        val = df.x - by.transform("mean")
        if method == "zscore":
            scale = by.transform("std", ddof=0)
            val = val / scale.where(scale.gt(0))
    out = np.full(n * k, np.nan)
    out[df.index] = val.where(count.ge(3)).values
    return pd.DataFrame(out.reshape(n, k), index=x.index, columns=x.columns)


def rank(x, g):
    return grouped(x, g, "rank")


def demean(x, g):
    return grouped(x, g, "demean")


def zscore(x, g):
    return grouped(x, g, "zscore")


def residual(x, group, *controls):
    # Remove the intercept or industry fixed effects, then fit all remaining
    # columns jointly. Reject non-identifiable regressions instead of hiding them.
    data = np.stack([p.to_numpy(dtype=float) for p in (x, *controls)], axis=-1)
    out = np.full(x.shape, np.nan)
    labels = None if group is None else group.to_numpy()
    for t, row in enumerate(data):
        ok = np.isfinite(row).all(axis=1)
        if labels is not None:
            cats = labels[t]
            ok &= pd.notna(cats)
            pos = np.flatnonzero(ok)
            codes = pd.factorize(cats[pos], sort=False)[0]
            ok[pos] = (np.bincount(codes)[codes] >= 3) & (cats[pos] != "")
            groups = pd.factorize(cats[ok], sort=False)[0]
        else:
            groups = np.zeros(ok.sum(), dtype=int)
        counts = np.bincount(groups)
        if len(groups) <= len(counts) + len(controls):
            continue
        z = row[ok].copy()
        sums = np.zeros((len(counts), z.shape[1]))
        np.add.at(sums, groups, z)
        z -= (sums / counts[:, None])[groups]
        y, design = z[:, 0], z[:, 1:]
        scales = np.linalg.norm(design, axis=0)
        if np.any(scales <= 1e-12 * np.linalg.norm(row[ok, 1:], axis=0)):
            continue
        design /= scales
        b, _, r, _ = np.linalg.lstsq(design, y, rcond=1e-10)
        if r == len(controls):
            err = y - design @ b
            if np.linalg.norm(err) > 1e-12 * np.linalg.norm(row[ok, 0]):
                out[t, ok] = err
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def size_residual(x, size):
    return residual(x, None, size)


def neutral(x, industry, size, beta, vol, liquidity):
    return residual(x, industry, size, beta, vol, liquidity)


def styles(x, size, beta, vol, liquidity):
    return residual(x, None, size, beta, vol, liquidity)


PAIR = ("panel", "group")
CONTROLS = ("ratio_panel",) * 4
KW = {"scope": "cross_section", "missing": "complete_case_min_group_3"}
OLS = {"scope": "cross_section", "missing": "complete_case_full_rank"}
OPS = (
    Operator("group_rank", 1, PAIR, rank, ratio, rule="Average tied percentile within industry", **KW),
    Operator("group_neutralize", 1, PAIR, demean, rule="Subtract eligible industry mean", **KW),
    Operator(
        "group_zscore",
        1,
        PAIR,
        zscore,
        ratio,
        rule="Population standard deviation within industry",
        **KW,
    ),
    Operator(
        "cs_resid",
        1,
        ("panel", "ratio_panel"),
        size_residual,
        rule="OLS residual, intercept and one control",
        **OLS,
    ),
    Operator(
        "cs_style_neut",
        1,
        ("panel", *CONTROLS),
        styles,
        rule="OLS with intercept and four continuous exposures",
        **OLS,
    ),
    Operator(
        "cs_regression_neut",
        1,
        (*PAIR, *CONTROLS),
        neutral,
        rule="Industry fixed effects plus four continuous controls, groups of at least three",
        **KW,
    ),
)
