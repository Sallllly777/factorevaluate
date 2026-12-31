"""Composition root. Avoid implicit package scanning or side effects at import."""

from ..registry import Registry
from . import (
    arithmetic,
    cross_section,
    disclosures,
    exposure,
    extended,
    pairwise,
    prices,
    stateful,
    statistics,
    temporal,
    transforms,
    weighted,
)

BASE = Registry((*arithmetic.OPS, *temporal.OPS, *cross_section.OPS, *prices.OPS))
V11 = BASE.extend(*transforms.OPS, *statistics.OPS, *pairwise.OPS)
V12 = V11.extend(weighted.EXP, *(op for op in stateful.OPS if op.name != "ts_ema"))
V13 = V12.extend(weighted.STEP, *extended.OPS, *(op for op in stateful.OPS if op.name == "ts_ema"))
DEFAULT = V13.extend(*exposure.OPS, *disclosures.OPS)
PROFILES = {"m1": BASE, "1.1": V11, "1.2": V12, "1.3": V13, "1.4": DEFAULT}
