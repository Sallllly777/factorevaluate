from ..registry import Operator, ratio


def location(high, low, close):
    spread = high - low
    value = (close - low) / spread.where(spread > 0)
    return value.mask(spread.eq(0), 0.5).where((low <= close) & (close <= high))


def diagnostics(high, low, close):
    complete = high.notna() & low.notna() & close.notna()
    valid = (low <= close) & (close <= high)
    return {
        "missing": int((~complete).values.sum()),
        "invalid_order": int((complete & ~valid).values.sum()),
        "flat": int((valid & high.eq(low)).values.sum()),
    }


OPS = (
    Operator(
        "close_location", 1, ("price", "price", "price"), location, ratio, diagnostics=diagnostics
    ),
)
