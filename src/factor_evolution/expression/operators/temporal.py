from ..registry import Operator, first, ratio


def lag(args):
    return args[1].value


def lookback(args):
    return lag(args) - 1


def delay(x, n):
    return x.shift(n)


def delta(x, n):
    return x.diff(n)


def mean(x, n):
    return x.rolling(n, min_periods=n).mean()


def rolling_sum(x, n):
    return x.rolling(n, min_periods=n).sum()


def std(x, n):
    return x.rolling(n, min_periods=n).std(ddof=1)


def rank(x, n):
    return x.rolling(n, min_periods=n).rank(method="average", pct=True)


WINDOW = ("panel", "window")
OPS = (
    Operator("delay", 1, WINDOW, delay, first, lag, "Ref"),
    Operator("delta", 1, WINDOW, delta, first, lag, "Delta"),
    Operator("ts_mean", 1, WINDOW, mean, first, lookback, "Mean"),
    Operator("ts_sum", 1, WINDOW, rolling_sum, first, lookback, "Sum"),
    Operator("ts_std", 1, WINDOW, std, first, lookback, "Std"),
    Operator("ts_rank", 1, WINDOW, rank, ratio, lookback, "Rank"),
)
