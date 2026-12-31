from ..registry import Operator, ratio


def rank(x):
    return x.rank(axis=1, pct=True, method="average")


OPS = (
    Operator(
        "cs_rank",
        1,
        ("panel",),
        rank,
        ratio,
        scope="cross_section",
        missing="exclude",
        rule="Average tied rank divided by eligible count",
    ),
)
