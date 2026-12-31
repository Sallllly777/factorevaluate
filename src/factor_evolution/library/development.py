"""Bound the published-score evaluator to an explicit development slice.

Only the host owns the full market fixture. The proposal function gets a parent
recipe, a generation and a slot. It does not receive the fixture or sealed rows.
"""

from datetime import timedelta, timezone

from ..evaluation.incremental import simulate
from ..expression.contracts import digest
from .evolution import evolve
from .population import rank_ic
from .portfolios import plan_id, render
from .records import stamp
from .study import panel_hash

CN = timezone(timedelta(hours=8))


class Development:
    def __init__(self, data, cutoff, *, start=60):
        cutoff = stamp(cutoff)
        days = data["mask"].index
        # A date is available only after its daily close; fully purge the last two labels.
        closes = [stamp(d.to_pydatetime().replace(hour=15, tzinfo=CN)) for d in days]
        stop = sum(d <= cutoff for d in closes) - 2
        if not 60 <= start < stop or not days.is_monotonic_increasing or not days.is_unique:
            raise ValueError("Invalid development window")
        task = data["task"]
        if (
            task.cost_bp != 5
            or task.timezone != "Asia/Shanghai"
            or str(days[stop + 1].date()) > task.data_cutoff
        ):
            raise ValueError("Unsupported evaluation settings")
        self.start, self.stop = start, stop
        self.data = data
        self.mask = data["mask"].iloc[:stop]
        self.scores = {data["ids"][k]: v.iloc[:stop] for k, v in data["scores"].items()}
        self.labels = data["label"].iloc[start:stop]
        self.context = {
            "snapshot": task.snapshot,
            "mask": panel_hash(self.mask),
            "cost_bp": task.cost_bp,
            "risk": "fixed_exposure_raw",
            "dates": digest([str(t.date()) for t in days[start : stop + 2]]),
            "execution": task.execution,
            "valuation": closes[stop + 1],
        }
        self.cutoff = cutoff

    def score(self, candidate):
        plan = candidate["plan"]
        plan_id(plan)
        return render(plan, self.scores, self.mask)

    def screen(self, candidate):
        x = self.score(candidate).iloc[self.start :]
        ic = rank_ic(x, self.labels).dropna()
        if len(ic) < 0.8 * len(x):
            raise ValueError("Insufficient label coverage")
        return {"score": float(ic.mean()), "role": candidate["role"], "family": candidate["family"]}

    def account(self, candidate):
        score = self.score(candidate).reindex(self.data["mask"].index)
        a = simulate(self.data, score, self.start, self.stop, digest(self.context))
        return {**self.context, "net_bp": float(a.daily.net_bp.mean())}

    def run(
        self,
        store,
        seeds,
        propose,
        *,
        arm,
        fold,
        policy,
        version,
        max_drawdown_bp,
        max_exposure,
        retry=False,
    ):
        protocol = {
            **self.context,
            "cutoff": self.cutoff,
            "arm": arm,
            "fold": fold,
            "policy": policy,
            "version": version,
            "max_drawdown_bp": max_drawdown_bp,
            "max_exposure": max_exposure,
            "task": self.data["task"].id,
        }
        if store.sources != frozenset({"local"}):
            raise ValueError("Only local development evidence allowed")
        return evolve(store, protocol, seeds, propose, self.screen, self.account, retry=retry)
