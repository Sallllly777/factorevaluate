"""Transactional logical ceilings, cost holds and crash recovery for local experiments."""

import json
from datetime import timedelta
from types import MappingProxyType

from ..expression.contracts import digest
from .models import encode, require_text
from .records import stamp, utc
from .schema import writer

UNITS = ("expressions", "accounts", "model_calls", "tokens", "micro_cny")
METERED = ("tokens", "micro_cny")


def units(values):
    if not isinstance(values, dict) or set(values) - set(UNITS):
        raise ValueError("Invalid quota keys")
    if any(type(x) is not int or x < 0 for x in values.values()):
        raise ValueError("Quota units must be nonnegative integers")
    return {k: values.get(k, 0) for k in UNITS}


class Budget:
    """One immutable scope per task, policy arm and fold. A retry needs a fresh reservation."""

    def __init__(self, db, task, arm, fold, limits, *, clock=utc):
        require_text(task, arm, fold)
        self.id = digest(["budget@1", task, arm, fold])
        self.limits = MappingProxyType(units(limits))
        self.clock = clock
        self.db = db
        spec = encode([task, arm, fold, self.limits.copy()])
        with writer(db):
            db.execute("INSERT OR IGNORE INTO budgets VALUES(?,?)", (self.id, spec))
            if db.execute("SELECT spec FROM budgets WHERE id=?", (self.id,)).fetchone()[0] != spec:
                raise ValueError("Frozen budget differs")

    def _log(self, key, attempt, state, detail):
        self.db.execute(
            "INSERT INTO journal(scope,request,attempt,state,occurred,detail) VALUES(?,?,?,?,?,?)",
            (self.id, key, attempt, state, stamp(self.clock()), encode(detail)),
        )

    def history(self):
        rows = self.db.execute("SELECT * FROM journal WHERE scope=? ORDER BY seq", (self.id,))
        return [{**dict(x), "detail": json.loads(x["detail"])} for x in rows]

    def _latest(self):
        return {(r["request"], r["attempt"]): r for r in self.history()}

    def status(self):
        charged = units({})
        held = units({})
        executions = hits = failed = 0
        for row in self._latest().values():
            d = row["detail"]
            field = held if row["state"] == "reserved" else charged
            for k in UNITS:
                field[k] += d["charge"][k]
            executions += int(d["physical"])
            hits += int(row["state"] == "cache")
            failed += int(row["state"] in ("failed", "expired"))
        return {
            "scope": self.id,
            "limits": self.limits.copy(),
            "charged": charged,
            "reserved": held,
            "remaining": {k: self.limits[k] - charged[k] - held[k] for k in UNITS},
            "physical_attempts": executions,
            "cache_hits": hits,
            "failed": failed,
        }

    def reserve(self, key, identity, request, *, ttl=300, retry=False, cache=True):
        require_text(key)
        if (
            type(ttl) is not int
            or not 0 < ttl <= 86400
            or not isinstance(identity, dict)
            or not identity
        ):
            raise ValueError("Invalid lease or computation identity")
        requested = units(request)
        if not any(requested[k] for k in ("expressions", "accounts", "model_calls")):
            raise ValueError("Missing logical work unit")
        spec = digest([self.id, identity, requested])
        with writer(self.db):
            current = self._latest()
            attempts = [v for (k, _), v in current.items() if k == key]
            if attempts:
                prev = attempts[-1]
                if prev["detail"]["identity"] != spec:
                    raise ValueError("Request changed")
                if prev["state"] in ("done", "cache"):
                    return {"reused": True, "result": prev["detail"]["result"]}
                if prev["state"] == "reserved" or not retry:
                    raise RuntimeError("Pending or failed request. Recover or explicitly retry.")
            number = len(attempts) + 1
            hit = (
                next(
                    (
                        v
                        for v in current.values()
                        if v["state"] == "done" and v["detail"]["identity"] == spec
                    ),
                    None,
                )
                if cache
                else None
            )
            cost = requested.copy()
            if hit:
                for k in METERED:
                    cost[k] = 0
            remaining = self.status()["remaining"]
            if any(cost[k] > remaining[k] for k in UNITS):
                raise ValueError("Budget exceeded")
            deadline = stamp(self.clock() + timedelta(seconds=ttl))
            data = {
                "identity": spec,
                "input": identity,
                "charge": cost,
                "physical": not bool(hit),
                "until": deadline,
            }
            if hit:
                data.update(result=hit["detail"]["result"], origin=hit["seq"])
                self._log(key, number, "cache", data)
                return {"reused": True, "result": data["result"]}
            self._log(key, number, "reserved", data)
            return {"request": key, "attempt": number, "scope": self.id, "reused": False}

    def finish(self, ticket, *, result=None, error=None, actual=None):
        if ticket["scope"] != self.id:
            raise ValueError("Wrong account")
        key, attempt = ticket["request"], ticket["attempt"]
        with writer(self.db):
            row = self._latest().get((key, attempt))
            if not row or row["state"] != "reserved":
                raise ValueError("Inactive or stale lease")
            data = row["detail"]
            late = stamp(self.clock()) >= data["until"]
            if not late and actual is not None:
                if not isinstance(actual, dict) or set(actual) - set(METERED):
                    raise ValueError("Only measured usage can be reconciled")
                units(actual)
                if any(v > data["charge"][k] for k, v in actual.items()):
                    raise ValueError("Usage exceeds reservation")
                data["charge"].update(actual)
            state = "expired" if late else "failed" if error is not None else "done"
            if state == "done":
                data.update(result=result)
            else:
                data["error"] = "lease_expired" if late else str(error)
            self._log(key, attempt, state, data)
        if late:
            raise TimeoutError("Late result discarded")

    def recover(self):
        # Unknown spend is conservatively retained. The next attempt cannot reuse that lease.
        with writer(self.db):
            expired = []
            for (key, i), row in self._latest().items():
                d = row["detail"]
                if row["state"] == "reserved" and d["until"] <= stamp(self.clock()):
                    self._log(key, i, "expired", {**d, "error": "interrupted"})
                    expired.append(key)
            return expired

    def run(self, key, identity, request, fn, **options):
        ticket = self.reserve(key, identity, request, **options)
        if ticket["reused"]:
            return ticket["result"]
        try:
            result = fn()
            encode(result)
        except Exception as exc:
            self.finish(ticket, error=type(exc).__name__)
            raise
        self.finish(ticket, result=result)
        return result
