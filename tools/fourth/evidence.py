"""Append-only records, strict action contract and idempotent reservations."""

from time import perf_counter

from factor_evolution.expression.contracts import digest
from factor_evolution.library.models import require_text
from factor_evolution.library.records import CLOCKS, stamp, utc


class Interrupted(BaseException):
    """Fault injection before commit, never converted to a negative research result."""


class Fault:
    def __init__(self, stage=None):
        self.stage = stage

    def __call__(self, stage):
        if stage == self.stage:
            self.stage = None
            raise Interrupted(stage)


def charge(meter, key, identity, unit, work, fault):
    # A single-writer replay may finish a live local reservation after a crash.
    # Expired and failed calls remain charged; no implicit second attempt.
    request = {unit: 1}
    try:
        ticket = meter.reserve(key, identity, request)
    except RuntimeError:
        last = [r for r in meter.history() if r["request"] == key][-1]
        if last["state"] != "reserved" or last["detail"]["input"] != identity:
            raise
        if last["detail"]["until"] <= stamp(meter.clock()):
            meter.recover()
            return {"failed": "expired"}
        ticket = {"scope": meter.id, "request": key, "attempt": last["attempt"], "reused": False}
    if ticket["reused"]:
        return ticket["result"]
    fault("reserved")
    try:
        result = work()
    except Exception as exc:
        meter.finish(ticket, error=str(exc))
        raise
    try:
        meter.finish(ticket, result=result)
    except TimeoutError:
        # An interrupted host can wake up long after the reservation expired.
        return {"failed": "expired"}
    return result


def invoke(meter, key, identity, unit, work, fault, recheck=False):
    meter.recover()
    rows = [r for r in meter.history() if r["request"] == key]
    if rows and (rows[-1]["detail"]["input"] != identity or rows[-1]["detail"]["charge"][unit] != 1):
        raise ValueError("Attempt identity changed")
    if rows and rows[-1]["state"] in ("expired", "failed"):
        return {"failed": rows[-1]["state"]}
    v = charge(meter, key, identity, unit, work, fault)
    if recheck and rows and v != work():
        raise ValueError("Independent recomputation drift")
    return v


def validate(proposal, parent, allowed, visible):
    if not isinstance(proposal, dict) or set(proposal) != {
        "parent",
        "action",
        "parameter",
        "hypothesis",
        "evidence",
    }:
        raise ValueError("Unknown proposal fields")
    require_text(proposal["hypothesis"])
    a = proposal["action"]
    p = proposal["parameter"]
    refs = proposal["evidence"]
    if (
        proposal["parent"] != parent
        or not isinstance(a, str)
        or a not in allowed
        or not any(type(p) is type(x) and p == x for x in allowed[a])
        or not isinstance(refs, list)
        or any(type(k) != str or k not in visible for k in refs)
        or len(refs) != len(set(refs))
        or len(proposal["hypothesis"]) > 400
    ):
        raise ValueError("Unauthorized proposal")
    return proposal


class Trail:
    def __init__(self, store, scope, valuation, protocol):
        self.store = store
        self.scope = scope
        self.valuation = valuation
        self.protocol = protocol
        self.cut = stamp(valuation + "T16:00:00+08:00")

    def add(self, g, seat, stage, packet, category="fact", parents=()):
        kind = {
            "proposal": "hypothesis",
            "decision": "decision",
            "pair": "pair",
            "allocation": "policy",
        }.get(stage, "result")
        if kind == "hypothesis":
            kind = "note"
            category = "hypothesis"
        body = {
            "scope": self.scope,
            "g": g,
            "seat": seat,
            "stage": stage,
            "valuation": self.valuation,
            "protocol": self.protocol,
            "packet": packet,
            "cost_bp": 5,
        }
        return self.store.put(
            key=f"{self.scope}/{g}/{seat}/{stage}",
            kind=kind,
            body=body,
            category=category,
            times=dict.fromkeys(CLOCKS, self.cut),
            parents=parents,
        )

    def memory(self, g, as_of=None):
        # Inserted is the actual local clock. Replay order is an additional restriction.
        rows = self.store.view(as_of or utc(), kind="decision")
        return {r["id"]: r["body"] for r in rows if self.allows(r["body"], g)}

    def allows(self, b, g):
        return (
            b["scope"] == self.scope
            and b["g"] < g
            and b["valuation"] <= self.valuation
            and b["stage"] == "decision"
            and b["protocol"] == self.protocol
            and b["packet"]["outcome"] in ("accepted", "rejected")
        )


def comparable(left, right):
    if left != right or any(
        k not in left for k in ("mask", "risk", "fee", "execution", "start", "stop", "snapshot")
    ):
        raise ValueError("Incompatible evaluation protocol")


def measured(db, scope, key, fn):
    started = perf_counter()
    state = "completed"
    try:
        return fn()
    except BaseException:
        state = "interrupted_or_failed"
        raise
    finally:
        db.execute(
            "INSERT INTO runtime VALUES(?,?,?,?,?)",
            (scope, key, stamp(utc()), perf_counter() - started, state),
        )


def record_hashes(db):
    rows = db.execute("SELECT id,spec,inserted FROM records ORDER BY rowid")
    return digest([list(r) for r in rows])
