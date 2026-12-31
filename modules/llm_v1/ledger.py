"""Single-flight, immutable logical tasks. Reservations survive connection loss."""

import re
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal

from protocol import (
    ABSTAIN,
    CFG,
    MODEL,
    PRICE,
    VERSION,
    accrual,
    canonical,
    decision,
    parse,
    request,
    require,
    reserve,
    sha,
    usage,
)


def now():
    return datetime.now(timezone.utc).isoformat()


def identifier(x):
    require(
        type(x) is str
        and re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", x)
        and not x.lower().startswith("sk-")
    )
    return x


class Book:
    build = staticmethod(request)
    interpret = staticmethod(decision)
    template = VERSION

    def quota(self, role):
        return CFG["roles"][role][0]

    def __init__(self, path, provider, limits=(0, 0, 0)):
        require(provider in ("mock", "deepseek"))
        self.provider = provider
        self.limits = limits
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS calls (
        task TEXT PRIMARY KEY, run TEXT, provider TEXT, digest TEXT, role TEXT,
        started TEXT, tokens INTEGER, micro INTEGER, status TEXT, receipt TEXT, external TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS settlements(ref TEXT PRIMARY KEY,run TEXT UNIQUE,record TEXT);
        """)

    def close(self):
        self.db.close()

    def call(self, run, task, packet, transport):
        identifier(run)
        identifier(task)
        role = packet["role"]
        body = self.build(packet)
        key = sha([self.provider, run, task])
        h = sha([self.template, body, PRICE])
        tok, cny = reserve(role)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            prev = self.db.execute("SELECT digest,receipt FROM calls WHERE task=?", (key,)).fetchone()
            if prev:
                require(prev[0] == h)
                return dict(parse(prev[1]), cached=True)
            require(not self.db.execute("SELECT 1 FROM settlements WHERE run=?", (run,)).fetchone())
            count, a, b, held, roles = self.db.execute(
                """SELECT count(*),coalesce(sum(tokens),0),coalesce(sum(micro),0),
            coalesce(sum(status in ('pending','unknown','over_limit')),0),coalesce(sum(role=?),0) FROM calls""",
                (role,),
            ).fetchone()
            require(
                not held
                and roles < self.quota(role)
                and all(x <= y for x, y in zip((1 + count, a + tok, b + cny), self.limits, strict=True))
            )
            rec = dict(
                provider=self.provider,
                endpoint="api.deepseek.com" if self.provider == "deepseek" else "local",
                role=role,
                run=run,
                task=task,
                attempt=1,
                model=MODEL,
                expected=PRICE["version"],
                version=self.template,
                hash=h,
                reserved_micro=cny,
                reserved_tokens=tok,
                rate_date=CFG["rate_date"],
                rate=PRICE,
                cache_rate=["0.04", "0.02"],
                currency="CNY",
                started=now(),
                state="pending",
                http=None,
                usage=None,
                decision=ABSTAIN.copy(),
                cached=False,
                credential="tty" if self.provider == "deepseek" else "none",
            )
            self.db.execute(
                "INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,NULL)",
                (key, run, self.provider, h, role, rec["started"], tok, cny, "pending", canonical(rec)),
            )
        rec["state"] = "unknown"
        try:
            code, raw = transport(body)
            require(type(code) is int and 100 <= code < 600)
            rec["http"] = code
            require(code == 200)
            obj = parse(raw)
            rec["request_id"] = identifier(obj["id"])
            u = usage(obj["usage"])
            rec.update(
                usage=u,
                reported=identifier(obj["model"]),
                accrual_cny={band: str(accrual(u, band)) for band in ("peak", "offpeak")},
            )
            require(obj["model"] in (MODEL, PRICE["version"]))
            _, cap, out = CFG["roles"][role]
            rec["state"] = "over_limit"
            require(u["hit"] + u["miss"] <= cap and u["output"] <= out)
            rec["state"] = "invalid"
            (choice,) = obj["choices"]
            require(
                choice["finish_reason"] == "stop"
                and not choice["message"].get("tool_calls")
                and not choice["message"].get("function_call")
            )
            rec["decision"] = self.interpret(packet, parse(choice["message"]["content"]))
            rec["state"] = "valid"
        except Exception:
            # Provider text, HTTP bodies and exceptions may contain secrets.
            rec["decision"] = ABSTAIN.copy()
        rec["ended"] = now()
        with self.db:
            try:
                self.db.execute(
                    "UPDATE calls SET status=?,receipt=?,external=? WHERE task=?",
                    (rec["state"], canonical(rec), rec.get("request_id"), key),
                )
            except sqlite3.IntegrityError:
                rec.update(state="unknown", decision=ABSTAIN.copy(), duplicate_id=True)
                self.db.execute(
                    "UPDATE calls SET status=?,receipt=? WHERE task=?", ("unknown", canonical(rec), key)
                )
        return rec

    def reconcile(self, bill):
        # One isolated run per invoice. All requests including invalid completions count.
        require(
            set(bill)
            == set(
                "provider run model currency ref billed_at status ids hit miss output total credit cash".split()
            )
        )
        require(
            bill["provider"] == self.provider
            and bill["model"] == MODEL
            and bill["currency"] == "CNY"
            and bill["status"] == "settled"
        )
        run = identifier(bill["run"])
        ref = identifier(bill["ref"])
        require(datetime.fromisoformat(bill["billed_at"]).utcoffset() is not None)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            rows = [
                parse(x[0]) for x in self.db.execute("SELECT receipt FROM calls WHERE run=?", (run,))
            ]
            require(
                rows
                and all(
                    r["provider"] == self.provider and r["state"] in ("valid", "invalid") for r in rows
                )
            )
            require(
                isinstance(bill["ids"], list)
                and sorted(bill["ids"]) == sorted(r["request_id"] for r in rows)
            )
            for k in ["hit", "miss", "output"]:
                require(type(bill[k]) is int and sum(r["usage"][k] for r in rows) == bill[k])
            total, credit, cash = [Decimal(str(bill[k])) for k in ("total", "credit", "cash")]
            require(
                all(
                    x.is_finite() and x >= 0 and x.as_tuple().exponent >= -12 and x < 1000000
                    for x in (total, credit, cash)
                )
                and total == credit + cash
            )
            self.db.execute("INSERT INTO settlements VALUES (?,?,?)", (ref, run, canonical(bill)))
        return str(cash)
