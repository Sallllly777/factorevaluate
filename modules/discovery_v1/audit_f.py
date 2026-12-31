"""Read normalized receipts. The wire response must have two rows, but the ledger stores only valid trees."""

import sqlite3
from contextlib import closing
from decimal import Decimal

from resume_f import ARMS, DB, D, fees, parse, require, saved, tree, verify


def audit():
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("pragma integrity_check").fetchone()[0] == "ok")
        rows = saved(db)
        require(len(rows) == 47)
        verify(rows)
        for j, r in enumerate(rows[2:]):
            i, h = divmod(j, 3)
            ans = []
            if r["state"] == "valid":
                ans = r["decision"]["ideas"]
                require(1 <= len(ans) <= 2 and len({tree(x[1]) for x in ans}) == len(ans))
                require(all(type(k) is int and k in range(1, 6) for k, _ in ans))
            require(ans == parse((D / f"reply{i + 1}.json").read_bytes())[ARMS[h]])
        f = fees(rows)
        require(Decimal(f["tariff_cny"]) <= Decimal(".44"))
        f.update(
            balance=[parse(x[0]) for x in db.execute("select data from debit")],
            cash_invoice=None,
            calls=len(rows),
        )
        return f
