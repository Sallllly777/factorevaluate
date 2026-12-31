"""Event accounting checks using the independently reviewed 2025 cases."""
import json
from pathlib import Path

import pytest

from factor_evolution.data.exits import settle_exit


EVENTS = {e["symbol"]: e for e in json.loads(
    (Path(__file__).resolve().parents[1] / "contracts/cn_exits_2025.json").read_text(encoding="utf8")
)}


def test_share_listing_alone_does_not_prove_account_credit():
    e = EVENTS["SH600837"]
    early = settle_exit(e, 100, "2025-03-02")
    assert early["status"] == "before_record" and early["successor"] is None
    no_credit = settle_exit(e, 100, "2025-03-17")
    assert no_credit["shares_available"] == 0 and no_credit["unresolved_shares"] == 100
    for day, credit in [("2025-03-14","2025-03-13"), ("2025-03-17","2025-03-18")]:
        assert settle_exit(e, 100, day, credited_on=credit)["shares_available"] == 0
    settled = settle_exit(e, 100, "2025-03-17", credited_on="2025-03-14")
    assert settled["shares_available"] == 62 and settled["successor"] == "SH601211"
    assert settled["status"] == "settled" and settled["cash_available"] == 0


def test_exchange_tail_is_not_cash_or_automatic_rounding():
    e = EVENTS["SH601989"]
    terms = dict(event=e, shares=100, as_of=e["listed"], credited_on=e["listed"])
    floor = settle_exit(**terms)
    assert floor["theoretical_shares"] == 13.39
    assert floor["shares_available"] == 13 and floor["fraction_pending"]
    assert floor["cash_available"] == 0
    for n in (13, 14):
        final = settle_exit(**terms, allocated_shares=n)
        assert final["shares_available"] == n and not final["fraction_pending"]
    with pytest.raises(ValueError):
        settle_exit(**terms, allocated_shares=15)
    # Changing the future allocation cannot reveal the later lottery result today.
    assert settle_exit(e, 100, "2025-09-10", credited_on=e["listed"], allocated_shares=14) == (
        settle_exit(e, 100, "2025-09-10"))


def test_election_and_cash_are_separate():
    e = EVENTS["SH600705"]
    assert settle_exit(e, 100, "2025-05-27")["status"] == "pending_election"
    assert settle_exit(e, 100, "2025-05-27", accepted_shares=0)["status"] == "unexercised"
    assert settle_exit(e, 100, "2025-05-27", accepted_shares=100)["cash_available"] == 0
    scenario = dict(accepted_shares=80, credited_on="2025-05-06")
    assert settle_exit(e, 100, "2025-04-25", **scenario)["status"] == "pending_election"
    assert settle_exit(e, 100, "2025-04-28", **scenario)["status"] == "pending_transfer"
    assert settle_exit(e, 100, "2025-05-05", **scenario)["cash_available"] == 0
    now = settle_exit(e, 100, "2025-05-06", **scenario)
    assert now["status"] == "partial_cash" and now["cash_available"] == 283.2
    assert now["unresolved_shares"] == 20
    with pytest.raises(ValueError):
        settle_exit(e, 100, "2025-05-06", accepted_shares=101)


def test_missing_terms_stay_unresolved():
    result = settle_exit({"symbol":"X", "type":"liquidation"}, 200, "2025-06-10")
    assert result["unresolved_shares"] == 200 and result["status"] == "unresolved"
    e = dict(symbol="X", type="cash", record_date="2025-06-09", cash_per_share=3.0)
    assert settle_exit(e, 50, "2025-06-10", credited_on="2025-06-10")["cash_available"] == 150
    with pytest.raises(ValueError):
        settle_exit(e, 50, "2025-06-10", credited_on="2025-06-08")
