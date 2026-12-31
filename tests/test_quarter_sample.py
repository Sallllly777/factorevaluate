import json
import runpy
from pathlib import Path

import pandas as pd
import pytest

from factor_evolution.expression.compiler import compile_formula
from factor_evolution.expression.contracts import digest
from factor_evolution.expression.operators import PROFILES
from factor_evolution.expression.research import file_hash

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def sample():
    ledger = pd.read_csv(REPORTS / "filings_v2.csv", dtype=str)
    facts = pd.read_csv(ROOT / "contracts/public_quarters_2023_2025.csv", dtype=str)
    calendar = pd.bdate_range("2023-01-01", "2025-12-31")
    func = runpy.run_path(str(ROOT / "tools/quarter_checks.py"))["release_table"]
    return func, ledger, calendar, facts


def test_release_table_time_boundary_and_revisions():
    func, ledger, calendar, facts = sample()
    before, counts = func(ledger, calendar, facts)
    assert counts == {"releases": 44, "q3_checks": 26, "ttm_checks": 96, "yoy_available": 83}
    row = ledger[
        (ledger.symbol == "SH600519")
        & (ledger.period == "2024-03-31")
        & (ledger.field == "net_operating_cashflow_ytd_cny")
    ].copy()
    row["version"] = "synthetic_revision"
    row["published"] = "2025-02-10"
    row["value"] = "10000000"
    after, _ = func(pd.concat([ledger, row], ignore_index=True), calendar, facts)
    cutoff = pd.to_datetime(before.published) < pd.Timestamp("2025-02-10")
    pd.testing.assert_frame_equal(before.loc[cutoff], after.loc[cutoff])
    assert not before.cfo_ttm_cny.equals(after.cfo_ttm_cny)
    assert (pd.to_datetime(before.eligible_from) > pd.to_datetime(before.published)).all()


def test_wrong_q3_and_gap_rejected():
    func, ledger, calendar, facts = sample()
    with pytest.raises(ValueError, match="Incomplete reporting"):
        func(ledger[ledger.period != "2024-06-30"], calendar, facts)
    facts.loc[facts.q3_profit.notna(), "q3_profit"] = "1"
    with pytest.raises(ValueError, match="Reported single"):
        func(ledger, calendar, facts)


def test_seed_preview_and_archived_results():
    data = json.loads((REPORTS / "library_preview_v1.json").read_bytes())
    path = ROOT / data["source"]
    assert file_hash(path) == data["source_sha256"]
    source = json.loads(path.read_bytes())
    assert len(data["factors"]) == 6
    assert len(data["evaluations"]) == 42
    assert len(data["relations"]) == 3
    fields = {"close": "price", "high": "price", "low": "price", "volume": "shares"}
    for key, f in data["factors"].items():
        plan = compile_formula(f["tree"], fields, PROFILES["1.4"])
        assert plan.root.digest == key == data["aliases"][f["alias"]]
        assert {n.digest for n in plan.order} <= data["nodes"].keys()
    pairs = set()
    for row in data["evaluations"]:
        alias = data["factors"][row["formula_id"]]["alias"]
        stage = row["stage"]
        assert row["metrics_digest"] == digest(source["metrics"][alias][stage])
        pairs.add((alias, stage))
    assert len(pairs) == 42
    for edge in data["relations"]:
        assert set(edge["parents"]) <= set(data["nodes"][edge["child"]]["inputs"])
        assert edge["chronology_known"] is False
