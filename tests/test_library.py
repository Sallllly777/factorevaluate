import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from factor_evolution.library import Library, archive, import_results, import_seed, seed_task
from factor_evolution.library.schema import writer

ROOT = Path(__file__).resolve().parents[1]
CAP = json.loads((ROOT / "examples/library_cap05.json").read_bytes())


@pytest.fixture
def lib(plain_dir, monkeypatch):
    # Unit tests need only the pinned report pair. The real CLI verifies local panels too.
    monkeypatch.setattr(archive, "_artifacts", lambda root, report: {})
    with Library(plain_dir / "f.sqlite3", seed_task(ROOT)) as library:
        yield library


@pytest.fixture
def seeded(lib):
    assert import_seed(lib, ROOT)
    return lib


def test_seed_replay_and_evaluation_identity(seeded):
    before = seeded.audit()
    assert not import_seed(seeded, ROOT)
    assert before == seeded.audit()
    counts = before["database_counts"]
    assert (counts["factors"], counts["nodes"], counts["evaluations"], counts["edges"]) == (
        6,
        20,
        42,
        5,
    )
    assert len(seeded.list("reversal_volume")) == 2
    src = json.loads((ROOT / "reports/neutral_v1.json").read_bytes())
    for row in seeded.list():
        results = seeded.evaluations(row["factor"])
        assert len(results) == 7 and len({r["id"] for r in results}) == 7
        for result in results:
            assert result["metrics"] == src["metrics"][row["alias"]][result["stage"]]
            assert result["spec"]["cost_bp"] == 5 and result["spec"]["days"] == 907
    assert all(
        e["outcome"] == "inferred" and e["request"]["chronology_known"] is False
        for e in seeded.history()
    )


def test_recovery_after_interrupted_import(lib, monkeypatch):
    original = archive._insert

    def stop(*args):
        original(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(archive, "_insert", stop)
        with pytest.raises(KeyboardInterrupt):
            import_seed(lib, ROOT)
    assert not any(lib.audit()["database_counts"].values())
    assert import_seed(lib, ROOT)
    assert lib.audit()["database_counts"]["evaluations"] == 42


def test_drift_rejected_even_for_retry(seeded, plain_dir):
    (plain_dir / "reports").mkdir()
    (plain_dir / archive.PREVIEW).write_bytes((ROOT / archive.PREVIEW).read_bytes())
    (plain_dir / "reports/neutral_v1.json").write_text("{}")
    with pytest.raises(ValueError, match="Archive file changed"):
        import_seed(seeded, plain_dir)
    assert seeded.audit()["database_counts"]["evaluations"] == 42


def test_templates_roundtrip_component_reuse_and_dag(seeded):
    assert seeded.related("cap02") == ["AV"]
    assert seeded.related("cap02", recursive=True) == ["A", "AV", "V"]
    assert seeded.related("A", direction="children") == ["AV", "R"]
    assert seeded.uses("reversal") == ["A", "AV", "R", "cap02"]
    assert seeded.uses("mean_volume") == ["AV", "V", "cap02"]
    assert len(seeded.parts("template")) == 4
    for part in seeded.parts():
        assert seeded.instantiate(part["name"]).root.digest == part["node"]
    assert seeded.instantiate(
        "product", {"right": {"part": "low_close"}}
    ).root.digest == seeded.resolve("R")
    assert seeded.assemble("AV", [{"path": [1], "ref": "B"}]).root.digest == seeded.resolve("R")
    assert seeded.instantiate("rank_reversal", {"window": {"value": 5}}).root.digest != seeded.resolve(
        "A"
    )
    with pytest.raises(ValueError, match="Overlapping"):
        seeded.assemble("AV", [{"path": [0], "ref": "V"}, {"path": [0, 0], "ref": "A"}])
    with pytest.raises(ValueError, match="Invalid edit"):
        seeded.assemble("A", [{"path": [-1], "ref": "V"}])
    with pytest.raises(ValueError, match="State operators"):
        seeded.instantiate("product", {"left": {"ref": "cap02"}})
    with pytest.raises(ValueError, match="Group labels"):
        seeded.instantiate("product", {"left": {"value": {"field": "industry"}}})
    with pytest.raises(ValueError, match="version conflict"):
        seeded.define_part("reversal", "signal", "V")
    seeded.define_part("reversal", "signal", "V", version=2)
    assert seeded.instantiate("reversal", version=2).root.digest == seeded.resolve("V")
    assert seeded.instantiate("reversal").root.digest == seeded.resolve("A")


def test_revisit_retry_and_multiple_parents(seeded):
    event = seeded.register(**CAP)
    assert event == seeded.register(**CAP)
    assert event["outcome"] == "birth" and event["detail"] == {"before": 0.02, "after": 0.05}
    assert seeded.evaluations("cap05") == []
    assert seeded.related("cap05") == ["cap02"]
    with pytest.raises(ValueError, match="Request ID"):
        seeded.register(**dict(CAP, reason="unrelated"))
    alt = seeded.register(
        **dict(
            CAP,
            request_id="alt",
            path=[],
            parents=["AV", "V"],
            formula=seeded.get("cap05")["tree"],
            alias="alternative",
        )
    )
    assert alt["outcome"] == "revisit" and len(alt["parents"]) == 2
    revert = seeded.register(
        **dict(
            CAP,
            request_id="back",
            alias="cap02",
            parents=["cap05"],
            formula=seeded.get("cap02")["tree"],
        )
    )
    assert revert["outcome"] == "revisit"
    assert "cap05" not in seeded.related("cap02", recursive=True)
    assert seeded.audit()["database_counts"]["factors"] == 7
    assert len(seeded.history("cap05")) == 3
    combo = seeded.register(
        **dict(
            CAP,
            request_id="combined",
            alias="AB",
            family="mix",
            formula=seeded.instantiate("product", {"left": {"ref": "B"}}).root.tree(),
            parents=["B", "V"],
            path=[],
            edit="cross",
        )
    )
    assert combo["outcome"] == "birth" and seeded.related("AB") == ["B", "V"]


def test_cycle_and_mutation_guards(seeded):
    n = len(seeded.history())
    with pytest.raises(sqlite3.IntegrityError, match="Lineage cycle"), writer(seeded.db):
        seeded._event("bad", {}, "birth", seeded.resolve("A"), {}, [seeded.resolve("cap02")])
    assert len(seeded.history()) == n
    with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
        seeded.db.execute("DELETE FROM evaluations")
    with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
        seeded.db.execute("UPDATE tasks SET spec='{}'")
    with pytest.raises(ValueError, match="Alias conflict"):
        seeded.register(**dict(CAP, alias="AV"))
    assert len(seeded.history()) == n


@pytest.mark.parametrize(
    "formula",
    [
        "group_rank(close,close)",
        "missing",
        "cs_rank(delta_cap(close,0.1))",
        "delta_cap(cs_rank(-delta(close,5))*cs_rank(volume/ts_mean(volume,20)),0.05)",
    ],
)
def test_invalid_or_undeclared_changes(seeded, formula):
    event = seeded.register(**dict(CAP, formula=formula))
    assert event["outcome"] == "rejected" and event["child"] is None and event["detail"]["error"]
    assert len(seeded.list()) == 6


def test_task_scope_and_identity(seeded, plain_dir):
    task = replace(seeded.task, cost_bp=10)
    assert task.id != seeded.task_id
    with Library(plain_dir / "f.sqlite3", task) as other:
        assert not other.list()
        with pytest.raises(ValueError, match="Historical task"):
            import_seed(other, ROOT)
        event = other.register(
            **dict(
                CAP,
                formula="cs_rank( neg(delta(close, 3)) )",
                alias="rev",
                parents=[],
                path=[],
                family="price_reversal",
            )
        )
        assert event["child"] == seeded.resolve("A")
        assert other.evaluations("rev") == []
        with pytest.raises(KeyError):
            seeded.resolve("rev")
    with pytest.raises(ValueError):
        replace(task, data_cutoff="2024-01-01")
    with pytest.raises(ValueError):
        replace(task, budget={"tokens": -1})


def test_additional_versioned_experiment(seeded, plain_dir):
    path = plain_dir / "results.json"
    task = seeded.task
    row = {
        "formula_id": seeded.resolve("A"),
        "stage": "raw",
        "mask": "test_only",
        "transform": "s",
        "metrics": {"rank_ic": None},
    }
    doc = {
        "format": "factor-results@1",
        "task_id": task.id,
        "experiment": "test@1",
        "source": "fixture",
        "start": task.start,
        "end": task.end,
        "days": 907,
        "evaluator_version": "test",
        "cost_bp": task.cost_bp,
        "snapshot": task.snapshot,
        "evaluations": [row],
    }

    def ingest(**kw):
        path.write_text(json.dumps(dict(doc, **kw)))
        return import_results(seeded, path)

    with pytest.raises(ValueError, match="fee mismatch"):
        ingest(cost_bp=10)
    with pytest.raises(ValueError, match="outside task"):
        ingest(start="2020-01-01")
    with pytest.raises(KeyError):
        ingest(evaluations=[row, dict(row, formula_id="unknown")])
    assert len(seeded.evaluations("A")) == 7
    assert ingest() and not ingest()
    with pytest.raises(ValueError, match="changed"):
        ingest(evaluator_version="revised")
    assert ingest(experiment="test@2")
    assert len(seeded.evaluations("A")) == 9 and seeded.audit()["database_counts"]["factors"] == 6


def test_foreign_database_is_untouched(plain_dir):
    path = plain_dir / "other.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE other (x INT)")
    db.close()
    with pytest.raises(ValueError, match="Not a factor"):
        Library(path, seed_task(ROOT))
