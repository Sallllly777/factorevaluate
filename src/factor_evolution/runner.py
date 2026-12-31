"""Small application boundary for data and expression modules, without a search or trading loop."""

import json
import tempfile
from hashlib import sha256
from pathlib import Path

from .data.adjustments import BASIS, METHOD
from .data.store import _factors, _raw_panels, manifest
from .expression.compiler import compile_formula
from .expression.contracts import build_record, metadata
from .expression.contracts import digest as contract_digest
from .expression.derived import catalog, expand, materialize
from .expression.dynamic import dynamic_evaluate
from .expression.engine import evaluate
from .expression.operators import DEFAULT
from .expression.qlib_backend import native_windows, reference_reasons
from .expression.research import TYPES, load_companion
from .storage_paths import disk_name


def run(
    path: Path,
    formulas,
    backend="parquet",
    registry=DEFAULT,
    *,
    price_mode=None,
    policy="baseline",
    membership=None,
    dialect="local",
    accept_local=False,
    research=None,
):
    meta = manifest(path)
    if price_mode is None:
        price_mode = BASIS if meta["market"] == "cn" else "source"
    if price_mode not in ("source", BASIS):
        raise ValueError("Unknown price mode")
    dynamic = price_mode == BASIS
    factors = _factors(path, meta) if dynamic else None
    fields = catalog(meta, dynamic)
    if research is not None:
        if set(fields) & TYPES.keys() or not dynamic or backend != "parquet":
            raise ValueError("Research supplement requires dynamic_qfq and parquet")
        fields.update(TYPES)
    if not isinstance(formulas, dict) or not 1 <= len(formulas) <= 64:
        raise ValueError("Expected 1-64 named formulas")
    translations = {}
    if dialect == "brain":
        from .expression.dialects.brain import convert_batch

        formulas, translations = convert_batch(
            formulas, fields, accept_local=accept_local, registry=registry
        )
    elif dialect != "local":
        raise ValueError("Unknown dialect")
    plans = {name: compile_formula(expr, fields, registry) for name, expr in formulas.items()}
    names, recipes = expand(plans, fields)
    inputs = _raw_panels(path, meta, [k for k in names if research is None or k not in TYPES], backend)
    references = {}
    if research is not None:
        extra, references = load_companion(research, meta["id"], names, inputs["close"])
        inputs.update(extra)
    inputs, derived = materialize(inputs, factors, recipes)
    native = native_windows(path, meta, plans, inputs, dynamic=dynamic) if backend == "qlib" else {}
    eligible = None
    member = membership
    if policy != "baseline":
        import pandas as pd

        from .data.quality import daily_quality, selection

        if meta["market"] != "cn" or "is_st" not in meta["fields"]:
            raise ValueError("Daily policy requires CN ST flags and reference quotes")
        q = daily_quality(
            pd.read_parquet(path / "bars.parquet"), inputs["close"].index, meta["symbols"]
        )
        eligible = selection(q, policy)
        # A halt suspends signal publication, but a pool/ST exclusion clears memory.
        keep = eligible | ~q.active.unstack("symbol")
        if policy.startswith("no_st"):
            keep &= ~q.st.unstack("symbol")
        member = keep
    if membership is not None:
        x = inputs["close"]
        if (
            not x.index.equals(membership.index)
            or not x.columns.equals(membership.columns)
            or not membership.dtypes.eq(bool).all()
        ):
            raise ValueError("Invalid membership axes or types")
        eligible = membership if eligible is None else eligible & membership
        member = membership if policy == "baseline" else member & membership
    if dynamic:
        batch = dynamic_evaluate(plans, inputs, factors, native, eligible, member=member)
    else:
        batch = evaluate(
            plans,
            inputs,
            active=inputs["close"].notna(),
            native=native,
            eligible=eligible,
            member=member,
        )
    build = build_record()
    used = {node.op.key: node.op for p in plans.values() for node in p.order if node.op}
    contracts = {f"{k}@{v}": contract_digest(metadata(op)) for (k, v), op in used.items()}
    report = {
        "snapshot": meta["id"],
        "translations": translations,
        "research": references,
        "build": build,
        "derived": derived,
        "contracts": contracts,
        "stage": "signal_close",
        "precision": "float32_source" if backend == "qlib" else "float64",
        "reference_window_reasons": reference_reasons(plans, native, backend=backend, dynamic=dynamic),
        "reference_windows": sorted(
            {
                n.op.name
                for p in plans.values()
                for n in p.order
                if n.op and n.op.history(n.args) and n.digest not in native
            }
        ),
        "source": meta["source"],
        "price_basis": BASIS if dynamic else meta["basis"],
        "source_basis": meta["basis"],
        "adjustment_method": METHOD if dynamic else None,
        "anchor": "each_signal_session" if dynamic else None,
        "backend": backend,
        "engine": "daily-qfq-v2" if dynamic else "daily-v2",
        "policy": policy,
        "selection_sha256": None
        if eligible is None
        else sha256(eligible.to_numpy().tobytes()).hexdigest(),
        "state_member_sha256": None
        if member is None
        else sha256(member.to_numpy().tobytes()).hexdigest(),
        "ops_computed": batch.computed,
        "native_nodes": len(native),
        "diagnostics": batch.diagnostics,
        "formulas": {},
    }
    for name, plan in plans.items():
        digest = plan.root.digest
        used_contracts = {f"{n.op.name}@{n.op.version}" for n in plan.order if n.op}
        identity = [
            meta["id"],
            backend,
            report["engine"],
            digest,
            report["stage"],
            translations.get(name, {}).get("dialect", "local"),
            build,
            {k: contracts[k] for k in sorted(used_contracts)},
        ]
        if eligible is not None:
            identity.extend(["daily-selection-v1", policy, report["selection_sha256"]])
        if references:
            identity.extend(["research@1", references])
        if plan.stateful:
            identity.extend(["published_state@1", report["state_member_sha256"]])
        report["formulas"][name] = {
            "stage": "published_state@1" if plan.stateful else "signal_close",
            "full_history": plan.stateful,
            "dimension": list(plan.root.dimension),
            "tree": plan.root.tree(),
            "formula_id": digest,
            "cache_key": sha256(json.dumps(identity).encode()).hexdigest(),
            "history": plan.root.history,
            "valid": int(batch.signals[name].notna().values.sum()),
        }
    return batch.signals, report


def save(signals, report, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "batch"
        stage.mkdir()
        written = {}
        for name, entry in report["formulas"].items():
            key = entry["cache_key"]
            filename = disk_name(key, (stage, destination), suffix=".parquet")
            if filename in written and key != written[filename]:
                raise ValueError("Conflicting signal filenames")
            if filename not in written:
                signals[name].to_parquet(stage / filename)
                written[filename] = key
            entry["file"] = filename
        (stage / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        stage.rename(destination)
