"""Seal one reproducible, local-only HS300 research baseline. Verification is read-only."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from offline_guard import install

VERSION = "m1-hs300-v1"
LOCK = Path("contracts") / (VERSION + ".json")
ARCHIVE = Path(".local/frozen") / (VERSION + ".zip")
REF = Path("reports/unified_hs300.json")
OP_LOCK = Path("contracts/operators.lock.json")
RESULTS = Path(".local/runs/unified-20261226-200755")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(value, message):
    if not value:
        raise ValueError(message)


def seal():
    from factor_evolution.data.store import manifest

    check(not LOCK.exists() and not ARCHIVE.exists(), "Refusing to overwrite a frozen release")
    r = read(REF)
    snap = Path(".local/snapshots") / r["snapshot"]
    check(manifest(snap)["id"] == r["snapshot"], "Wrong snapshot")
    check((r["symbols"], r["sessions"], r["days"]) == (426, 969, 948), "Unexpected sample")
    check(len(read(OP_LOCK)) == 15 and len(r["stages"]) == 8, "Wrong reference engine")
    check(sha(REF) == sha(RESULTS / "summary.json"), "Unverified result")
    inputs = {Path(p) for p in r["input_hashes"]}
    for p, digest in r["input_hashes"].items():
        check(sha(Path(p)) == digest, f"Changed input {p}")
    inputs.update(p for p in snap.rglob("*") if p.is_file())
    inputs.update(RESULTS.glob("*.*"))
    inputs.update(Path(".local/runs/rq-20261226-195914").glob("*.*"))
    inputs.update(
        Path(".local/runs/supplements-20261226-194324") / name
        for name in ("summary.json", "securities.csv")
    )
    inputs.update(
        Path("reports") / name
        for name in [
            "cn_daily_validation.json",
            "hs300_coverage.json",
            "unified_hs300.json",
            "unified_hs300.html",
            "supplements.json",
        ]
    )
    inputs.update(Path("contracts").glob("*.json"))
    fixed_code = set(Path("src/factor_evolution/data").glob("*.py"))
    fixed_code.update(Path("src/factor_evolution/evaluation").glob("*.py"))
    fixed_code.update(
        Path("tools") / p
        for p in ["verify_unified.py", "cn_diagnostics.py", "read_rq_limits.py", "unified_report.py"]
    )
    files = inputs | fixed_code | set(Path("src/factor_evolution").rglob("*.py"))
    files.update(Path("tests").glob("*.py"))
    files.update(Path("examples").glob("*.*"))
    files.update(Path("tools").glob("*.py"))
    files.update([Path("pyproject.toml"), Path("uv.lock")])
    check(
        all(
            p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path.cwd().resolve())
            for p in files
        ),
        "Non-local or indirect path",
    )
    ARCHIVE.parent.mkdir(exist_ok=True)
    # The recoverable archive also contains the old expression engine, but editing its
    # live working copy for module 2 must not invalidate the data release.
    live = (inputs | fixed_code) - {OP_LOCK}
    with ZipFile(ARCHIVE, "x", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for path in sorted(files):
            archive.write(path, path.as_posix())
    with ZipFile(ARCHIVE) as archive:
        check(archive.testzip() is None, "Archive CRC error")
        check(
            all(hashlib.sha256(archive.read(p.as_posix())).hexdigest() == sha(p) for p in files),
            "Inconsistent archived bytes",
        )
    lock = {
        "release": VERSION,
        "snapshot": r["snapshot"],
        "sessions": r["sessions"],
        "signal_days": r["days"],
        "formulas": r["formulas"],
        "operator_keys": sorted(read(OP_LOCK)),
        "scope": "2022-2025 HS300 daily price/volume research only. No redistribution.",
        "archive": ARCHIVE.as_posix(),
        "archive_sha256": sha(ARCHIVE),
        "archived_files": len(files),
        "fixed": {p.as_posix(): sha(p) for p in sorted(live) if not p.is_relative_to(snap / "qlib")},
        "provider_sha256": manifest(snap)["provider_sha256"],
    }
    with LOCK.open("x", encoding="utf8") as f:
        json.dump(lock, f, indent=2)
        f.write("\n")


def verify():
    from factor_evolution.data.store import manifest

    lock = read(LOCK)
    check(lock["release"] == VERSION and sha(ARCHIVE) == lock["archive_sha256"], "Archive changed")
    for name, digest in lock["fixed"].items():
        check(sha(Path(name)) == digest, f"Changed baseline file {name}")
    meta = manifest(Path(".local/snapshots") / lock["snapshot"])
    check(meta["provider_sha256"] == lock["provider_sha256"], "Qlib data mismatch")
    with ZipFile(ARCHIVE) as archive:
        original = json.loads(archive.read(OP_LOCK.as_posix()))
        check(len(archive.infolist()) == lock["archived_files"], "Archive file count")
    from lock_operators import contracts

    live, declared = contracts(), read(OP_LOCK)
    check(all(live.get(k) == declared.get(k) == v for k, v in original.items()), "v1 operator drift")
    print(VERSION, lock["archived_files"], "archive entries,", len(original), "preserved operators")
    print(ARCHIVE, lock["archive_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true", help="One-time creation, no overwrite")
    args = parser.parse_args()
    refused = install()
    if args.seal:
        seal()
    verify()
    check(not set(refused) - {"subprocess.Popen"}, "Unexpected offline audit event")
