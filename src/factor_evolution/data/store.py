"""Full precision Parquet archive with a checked Qlib daily provider beside it."""

import json
import logging
import os
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import numpy as np
import pandas as pd

from ..storage_paths import disk_name
from .adjustments import METHOD, attach_factors, price_window
from .schema import FEATURES, validate

_LOCK = RLock()


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2).encode()


def _write_qlib(root, values, sessions):
    for folder in ["calendars", "instruments", "features"]:
        (root / folder).mkdir(parents=True)
    dates = sessions.strftime("%Y-%m-%d")
    (root / "calendars/day.txt").write_text("\n".join(dates) + "\n", encoding="ascii")
    with (root / "instruments/all.txt").open("w", encoding="ascii") as listing:
        for symbol, sub in values.groupby(level="symbol"):
            sub = sub.droplevel("symbol")
            first, last = sessions.get_indexer([sub.index[0], sub.index[-1]])
            listing.write(f"{symbol}\t{dates[first]}\t{dates[last]}\n")
            folder = root / "features" / symbol.lower()
            folder.mkdir()
            aligned = sub.reindex(sessions[first : last + 1])
            for field in aligned:
                buf = np.empty(1 + len(aligned), dtype="<f4")
                buf[0] = first
                buf[1:] = aligned[field]
                if np.isinf(buf).any():
                    raise ValueError("Overflow converting prices to Qlib")
                buf.tofile(folder / f"{field}.day.bin")


def _load(root, meta, expressions):
    """Only pass internally generated Qlib expressions here. Qlib owns global state."""
    import qlib
    from qlib.data import D

    with _LOCK:
        qlib.init(
            provider_uri=str(root.resolve()),
            region=meta["market"],
            kernels=1,
            logging_level=logging.ERROR,
            clear_mem_cache=True,
            skip_if_reg=False,
            expression_cache=None,
            dataset_cache=None,
        )
        calendar = pd.DatetimeIndex(D.calendar(freq="day"), name="date")
        index = pd.MultiIndex.from_product([meta["symbols"], calendar], names=["symbol", "date"])
        data = D.features(meta["symbols"], expressions, freq="day")
        data.index.names = index.names
        return data.reindex(index).astype("float64")


def _check(root, meta, values, sessions):
    stored = _load(root, meta, ["$" + k for k in values])
    stored.columns = values.columns
    if not sessions.equals(stored.index.get_level_values("date").unique()):
        raise ValueError("Qlib calendar drift")
    expected = values.reindex(stored.index)
    np.testing.assert_array_equal(stored.values, expected.values.astype("<f4"))
    return (stored - expected).abs().max().fillna(0).to_dict()


def _checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def _provider_hash(root, meta):
    # pathlib.rglob may silently omit unreadable subtrees. Verify the entire inventory.
    def fail(error):
        raise error

    files = set()
    for folder, dirs, names in os.walk(root, onerror=fail):
        for name in dirs + names:
            entry = Path(folder) / name
            if entry.is_symlink() or entry.is_junction():
                raise ValueError(f"Snapshot integrity failure: unexpected link {entry}")
        files.update(Path(folder) / name for name in names)
    expected = {root / "calendars/day.txt", root / "instruments/all.txt"}
    expected.update(
        root / "features" / symbol.lower() / f"{field}.day.bin"
        for symbol in meta["symbols"] for field in meta["fields"]
    )
    if files != expected:
        difference = sorted(files ^ expected)[0]
        raise ValueError(f"Snapshot integrity failure: unexpected or absent Qlib file {difference}")
    digest = sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(bytes.fromhex(_checksum(path)))
    return digest.hexdigest()


def _snapshot_path(destination, meta):
    longest_symbol = max(meta["symbols"], key=len)
    longest_field = max(meta["fields"], key=len)
    child = f"qlib/features/{longest_symbol}/{longest_field}.day.bin"
    name = disk_name(meta["id"], (destination,), child=child)
    return destination / name


def build(feed, destination: Path):
    bars, values, meta = validate(feed)
    attach_factors(bars, feed.sessions, meta)
    destination.mkdir(parents=True, exist_ok=True)
    meta["pyqlib"] = version("pyqlib")
    meta["calendar_sha256"] = sha256(feed.sessions.asi8.tobytes()).hexdigest()
    with TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        bars.to_parquet(stage / "bars.parquet", engine="pyarrow")
        meta["parquet_sha256"] = _checksum(stage / "bars.parquet")
        root = stage / "qlib"
        _write_qlib(root, values, feed.sessions)
        meta["qlib_max_abs_error"] = _check(root, meta, values, feed.sessions)
        meta["provider_sha256"] = _provider_hash(root, meta)
        meta["id"] = sha256(_encode(meta)).hexdigest()
        (stage / "manifest.json").write_bytes(_encode(meta))
        final = _snapshot_path(destination, meta)
        if final.name != meta["id"]:
            (stage / "snapshot.id").write_text(meta["id"], encoding="ascii")
        if not final.exists():
            stage.rename(final)
        # A compact pathname alone never identifies a snapshot. Check after publication too.
        if manifest(final)["id"] != meta["id"]:
            raise ValueError(f"Snapshot integrity failure: conflicting identity at {final}")
        return final


def manifest(path: Path):
    meta = json.loads((path / "manifest.json").read_bytes())
    uid = meta.pop("id")
    if sha256(_encode(meta)).hexdigest() != uid:
        raise ValueError("Snapshot integrity failure: manifest")
    if path.name != uid:
        marker = path / "snapshot.id"
        if (path.name != "s-" + uid[:32] or not marker.is_file()
                or marker.read_text(encoding="ascii") != uid):
            raise ValueError("Snapshot integrity failure: directory identity")
    if _checksum(path / "bars.parquet") != meta["parquet_sha256"]:
        raise ValueError("Snapshot integrity failure: parquet")
    if _provider_hash(path / "qlib", meta) != meta["provider_sha256"]:
        raise ValueError("Snapshot integrity failure: qlib files")
    return {**meta, "id": uid}


def panels(path: Path, fields=None, backend="qlib"):
    """Low-level source quotes, for ingestion checks and execution diagnostics."""
    return _raw_panels(path, manifest(path), fields, backend)


def _raw_panels(path, meta, fields, backend):
    names = meta["fields"] if fields is None else sorted(set(fields))
    if not names or not set(names) <= FEATURES.intersection(meta["fields"]):
        raise ValueError("Unavailable feature or non-feature requested")
    if backend == "qlib":
        frame = _load(path / "qlib", meta, ["$" + k for k in names])
        frame.columns = names
    elif backend == "parquet":
        data = pd.read_parquet(path / "bars.parquet")
        days = pd.to_datetime((path / "qlib/calendars/day.txt").read_text().splitlines())
        idx = pd.MultiIndex.from_product([meta["symbols"], days], names=["symbol", "date"])
        frame = data[names].where(data.trading.eq(1) & data.volume.gt(0), axis=0).reindex(idx)
    else:
        raise ValueError("Unknown backend")
    return {k: frame[k].unstack("symbol") for k in names}


def factor_panel(path: Path):
    return _factors(path, manifest(path))


def _factors(path, meta):
    if meta.get("adjustment", {}).get("method") != METHOD or meta["basis"] != "unadjusted":
        raise ValueError("Missing verified adjustment chain. Rebuild a raw BaoStock snapshot with preclose.")
    data = pd.read_parquet(path / "bars.parquet", columns=["adj_factor"])
    days = pd.to_datetime((path / "qlib/calendars/day.txt").read_text().splitlines())
    return data.adj_factor.unstack("symbol").reindex(index=days, columns=meta["symbols"]).rename_axis(
        index="date", columns="symbol"
    )


def research_window(path: Path, as_of, fields=None, history=None, backend="parquet"):
    """Public adjusted window. Raw units for shares and traded money are retained."""
    meta = manifest(path)
    factors = _factors(path, meta)
    raw = _raw_panels(path, meta, fields, backend)
    return price_window(raw, factors, as_of, history)


def open_to_open_label(opens: pd.DataFrame):
    """Separate mechanical label, not an execution model or a total return."""
    return opens.shift(-2).div(opens.shift(-1).where(opens.shift(-1) > 0)) - 1
