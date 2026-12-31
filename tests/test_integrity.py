import json
import os

import pytest

from factor_evolution.data import store, feeds
from factor_evolution.storage_paths import disk_name
from test_data import make_feed


def test_deep_snapshot_and_contamination(plain_dir):
    # Recreate the long pre-publication path at the default temp location, without links.
    parent = plain_dir
    while len(str(parent)) < 165:
        parent /= "case-0123456789"
    path = store.build(make_feed(), parent)
    meta = store.manifest(path)
    assert len(meta["id"]) == 64
    if os.name == "nt":
        assert len(path.name) < 64
        marker = path / "snapshot.id"
        marker.write_text(meta["id"][:32] + "0" * 32)
        with pytest.raises(ValueError, match="directory identity"):
            store.manifest(path)
        marker.write_text(meta["id"])
    original = path / "qlib/features/sh600000/close.day.bin"
    payload = original.read_bytes()
    original.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(ValueError, match="qlib files"):
        store.manifest(path)
    original.write_bytes(payload)
    assert store.manifest(path) == meta
    original.rename(original.with_suffix(".unexpected"))
    with pytest.raises(ValueError, match="absent Qlib file"):
        store.manifest(path)


def test_explicit_subset(plain_dir):
    spec = {"source": "baostock", "start": "2020-01-02", "end": "2020-01-03",
            "symbols": ["sh.600000", "sz.000001"], "universe": "explicit", "fields": "close"}
    (plain_dir / "request.json").write_text(json.dumps(spec))
    (plain_dir / "universe.csv").write_text("code\nsh.600000\nsz.000001\n")
    (plain_dir / "calendar.csv").write_text("calendar_date\n2020-01-02\n2020-01-03\n")
    (plain_dir / "bars").mkdir()
    (plain_dir / "bars/sh.600000.csv").write_text(
        "code,date,close,adjustflag\nsh.600000,2020-01-03,12,3\n"
    )
    with pytest.raises(FileNotFoundError):
        feeds.baostock(plain_dir)
    for invalid in ([], ["sz.000002"], ["sh.600000"] * 2):
        with pytest.raises(ValueError, match="unique tickers"):
            feeds.baostock(plain_dir, subset=invalid)
    chosen = feeds.baostock(plain_dir, subset=["sh.600000"])
    assert chosen.symbols == ["SH600000"]
    assert chosen.metadata["universe"] == "explicit_subset"
    assert chosen.metadata["excluded_codes"] == ["sz.000001"]


def test_normal_names(plain_dir):
    assert disk_name("a" * 64, (plain_dir,)) == "a" * 64
