"""Offline reader for the RQAlpha free bundle. Uses h5py, no RQAlpha install or pickle loading."""

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from offline_guard import install


def copy_stocks(archive, target):
    # Stream only one bounded regular file to a fixed name. No extraction of archive paths.
    with tarfile.open(archive, "r|bz2", bufsize=2**20) as bundle:
        for member in bundle:
            if Path(member.name).name != "stocks.h5":
                continue
            if not member.isfile() or member.issparse() or not 0 < member.size < 5_000_000_000:
                raise ValueError("Unexpected stock table")
            print("Reading", member.name, member.size, flush=True)
            with bundle.extractfile(member) as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest, 2**20)
            if target.stat().st_size != member.size:
                raise ValueError("Truncated HDF5")
            return
    raise ValueError("No stocks.h5 in bundle")


def read_limits(hdf, symbols, dest):
    import h5py
    import numpy as np

    fields = ["datetime", "open", "prev_close", "limit_up", "limit_down"]
    missing = []
    total = 0
    with h5py.File(hdf, "r") as source, dest.open("x", newline="", encoding="utf8") as f:
        rows = csv.writer(f)
        rows.writerow(["symbol", "date", *fields[1:]])
        for sym in sorted(symbols):
            code = sym[2:] + {"SH": ".XSHG", "SZ": ".XSHE"}[sym[:2]]
            link = source.get(code, getlink=True)
            if link is None:
                missing.append(sym)
                continue
            if not isinstance(link, h5py.HardLink):
                raise TypeError("No indirect HDF5 references permitted")
            tab = source[code]
            if (
                not isinstance(tab, h5py.Dataset)
                or tab.is_virtual
                or tab.external
                or tab.ndim != 1
                or tab.size > 30000
                or tab.dtype.hasobject
                or tab.dtype.itemsize > 512
                or not set(fields).issubset(tab.dtype.names or ())
                or any(tab.dtype[k].kind not in "iuf" for k in fields)
            ):
                raise ValueError(f"Unexpected table format for {sym} {tab.dtype}")
            values = tab.fields(fields)[:]
            dates = values["datetime"].astype("int64")
            if dates.size and dates.max() > 10**12:
                dates //= 10**6
            keep = (dates >= 20220104) & (dates <= 20251231)
            if np.any(np.diff(dates[keep]) <= 0):
                raise ValueError(f"Date order for {sym}")
            for d, row in zip(dates[keep], values[keep]):
                rows.writerow([sym, int(d), *(float(row[k]) for k in fields[1:])])
            total += int(keep.sum())
    if not total:
        raise ValueError("No historical quotes")
    return {"rows": total, "missing": missing}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--supplements", type=Path, default=Path(".local/runs/supplements-20261226-194324")
    )
    args = parser.parse_args()
    blocked = install()
    with (args.supplements / "securities.csv").open(encoding="utf8") as f:
        names = {row["symbol"] for row in csv.DictReader(f)}
    if len(names) != 426:
        raise ValueError("Inconsistent securities")
    names.update(e["previous"] for e in json.loads(Path("contracts/symbol_history.json").read_bytes()))
    dest = Path(".local/runs") / datetime.now().strftime("rq-%Y%m%d-%H%M%S")
    dest.mkdir(exist_ok=False)
    print(dest, flush=True)
    out = dest / "limits.csv"
    with TemporaryDirectory(dir=dest) as folder:
        hdf = Path(folder) / "stocks.h5"
        copy_stocks(args.archive, hdf)
        result = read_limits(hdf, names, out)
    if set(blocked) - {"subprocess.Popen"}:
        raise RuntimeError("Unexpected audit event")
    result.update(
        archive=args.archive.name,
        size=args.archive.stat().st_size,
        bundle_sha256=digest(args.archive),
        csv_sha256=digest(out),
        audit=dict(blocked),
    )
    (dest / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
