"""Read only numeric local daily fields using the existing guarded HDF5 reader contract."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install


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
            keep = (dates >= 20250601) & (dates <= 20261225)
            if np.any(np.diff(dates[keep]) <= 0):
                raise ValueError(f"Date order for {sym}")
            for d, row in zip(dates[keep], values[keep], strict=True):
                rows.writerow([sym, int(d), *(float(row[k]) for k in fields[1:])])
            total += int(keep.sum())
    if not total:
        raise ValueError("No historical quotes")
    return {"rows": total, "missing": missing}


if __name__ == "__main__":
    blocked = install()
    folder = Path(".local/llm_v1/holdout26")
    names = set()
    for file in (folder / "members").glob("*.csv"):
        with file.open(encoding="utf8") as f:
            names.update(x["code"].replace(".", "").upper() for x in csv.DictReader(f))
    if not 300 <= len(names) <= 450:
        raise ValueError("member count")
    dest = folder / "limits.csv"
    if not dest.exists():
        print(read_limits(folder / "stocks.h5", names, dest.with_suffix(".part")))
        dest.with_suffix(".part").replace(dest)
    with dest.open(encoding="utf8") as f:
        print(max(x["date"] for x in csv.DictReader(f)), blocked)
