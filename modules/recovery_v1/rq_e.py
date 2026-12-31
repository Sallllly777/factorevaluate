"""Read the local HDF with the existing no-external-reference check, without executing bundled objects."""

import sys

sys.path[:0] = ["tools", "modules/llm_v1", ".local/recovery_v1/deps"]
from offline_guard import install

blocked = install()
import csv
from pathlib import Path


def main():
    root = Path(".local/recovery_v1/csi500")
    names = set()
    earliest = "2099"
    for f in (root / "members").glob("*.csv"):
        with f.open(encoding="utf8") as fp:
            for x in csv.DictReader(fp):
                earliest = min(earliest, x["updateDate"])
                names.add(x["code"].upper().replace(".", ""))
    if earliest > "2025-01-02":
        raise ValueError(earliest)
    import h5py
    import numpy as np

    output = root / "limits.csv"
    if output.exists():
        return
    fields = ["datetime", "open", "prev_close", "limit_up", "limit_down"]
    temp = output.with_suffix(".part")
    with (
        h5py.File(".local/llm_v1/holdout26/stocks.h5", "r") as source,
        temp.open("x", newline="", encoding="utf8") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(["symbol", "date", *fields[1:]])
        for sym in sorted(names):
            key = sym[2:] + {"SH": ".XSHG", "SZ": ".XSHE"}[sym[:2]]
            if not isinstance(source.get(key, getlink=True), h5py.HardLink):
                raise ValueError(key)
            tab = source[key]
            if (
                not isinstance(tab, h5py.Dataset)
                or tab.is_virtual
                or tab.external
                or tab.ndim != 1
                or tab.size > 30000
                or tab.dtype.hasobject
                or tab.dtype.itemsize > 512
                or not all(tab.dtype[k].kind in "iuf" for k in fields)
            ):
                raise ValueError(key)
            v = tab.fields(fields)[:]
            days = v["datetime"].astype("int64")
            if len(days) and days.max() > 10**12:
                days //= 10**6
            keep = (days >= 20230101) & (days <= 20261130)
            if (np.diff(days[keep]) <= 0).any():
                raise ValueError(key)
            writer.writerows(
                [sym, int(day), *[float(row[k]) for k in fields[1:]]]
                for day, row in zip(days[keep], v[keep], strict=True)
            )
    temp.replace(output)
    print("local limits", len(names), blocked)


if __name__ == "__main__":
    main()
