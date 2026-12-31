"""Build the 6D paired table from both local test_cd.js runs, with no per-stock export."""

import csv
import json
from pathlib import Path
from statistics import mean, median


def paired(unit):
    data = json.loads(Path(f"runs/6d-{unit}.json").read_bytes())
    if len(data) != 72 or len({r["seed"] for r in data}) != 36:
        raise ValueError("Incomplete matrix")
    for on, off in zip(data[::2], data[1::2], strict=True):
        if (
            not on["memory"]
            or off["memory"]
            or any(on[k] != off[k] for k in ["seed", "unit", "base", "code"])
        ):
            raise ValueError("Unpaired tasks")
        yield {
            "unit": unit,
            "seed": on["seed"],
            "fee": 5,
            "hold": 5,
            "depth": 3,
            "base_bp": on["base"],
            "with_memory": on["choice"],
            "without_memory": off["choice"],
            "selected_net_bp": on["base"] + on["delta"],
            "gain_on_bp": on["delta"],
            "gain_off_bp": off["delta"],
            "memory_effect_bp": on["delta"] - off["delta"],
            "path_changed": on["path"] != off["path"],
            "choice_changed": on["choice"] != off["choice"],
            "selected": on["accepted"],
            "version": on["version"],
            "code": on["code"],
        }


if __name__ == "__main__":
    result = []
    for key in ["basket", "stock"]:
        block = list(paired(key))
        print(
            key,
            "mean gain",
            mean(x["gain_on_bp"] for x in block),
            "median",
            median(x["gain_on_bp"] for x in block),
            "mean memory",
            mean(x["memory_effect_bp"] for x in block),
        )
        result.extend(block)
    if len({x["code"] for x in result}) != 1:
        raise ValueError("Run both batches with the same code")
    dest = Path("reports/research6/paired.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
