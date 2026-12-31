import json
import sys
from pathlib import Path

sys.path.insert(0, "modules/discovery_v1")
from freeze_f import LOCK, freeze, sha
from review_f import verify

LOCKG = Path("design/module5f_freeze_v1.json")


def frozen():
    freeze()
    verify(Path("reports/discovery_v1"))
    paths = [LOCK, Path("docs/module5f.md"), Path("docs/defense5f.md")]
    for root in ["reports/discovery_v1", "modules/discovery_v1", ".local/discovery_v1"]:
        paths.extend(x for x in Path(root).iterdir() if x.is_file())
    meta = {p.as_posix(): sha(p) for p in sorted(paths)}
    if not LOCKG.exists():
        with LOCKG.open("x") as f:
            json.dump(meta, f, indent=2)
    if json.loads(LOCKG.read_bytes()) != meta:
        raise ValueError("5F changed")
    print("5F locked", len(meta), sha(LOCKG))


if __name__ == "__main__":
    frozen()
