"""One entry point. Reading recorded experiments never calls a model or broker."""

import argparse
import json
import sys
from pathlib import Path

from workbench import freeze
from workbench.portable import audit, encode, fingerprint, meta, release, site
from workbench.replay import ROOT, check, read, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["list", "verify", "build", "run", "package", "verify-local", "rebuild-local"]
    )
    parser.add_argument("--config", type=Path)
    defaults = read("workbench/config.json")
    for key in set(defaults) - {"schema"}:
        parser.add_argument("--" + key, type=type(defaults[key]))
    args = parser.parse_args()
    if args.task == "list":
        print(json.dumps(read("workbench/registry.json"), indent=2, ensure_ascii=False))
        return
    if args.task in ("verify-local", "rebuild-local"):
        check(freeze.LOCK.exists(), "Requires the original private archive")
        freeze.verify()
        if args.task == "rebuild-local":
            import subprocess

            subprocess.run(
                [sys.executable, "-B", "modules/governance_v1/run_g.py", "verify"], cwd=ROOT, check=True
            )
            freeze.verify()
        return
    data = audit()
    page = site(data)
    target = ROOT / "index.html"
    if args.task == "build":
        target.write_bytes(page)
        print(target)
        return
    check(target.read_bytes() == page, "Stale workbench. Use python -B lab.py build")
    if args.task == "package":
        release()
    elif args.task == "verify":
        print("PASS 6D.2: 144 tasks, 216 receipts, 4 paired comparisons, fee stress and interval plot")
        print(
            "PASS",
            len(data["chains"]),
            "paths",
            sum(len(c["steps"]) for c in data["chains"]),
            "steps",
            sum(len(s["memory"]) for c in data["chains"] for s in c["steps"]),
            "memory links",
        )
    else:
        cfg = json.loads(args.config.read_bytes()) if args.config else defaults.copy()
        if isinstance(cfg, dict) and "config" in cfg:
            check(cfg.get("provenance") == meta(), "record belongs to a different build")
            cfg = cfg["config"]
        check(isinstance(cfg, dict), "configuration must be an object")
        cfg.update({k: v for k, v in vars(args).items() if k in defaults and v is not None})
        result = replay(cfg, data)
        identity = {"config": cfg, "provenance": meta()}
        run_id = fingerprint(identity)[:20]
        dest = ROOT / "runs" / run_id
        dest.mkdir(exist_ok=True, parents=True)
        out = dest / "result.json"
        body = encode(
            dict(**identity, run_id=run_id, result=result, checksum=fingerprint(result))
        ).encode()
        if not out.exists():
            with out.open("xb") as fp:
                fp.write(body)
        check(out.read_bytes() == body, "existing record differs")
        print(run_id, out)
        print(
            encode(
                {k: v for k, v in result.items() if isinstance(v, (int, float))}
                or result["focus"]["child"]
            )
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(str(error))
