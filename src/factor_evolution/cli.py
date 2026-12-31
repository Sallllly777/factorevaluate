"""Small command-line interface. All paths are explicit or relative to the working directory."""

import argparse
import json
from pathlib import Path

from .data import feeds
from .data.alpaca_export import alpaca_export
from .data.audit import compare
from .data.baostock_feed import collect
from .data.sample import sample
from .data.store import build, manifest
from .data.us_archive import archive
from .expression.operators import PROFILES
from .runner import run, save


def parser():
    root = argparse.ArgumentParser(prog="factor-lab")
    commands = root.add_subparsers(dest="command", required=True)
    for kind in ("bao", "csv", "us-sample", "us-archive", "yahoo", "alpaca"):
        p = commands.add_parser(kind)
        p.add_argument("--store", type=Path, default=Path(".local/snapshots"))
        if kind in {"bao", "alpaca", "us-archive", "yahoo"}:
            p.add_argument("--start", required=True)
            p.add_argument("--end", required=True)
            p.add_argument("--symbols", nargs="+", required=kind != "bao", default=[])
        if kind == "bao":
            p.add_argument("directory", type=Path)
            p.add_argument("--offline", action="store_true")
            p.add_argument(
                "--subset-file", type=Path, help="Local selection, one sh.XXXXXX code per line"
            )
        if kind == "csv":
            p.add_argument("source", choices=["tushare", "legacy-bao-qfq"])
            p.add_argument("file", type=Path)
        if kind == "us-sample":
            p.add_argument("--file", type=Path, default=Path(".local/stocks.csv.gz"))
        if kind != "csv":
            p.add_argument(
                "--online", action="store_true", help="Allow a provider connection for this command"
            )
    p = commands.add_parser("alpaca-csv", help="Import local alpaca-py daily BarSet CSV")
    p.add_argument("file", type=Path)
    p.add_argument("--feed", required=True, choices=["sip"])
    p.add_argument("--adjustment", required=True, choices=["raw"])
    p.add_argument("--timeframe", required=True, choices=["1Day"])
    p.add_argument("--store", type=Path, default=Path(".local/snapshots"))
    p = commands.add_parser("audit")
    p.add_argument("bao", type=Path)
    p.add_argument("tushare", type=Path)
    p = commands.add_parser("run")
    p.add_argument("snapshot", type=Path)
    p.add_argument("formulas", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=["qlib", "parquet"], default="parquet")
    p.add_argument("--price-mode", choices=["dynamic_qfq", "source"], help="CN defaults to dynamic_qfq")
    from .data.quality import POLICIES

    p.add_argument("--policy", choices=POLICIES, default="baseline")
    p.add_argument("--dialect", choices=["local", "brain"], default="local")
    p.add_argument(
        "--accept-local", action="store_true", help="Accept reviewed local semantic differences"
    )
    p.add_argument("--profile", choices=sorted(PROFILES), default="1.4")
    p.add_argument("--research", type=Path, help="Verified research companion for this snapshot")
    p = commands.add_parser("brain-review", help="Review local translations without executing signals")
    p.add_argument("snapshot", type=Path)
    p.add_argument("formulas", type=Path)
    p.add_argument("--profile", choices=sorted(PROFILES), default="1.4")
    p = commands.add_parser("operators")
    p.add_argument("--profile", choices=sorted(PROFILES), default="1.4")
    p.add_argument("--json", action="store_true")
    return root


def main():
    args = parser().parse_args()
    if args.command == "brain-review":
        from .expression.derived import catalog
        from .expression.dialects.brain import translate

        meta = manifest(args.snapshot)
        fields = catalog(meta, meta["market"] == "cn")
        formulas = json.loads(args.formulas.read_text(encoding="utf-8-sig"))
        print(
            json.dumps(
                {k: translate(v, fields, PROFILES[args.profile]) for k, v in formulas.items()},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "operators":
        items = sorted(PROFILES[args.profile].entries.items())
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "name": k,
                            "version": v,
                            "inputs": op.inputs,
                            "scope": op.axis,
                            "missing": op.missing,
                            "rule": op.rule,
                            "units": op.dimension.__name__,
                            "history": op.history.__name__,
                        }
                        for (k, v), op in items
                    ],
                    indent=2,
                )
            )
            return
        for (name, version), op in items:
            print(f"{name}@{version}({', '.join(op.inputs)})")
        return
    if args.command == "run":
        formulas = json.loads(args.formulas.read_text(encoding="utf-8-sig"))
        signals, report = run(
            args.snapshot,
            formulas,
            args.backend,
            registry=PROFILES[args.profile],
            price_mode=args.price_mode,
            policy=args.policy,
            dialect=args.dialect,
            accept_local=args.accept_local,
            research=args.research,
        )
        save(signals, report, args.output)
        print(json.dumps({k: v["valid"] for k, v in report["formulas"].items()}))
        print(args.output / "report.json")
        return
    if args.command == "audit":
        print(
            json.dumps(
                compare(feeds.baostock(args.bao), feeds.cn_csv(args.tushare, "tushare")), indent=2
            )
        )
        return
    if args.command in {"alpaca", "yahoo"} and not args.online:
        raise ValueError("Network disabled. For local data use alpaca-csv or csv.")
    if args.command == "alpaca-csv":
        feed = alpaca_export(
            args.file, feed=args.feed, adjustment=args.adjustment, timeframe=args.timeframe
        )
    elif args.command == "bao":
        if args.offline and args.online:
            raise ValueError("Conflicting network options")
        if args.subset_file and (args.online or args.symbols):
            raise ValueError("Use --subset-file only with an offline cache and no --symbols")
        subset = (
            args.subset_file.read_text(encoding="utf-8-sig").splitlines() if args.subset_file else None
        )
        if args.online:
            collect(args.directory, args.start, args.end, args.symbols)
        feed = feeds.baostock(args.directory, subset=subset)
        if (feed.metadata["start"], feed.metadata["end"]) != (args.start, args.end):
            raise ValueError("Offline dates differ from the request")
        if args.symbols and sorted(feeds._cn(s) for s in args.symbols) != sorted(feed.symbols):
            raise ValueError("Offline universe differs from the request")
    elif args.command == "csv":
        feed = feeds.cn_csv(args.file, args.source)
    elif args.command == "us-sample":
        feed = sample(args.file, online=args.online)
    elif args.command == "us-archive":
        feed = archive(
            args.symbols, args.start, args.end, Path(".local/us-archive"), online=args.online
        )
    elif args.command == "yahoo":
        feed = feeds.yahoo(args.symbols, args.start, args.end, Path(".local/yfcache"))
    elif args.command == "alpaca":
        feed = feeds.alpaca(args.symbols, args.start, args.end)
    print(build(feed, args.store))


if __name__ == "__main__":
    main()
