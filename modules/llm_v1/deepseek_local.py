"""Local-only key entry for a single, explicitly requested synthetic connectivity test."""

import argparse
import getpass
import http.client
import sys
import warnings
from pathlib import Path

from ledger import Book
from protocol import SYNTHETIC, canonical, parse, request, require, reserve

DB = Path(__file__).resolve().parents[2] / ".local/llm_v1/deepseek.sqlite3"


def hidden():
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise RuntimeError("Interactive local terminal required")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        value = getpass.getpass("DeepSeek API Key (hidden, this session only): ")
    require(
        value.isascii()
        and value.isprintable()
        and not any(c.isspace() for c in value)
        and 12 <= len(value) <= 512
    )
    return value


def send(body, key):
    require(body == request(SYNTHETIC))
    conn = http.client.HTTPSConnection("api.deepseek.com", timeout=30)
    try:
        conn.request(
            "POST",
            "/chat/completions",
            body=canonical(body).encode(),
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read(65537)
        require(key.encode() not in raw)
        return resp.status, raw
    finally:
        conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument(
        "--send-one-synthetic",
        action="store_true",
        help="One billable synthetic request, key via hidden TTY",
    )
    actions.add_argument(
        "--settle", type=Path, help="Reconcile a sanitized, isolated local bill. No network."
    )
    actions.add_argument("--receipt", action="store_true", help="Print local sanitized receipt only")
    args = p.parse_args()
    tok, micro = reserve("replace")
    if not args.send_one_synthetic and not args.settle and not args.receipt:
        request(SYNTHETIC)
        print(
            "Offline preview. No key read. No network. No expense. One-shot reservation (micro-CNY):",
            micro,
        )
        return
    if args.settle or args.receipt:
        require(DB.is_file())
    DB.parent.mkdir(parents=True, exist_ok=True)
    book = Book(DB, "deepseek", (1, tok, micro))
    try:
        if args.receipt:
            for receipt, bill in book.db.execute(
                "SELECT receipt,record FROM calls LEFT JOIN settlements USING(run)"
            ):
                print(receipt)
                print("Settlement:", bill or "pending")
            return
        if args.settle:
            print("Reconciled cash CNY:", book.reconcile(parse(args.settle.read_bytes())))
            return
        if book.db.execute("SELECT count(*) FROM calls").fetchone()[0]:
            print("One-shot already reserved. No new request. See local receipt in", DB)
            return
        secret = hidden()
        try:
            result = book.call(
                "synthetic-5c1", "probe", SYNTHETIC, lambda body, token=secret: send(body, token)
            )
        finally:
            del secret
        print("State:", result["state"], "HTTP:", result["http"], "Usage:", result["usage"])
        print("Awaiting independent billing verification.", DB)
    finally:
        book.close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt):
        sys.exit(
            "Stopped. Check interactive terminal, reservations and sanitized billing input. No automatic retry."
        )
