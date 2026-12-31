"""From project root, run with the existing environment and -B."""

import argparse

from offline_guard import install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    refused = install()
    from factor_evolution.library.cn_report import report
    from factor_evolution.library.cn_study import publish

    if not args.verify:
        publish()
    print(report())
    print("Refused Python audit events:", dict(refused))


if __name__ == "__main__":
    main()
