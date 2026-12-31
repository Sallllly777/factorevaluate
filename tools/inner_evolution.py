"""Offline only. Run from the project root with the existing environment."""

import argparse

from offline_guard import install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("reproduce", "compare", "verify"))
    args = parser.parse_args()
    refused = install()
    from factor_evolution.search.experiment import run
    from factor_evolution.search.report import publish
    from factor_evolution.search.verification import verify

    if args.action == "verify":
        verify()
    else:
        result, curves = run(compare=args.action == "compare")
        if curves:
            publish(result, curves)
        print(result["study_id"], result["runtime"])
    print("Refused Python audit events:", dict(refused))


if __name__ == "__main__":
    main()
