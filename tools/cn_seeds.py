"""Offline CN36 seed study, from the project root."""

from offline_guard import install


def main():
    denied = install()
    from factor_evolution.library.cn_compare import publish
    from factor_evolution.library.cn_seed_view import export

    r = publish()
    export(r)
    print(r["uid"], r["account_files"])
    for key, row in r["totals"]["all"]["metrics"].items():
        print(key, row["days"], row["net_bp"])
    print("Refused Python audit events:", dict(denied))


if __name__ == "__main__":
    main()
