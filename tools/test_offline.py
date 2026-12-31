"""Run the local suite with CPython-level restrictions on links, networking and child processes."""
from offline_guard import install


def main():
    refused = install()
    import pytest

    status = pytest.main(["-q", "--tb=short"])
    print("Refused Python audit events:", dict(refused))
    if refused["os.link"] or refused["os.symlink"]:
        return 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
