"""Offline diagnostic of the original staging/rename layout, using synthetic bytes only."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


def inspect(root, expected):
    print("  provider path length", len(str(root)))
    files = {p.relative_to(root) for p in root.rglob("*") if p.is_file()}
    print("  rglob count", len(files), "/", len(expected))
    for name, digest in expected.items():
        path = root / name
        try:
            entry = "same bytes" if sha256(path.read_bytes()).digest() == digest else "changed"
        except OSError as exc:
            entry = (type(exc).__name__, exc.errno, getattr(exc, "winerror", None), exc.strerror)
        print(" ", name, len(str(path)), "listed" if name in files else "not listed", entry)
    try:
        print("  feature listing", len(list((root / "features" / "sh600000").iterdir())))
    except OSError as exc:
        print("  feature listing", type(exc).__name__, exc.errno, getattr(exc, "winerror", None), exc.strerror)


def main():
    with TemporaryDirectory() as base:
        for test in ("test_qlib_native_windows0", "test_round_trip_calendar_gaps_0"):
            print(test)
            folder = Path(base) / "pytest-of-user" / test
            stage = folder / "tmp01234567" / "snapshot"
            root = stage / "qlib"
            expected = {}
            for filename in ("calendars/day.txt", "instruments/all.txt", "features/sh600000/volume.day.bin"):
                name = Path(filename)
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic")
                expected[name] = sha256(path.read_bytes()).digest()
            inspect(root, expected)
            for width in (64, 32):
                target = folder / sha256(test.encode()).hexdigest()[:width]
                stage.rename(target)
                try:
                    inspect(target / "qlib", expected)
                finally:
                    target.rename(stage)
                assert all(sha256((root / k).read_bytes()).digest() == v for k, v in expected.items())
                print("  all original hashes restored under the staging name")


if __name__ == "__main__":
    main()
