"""Use ordinary directories. pytest's numbered temp fixture requests 'current' symlinks."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def plain_dir():
    with TemporaryDirectory(prefix="factor-test-") as temporary:
        yield Path(temporary)
