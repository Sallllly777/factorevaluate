"""Small, pinned US integration fixture. Separate from current market feeds."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
import requests

from .feeds import _observed

REVISION = "d15511fb06b9bad0278af177bbcb82648764334c"
URL = f"https://raw.githubusercontent.com/bokeh/bokeh_sampledata/{REVISION}/src/bokeh_sampledata/_data/stocks.csv.gz"
CHECKSUM = "5abadf99b2d394f920120a27de6f0df129859d71d4cfb0bf661bcc99446ab1fd"


def sample(path: Path, *, online=False):
    if not path.exists():
        if not online:
            raise FileNotFoundError("Missing local sample. Network disabled.")
        response = requests.get(URL, timeout=40)
        response.raise_for_status()
        if sha256(response.content).hexdigest() != CHECKSUM:
            raise ValueError("Unexpected Bokeh sample")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    if sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Mismatched local sample")
    data = pd.read_csv(path).rename(columns=lambda c: c.lower().replace(" ", "_"))
    return _observed(
        data.rename(columns={"ticker": "symbol"}),
        "bokeh_quandl_sample",
        "us",
        "unadjusted",
        revision=REVISION,
    )
