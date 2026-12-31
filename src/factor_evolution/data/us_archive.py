"""Versioned, third-party Yahoo daily archive for reproducible, personal research."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from .feeds import _us_request,_observed,OHLC

REVISION="85777da2511b9e5b1871ad2b66b19bd5e1c547ac"
BASE=f"https://huggingface.co/datasets/AmirTrader/YahooFinance/resolve/{REVISION}/data/daily"


def archive(symbols, start, end, cache: Path, *, online=False):
    names,_=_us_request(symbols,start,end)
    folder=cache/REVISION
    folder.mkdir(exist_ok=True,parents=True)
    chunks=[]
    hashes={}
    with requests.Session() as session:
        for symbol in names:
            file=folder/(symbol+".parquet")
            if not file.exists():
                if not online:
                    raise FileNotFoundError(f"Missing local archive for {symbol}. Network disabled.")
                response=session.get(f"{BASE}/{symbol}.parquet",timeout=40)
                response.raise_for_status()
                buf=response.content
            else:
                buf=file.read_bytes()
            file_hash=sha256(buf).hexdigest()
            frame=pd.read_parquet(BytesIO(buf),columns=["date",*OHLC,"volume","adj_close"])
            frame["date"]=pd.to_datetime(frame.date)
            frame=frame.loc[frame.date.between(start,end)].copy()
            if frame.empty:
                raise ValueError(f"No archived bars in range for {symbol}")
            if not file.exists():
                temp=file.with_suffix(".part")
                temp.write_bytes(buf)
                temp.replace(file)
            hashes[symbol]=file_hash
            chunks.append(frame.assign(symbol=symbol))
    return _observed(pd.concat(chunks,ignore_index=True),"amirtrader_yahoo_archive","us",
                     "vendor_split_history",revision=REVISION,source_hashes=hashes,start=start,end=end)
