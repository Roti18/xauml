r"""Download daily DXY and US 10Y yield from Yahoo -> data/macro_daily.csv. Rerun to refresh.

  .venv\Scripts\python fetch_macro.py
"""
import pandas as pd
import yfinance as yf

import config as C

TICKERS = {"DX-Y.NYB": "dxy", "^TNX": "us10y"}  # dollar index, 10y treasury yield (in %)

if __name__ == "__main__":
    raw = yf.download(list(TICKERS), start="2003-01-01", interval="1d", auto_adjust=False, progress=False)
    m = raw["Close"].rename(columns=TICKERS)[list(TICKERS.values())].dropna(how="all").ffill()
    m.index = pd.to_datetime(m.index).tz_localize(None).normalize()
    m.index.name = "date"
    m.to_csv(C.MACRO)
    print(f"{len(m)} days {m.index[0].date()} -> {m.index[-1].date()} | NaN left: {m.isna().sum().to_dict()} -> {C.MACRO}")
