"""Load candles, build features (past only) and triple-barrier labels (future only)."""
import numpy as np
import pandas as pd


def load(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip("<>").lower() for c in df.columns]
    if "date" in df.columns and "time" in df.columns:  # MT5 export
        df["time"] = pd.to_datetime(df["date"] + " " + df["time"])
    elif "timestamp" in df.columns:  # dukascopy-node: epoch ms, UTC
        df["time"] = pd.to_datetime(df["timestamp"], unit="ms")
    elif "date" in df.columns:  # kaggle novandraanugrah: "2004.06.11 07:00"
        df["time"] = pd.to_datetime(df["date"].str.replace(".", "-", regex=False))  # with or without HH:MM
    elif "gmt time" in df.columns:  # dukascopy.com web export
        df["time"] = pd.to_datetime(df["gmt time"], format="%d.%m.%Y %H:%M:%S.%f")
    else:
        df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").sort_index()[["open", "high", "low", "close"]].astype(float)


def atr(df, n=14):
    c = df["close"]
    tr = pd.concat([df.high - df.low, (df.high - c.shift()).abs(), (df.low - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def load_macro(path):
    return pd.read_csv(path, index_col="date", parse_dates=["date"]) if path else None


def macro_features(m, index):
    """Daily DXY / US10Y features, aligned so a candle on date D only sees days strictly before D
    (the day's own close isn't known yet intraday)."""
    f = pd.DataFrame(index=m.index)
    for n in (1, 5, 20):
        f[f"dxy_ret_{n}d"] = m["dxy"].pct_change(n)
        f[f"us10y_chg_{n}d"] = m["us10y"].diff(n)   # yield change in %-points
    f["dxy_dist_ma50d"] = m["dxy"] / m["dxy"].rolling(50).mean() - 1
    f["us10y_dist_ma50d"] = m["us10y"] - m["us10y"].rolling(50).mean()
    out = pd.merge_asof(pd.DataFrame({"day": index.normalize()}), f.rename_axis("day").reset_index(),
                        on="day", allow_exact_matches=False)  # strictly earlier day
    return out.drop(columns="day").set_axis(index)


def features(df, macro=None, extra=False):
    """Every column uses candles up to and including t only (macro: days before t's date).
    extra: long-lookback context (on D1: ~3 months / 1 year)."""
    c = df["close"]
    f = pd.DataFrame(index=df.index)
    for n in (1, 5, 20):
        f[f"ret_{n}"] = c.pct_change(n)
    f["atr_pct"] = atr(df) / c
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + gain / loss)
    f["dist_ma50"] = c / c.rolling(50).mean() - 1
    f["hour"] = df.index.hour
    f["dow"] = df.index.day_of_week
    # higher timeframe context from rolling H1 windows (24 = ~1 day, 120 = ~1 week); still past-only
    for n in (24, 120):
        f[f"ret_{n}"] = c.pct_change(n)
        hi, lo = df.high.rolling(n).max(), df.low.rolling(n).min()
        f[f"range_pos_{n}"] = (c - lo) / (hi - lo)       # 0 = at period low, 1 = at period high
    f["dist_ma200"] = c / c.rolling(200).mean() - 1      # ~H4 MA50
    f["dist_ma480"] = c / c.rolling(480).mean() - 1      # ~D1 MA20
    f["vol_regime"] = atr(df) / atr(df, 120)             # current vs weekly volatility
    if extra:
        for n in (60, 250):
            f[f"ret_{n}"] = c.pct_change(n)
        hi, lo = df.high.rolling(250).max(), df.low.rolling(250).min()
        f["range_pos_250"] = (c - lo) / (hi - lo)
        f["up_ratio_20"] = (c.diff() > 0).rolling(20).mean()  # share of up candles, trend steadiness
    if macro is not None:
        f = f.join(macro_features(macro, df.index))
    return f


def labels(df, horizon, k):
    """Triple barrier from close[t]: TP/SL at +-k*ATR, else exit at close[t+horizon].

    y   : 1 = upper hit first, 0 = lower first, timeout -> sign of return, NaN = both in one candle
    ret : long-trade return (ambiguous candle counted as a loss)
    amb : both barriers inside the same candle (any side loses)
    exit_time : candle where the trade closes (used for purging and no-overlap backtest)
    """
    c, hi, lo = df["close"].values, df["high"].values, df["low"].values
    a = atr(df).values
    n = len(c)
    up, dn = c + k * a, c - k * a
    hit = np.zeros(n, int)            # 0 open, 1 up, -1 down, 2 both
    exit_h = np.full(n, horizon)
    for h in range(1, horizon + 1):
        hh, ll = np.full(n, np.nan), np.full(n, np.nan)
        hh[:-h], ll[:-h] = hi[h:], lo[h:]
        u, d, still = hh >= up, ll <= dn, hit == 0
        hit[still & u & d] = 2
        hit[still & u & ~d] = 1
        hit[still & d & ~u] = -1
        exit_h[still & (u | d)] = h

    pos = np.arange(n) + exit_h
    ok = np.arange(n) + horizon < n   # need the full window to know the outcome
    pos = np.minimum(pos, n - 1)
    timeout_ret = c[np.minimum(np.arange(n) + horizon, n - 1)] / c - 1
    bar = k * a / c
    ret = np.select([hit == 1, hit == -1, hit == 2], [bar, -bar, -bar], timeout_ret)
    y = np.select([hit == 1, hit == -1, hit == 2], [1.0, 0.0, np.nan], (timeout_ret > 0).astype(float))

    out = pd.DataFrame({"y": y, "ret": ret, "amb": hit == 2, "exit_time": df.index[pos],
                        "risk": bar}, index=df.index)  # risk = stop distance as fraction of price
    # data hole = >4 days between two consecutive candles (weekends/holidays are shorter);
    # drop a label if any hole sits inside its window (t, t+horizon]
    holes = np.cumsum(df.index.to_series().diff().gt(pd.Timedelta("4D")).values)
    hole = holes[np.minimum(np.arange(n) + horizon, n - 1)] > holes
    out.loc[~ok | hole | np.isnan(a), ["y", "ret"]] = np.nan
    return out
