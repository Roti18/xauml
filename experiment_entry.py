r"""Entry timing on M15 for the D1 BUY trades of the CV backtest (2010-2023, current config).
Direction comes from D1; M15 only decides the entry price. SL/TP stay at the D1 levels
(day open +-BARRIER_ATR*ATR); a better fill = smaller risk and bigger reward per trade.

  .venv\Scripts\python experiment_entry.py   (after train.py)
Writes results/entry_methods.csv
"""
import numpy as np
import pandas as pd

import config as C
import data
import evaluate as ev

METHODS = {  # name: limit distance below day open in D1 ATR (0 = market at open), fallback to close if unfilled
    "market_open": (0.0, False),
    "limit_0.25atr": (0.25, False),
    "limit_0.5atr": (0.5, False),
    "limit_0.25atr_or_close": (0.25, True),
}


def simulate(m15, days, sig_day, atr, how):
    """One trade. Returns (filled, R) with R = pnl / risk at fill."""
    x, fallback = how
    nxt = days[days > sig_day]
    if len(nxt) < C.HORIZON:
        return False, np.nan
    day0, last = nxt[0], nxt[C.HORIZON - 1]
    bars = m15.loc[day0: last + pd.Timedelta("1D") - pd.Timedelta("1min")]
    first = bars.loc[:day0 + pd.Timedelta("1D") - pd.Timedelta("1min")]
    if first.empty:
        return False, np.nan
    open_ = first["open"].iloc[0]
    sl, tp = open_ - C.BARRIER_ATR * atr, open_ + C.BARRIER_ATR * atr
    limit = open_ - x * atr
    if x == 0:  # market at the day open: the first bar is fully after entry
        entry, start = open_, 0
    else:
        hit = np.flatnonzero(first["low"].values <= limit)
        if len(hit):
            entry, start = limit, hit[0] + 1
            if first["low"].iloc[hit[0]] <= sl:  # fill bar also reached the stop: assume loss
                return True, -1.0
        elif fallback:  # buy at the day's last close; only later bars count
            entry, start = first["close"].iloc[-1], len(first)
        else:
            return False, np.nan
    if entry <= sl:
        return True, -1.0
    path = bars.iloc[start:]
    lo, hi = path["low"].values, path["high"].values
    s, t = np.flatnonzero(lo <= sl), np.flatnonzero(hi >= tp)
    s, t = (s[0] if len(s) else np.inf), (t[0] if len(t) else np.inf)
    risk = entry - sl
    if s == np.inf and t == np.inf:
        out = path["close"].iloc[-1]
    elif s <= t:  # same bar: count as loss
        out = sl
    else:
        out = tp
    return True, (out - entry) / risk - C.COST * entry / risk


if __name__ == "__main__":
    o = pd.read_csv(f"{C.RESULTS}/oof.csv", index_col="time", parse_dates=["time", "exit_time"])
    thr = __import__("json").load(open(f"{C.RESULTS}/best.json"))["threshold"]
    trades = ev.bt(o, thr, ev.short_thr_for(thr, C.MODE, C.SHORT_THR))
    d1 = data.load(C.DATA)
    atr = data.atr(d1)
    m15 = data.load("data/XAU_15m_data.csv").loc["2009":"2024-03"]
    days = m15.index.normalize().unique()

    rows = []
    for name, how in METHODS.items():
        res = [simulate(m15, days, e.normalize(), atr.loc[e], how) for e in trades["entry"]]
        r = pd.DataFrame(res, columns=["filled", "R"], index=trades["entry"])
        got = r[r.filled].copy()
        got["pnl"] = got["R"] * C.RISK_PER_TRADE
        eq = got["pnl"].cumsum()
        dd = (eq.cummax().clip(lower=0) - eq).max()
        rows.append({"method": name, "signals": len(r), "fill_rate": r.filled.mean(), "trades": len(got),
                     "win_rate": (got.R > 0).mean(), "avg_R": got.R.mean(), "total_ret": got.pnl.sum(),
                     "max_dd": dd, "ret_over_dd": got.pnl.sum() / dd if dd else np.inf,
                     "years_positive": int((got.groupby(got.index.year).pnl.sum() > 0).sum())})
    res = pd.DataFrame(rows)
    res.to_csv(f"{C.RESULTS}/entry_methods.csv", index=False)
    print(f"{len(trades)} D1 BUY signals, CV 2010-2023, risk {C.RISK_PER_TRADE:.0%}/trade, SL/TP = day open +-{C.BARRIER_ATR} ATR")
    print(res.round(3).to_string(index=False))
