"""Sanity checks. Run after any change to data.py / cv.py / train.py / evaluate.py:

  python check.py
"""
import numpy as np
import pandas as pd

import evaluate as ev
import train

rng = np.random.default_rng(0)
idx = pd.date_range("2018-01-01", periods=6 * 365 * 24, freq="h")
close = 1500 * np.exp(np.cumsum(rng.normal(0, 0.002, len(idx))))
wick = np.abs(rng.normal(0, 0.001, (2, len(idx)))) * close
df = pd.DataFrame({"open": close, "high": close + wick[0], "low": close - wick[1], "close": close}, index=idx)

d, feats = train.build(df)

# labels agree with their own returns, and exits are in the future
lab = d[d["y"].notna() & ~d["amb"]]
assert (lab.loc[lab.y == 1, "ret"] > 0).all() and (lab.loc[lab.y == 0, "ret"] <= 0).all()
assert (d["exit_time"] > d.index).all()

# purge: no training label window reaches into the test year
for yr, tr, te in train.cv.folds(d, 2020):
    assert d[tr]["exit_time"].max() < pd.Timestamp(f"{yr}-01-01")

# leak check: random walk must be unpredictable
o = train.oof(d, feats, 2020)
auc = ev.classif(o)["auc"]
assert 0.48 < auc < 0.52, f"random-walk AUC {auc:.3f} -> look-ahead leak"

# backtest: no overlapping trades, short pays -ret, ambiguous candle loses both ways
t = pd.date_range("2024-01-01", periods=4, freq="h")
p = pd.DataFrame({"p": [0.9, 0.9, 0.1, 0.1], "ret": [0.01, 0.5, 0.02, -0.01],
                  "amb": [False, False, False, True], "exit_time": [t[2], t[2], t[3], t[3]],
                  "dist_ma200": [0.1, 0.1, -0.1, -0.1], "risk": [0.02] * 4}, index=t)
tr = ev.backtest(p, 0.6, 0.6, 0.0)
assert list(tr["entry"]) == [t[0], t[2], t[3]]     # t1 skipped: still in the t0 trade
assert np.allclose(tr["pnl"], [0.01, -0.02, -0.01])  # long +ret, short -ret, ambiguous = loss either side
assert len(ev.backtest(p.assign(p=0.5), 0.6, 0.6, 0.0)) == 0  # unsure -> no trade
assert list(ev.backtest(p, 0.6, None, 0.0)["side"]) == [1]  # long-only never shorts
assert ev.backtest(p.assign(dist_ma200=-0.1), 0.6, None, 0.0, trend_filter=True).empty  # no buy below MA200
assert len(ev.backtest(p, 0.6, 0.6, 0.0, trend_filter=True)) == 3  # trend agrees -> unchanged
assert np.allclose(ev.backtest(p, 0.6, 0.6, 0.0, risk=0.01)["pnl"], [0.005, -0.01, -0.005])  # 1% / 2% stop = half size
# hole guard: weekends on daily data are not holes; a real 10-day gap is
import data  # noqa: E402
bd = pd.bdate_range("2020-01-01", periods=300)
bd = bd[(bd < "2020-06-01") | (bd > "2020-06-12")]          # 10-day hole in June
c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(bd))))
dd = pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c}, index=bd)
lab = data.labels(dd, 10, 3.0)                              # wide barrier -> many timeouts
lost = lab["ret"].isna()
assert not lost.loc["2020-01-21":"2020-05-15"].any(), "weekend wrongly treated as data hole"
assert lost.loc["2020-05-20":"2020-05-29"].all(), "label across the June hole must be dropped"

# macro alignment: a candle on day D must only see macro from days before D
days = pd.date_range("2024-01-01", periods=10, freq="D")
mac = pd.DataFrame({"dxy": np.arange(10.0) + 100, "us10y": np.arange(10.0)}, index=days)
h1 = pd.date_range("2024-01-05 00:00", periods=48, freq="h")
mf = data.macro_features(mac, h1)
lag = mf["dxy_ret_1d"]
expect = mac["dxy"].pct_change(1)
for t in (h1[0], h1[23], h1[24]):
    assert np.isclose(lag[t], expect[t.normalize() - pd.Timedelta("1D")]), t
print(f"CHECK OK (random-walk AUC {auc:.3f})")
