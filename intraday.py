r"""Intraday models: same pipeline as D1 (features, triple barrier, walk-forward CV with purge),
on M15 (day trading) or M5 (scalping, many trades a day), plus D1 context as features/filter.
Judged on CV only (2016-2023); holdout 2024+ untouched. Buy and sell both allowed.

  .venv\Scripts\python intraday.py day
  .venv\Scripts\python intraday.py scalp
  .venv\Scripts\python intraday.py m1       (M1 from 2017, several minutes)
Writes results/intraday_<profile>.csv (one row per side mode x threshold, plus always-long).
"""
import sys

import pandas as pd

import config as C
import data
import evaluate as ev
import train

PROFILES = {  # barrier in ATR(14) of the profile's own timeframe; horizon in its candles
    "day": dict(data="data/XAU_15m_data.csv", horizon=16, barrier=2.0),   # hold up to 4h, SL ~$12 now
    "scalp": dict(data="data/XAU_5m_data.csv", horizon=12, barrier=2.0),  # hold up to 1h, SL ~$6 now
    "m1": dict(data="data/XAU_1m_data.csv", horizon=30, barrier=2.0, start="2017-01-01", first_test=2020),  # up to 30 min, SL ~$2.6
}
START, FIRST_TEST_YEAR = "2012-01-01", 2016
COST = 0.0001  # round trip ~$0.38 at 3760: real spread ~$0.15-0.30 plus slippage


def d1_context(index, d1=None):
    """D1 features of the last FULLY closed day before each intraday candle's date."""
    d1 = data.load(C.DATA) if d1 is None else d1
    f = data.features(d1, None, True)[["dist_ma200", "ret_20", "ret_60", "range_pos_250", "rsi", "atr_pct"]]
    f = f.add_prefix("d1_").rename_axis("day").reset_index()
    out = pd.merge_asof(pd.DataFrame({"day": index.normalize()}), f, on="day", allow_exact_matches=False)
    return out.drop(columns="day").set_axis(index)


def use(name):
    p = PROFILES[name]
    C.HORIZON, C.BARRIER_ATR, C.EXTRA_FEATURES, C.HALF_LIFE_YEARS = p["horizon"], p["barrier"], False, 3
    return p


def dataset(name):
    """Labelled rows (features + D1 context) of a profile, from START on."""
    p = use(name)
    d, feats = train.build(data.load(p["data"]).loc[p.get("start", START):])
    ctx = d1_context(d.index)
    return d.join(ctx).dropna(subset=list(ctx.columns)), feats + list(ctx.columns)


def run(name):
    d, feats = dataset(name)
    dev = d[d["exit_time"] < pd.Timestamp(C.HOLDOUT_START)]
    print(f"{name}: {len(dev)} rows, {len(feats)} features, training {2024 - PROFILES[name].get("first_test", FIRST_TEST_YEAR)} CV folds...")
    o = train.oof(dev, feats, PROFILES[name].get("first_test", FIRST_TEST_YEAR))
    o["dist_ma200"] = dev.loc[o.index, "d1_dist_ma200"]  # trend filter = D1 MA200 side
    days = o.index.normalize().nunique()

    rows = [{"mode": "always_long", **ev.metrics(ev.backtest(o.assign(p=1.0), 0.5, None, COST, False, C.RISK_PER_TRADE))}]
    for mode in ["both", "long"]:
        for filt in [False, True]:
            for thr in [0.52, 0.55, 0.58, 0.61, 0.64]:
                tr = ev.backtest(o, thr, thr if mode == "both" else None, COST, filt, C.RISK_PER_TRADE)
                yrs = ev.per_year(tr)
                rows.append({"mode": mode, "d1_filter": filt, "threshold": thr, **ev.metrics(tr),
                             "years_positive": sum(m.get("total_ret", 0) > 0 for m in yrs.values()),
                             "years": o.fold.nunique()})
    res = pd.DataFrame(rows)
    res["trades_per_day"] = res["trades"] / days
    res.insert(0, "auc", ev.classif(o)["auc"])
    res.to_csv(f"{C.RESULTS}/intraday_{name}.csv", index=False)
    cols = ["mode", "d1_filter", "threshold", "trades", "trades_per_day", "win_rate", "avg_ret", "total_ret",
            "max_dd", "ret_over_dd", "years_positive"]
    pd.set_option("display.width", 200)
    print(f"AUC {res.auc[0]:.4f} | risk {C.RISK_PER_TRADE:.0%}/trade, returns in account terms, CV {PROFILES[name].get("first_test", FIRST_TEST_YEAR)}-2023")
    print(res[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "day")
