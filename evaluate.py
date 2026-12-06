"""Backtest CV predictions per threshold, pick the best on CV only.

  python evaluate.py   (after train.py)
Writes results/eval_thresholds.csv, results/cv_folds.csv, results/best.json, appends results/history.csv
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as C


def backtest(p, long_thr, short_thr, cost, trend_filter=False, risk=None):
    """One position at a time. Signal at candle close, held until barrier/timeout (exit_time).
    Long if p >= long_thr; short if p <= 1 - short_thr (short_thr None = never short).
    trend_filter: longs only above MA200, shorts only below (needs column dist_ma200).
    risk: None = full size (pnl = price return). Else size so a stop-out loses `risk` of the
          account (needs column risk = stop distance); pnl is then account return."""
    rows, busy = [], pd.Timestamp.min
    for t, r in zip(p.index, p.itertuples()):
        if t < busy:
            continue
        side = 1 if r.p >= long_thr else -1 if short_thr is not None and r.p <= 1 - short_thr else 0
        if side and trend_filter and side * r.dist_ma200 < 0:
            side = 0
        if side == 0:
            continue
        size = risk / r.risk if risk else 1.0
        pnl = size * ((r.ret if r.amb else side * r.ret) - cost)  # ambiguous candle: loss either side
        rows.append((t, r.exit_time, side, r.p, size, pnl))
        busy = r.exit_time
    return pd.DataFrame(rows, columns=["entry", "exit", "side", "p", "size", "pnl"])


def bt(p, thr, st):
    """Backtest with the configured trend filter and sizing."""
    return backtest(p, thr, st, C.COST, C.TREND_FILTER, C.RISK_PER_TRADE)


def bt_base(p):
    """Always-long baseline, same sizing, no filter."""
    return backtest(p.assign(p=1.0), 0.5, None, C.COST, False, C.RISK_PER_TRADE)


def short_thr_for(thr, mode, fixed_short):
    return {"both": thr, "long": None, "asym": fixed_short}[mode]


def metrics(tr):
    if tr.empty:
        return {"trades": 0}
    pnl = tr["pnl"]
    eq = pnl.cumsum()
    loss = -pnl[pnl < 0].sum()
    dd = (eq.cummax().clip(lower=0) - eq).max()  # from peak equity (start counts as 0)
    return {"trades": len(tr), "long_share": (tr["side"] == 1).mean(), "win_rate": pnl.gt(0).mean(),
            "avg_ret": pnl.mean(), "total_ret": pnl.sum(),
            "profit_factor": pnl[pnl > 0].sum() / loss if loss else np.inf,
            "max_dd": dd, "ret_over_dd": pnl.sum() / dd if dd else np.inf}


def classif(p):
    p = p[p["y"].notna()]
    return {"auc": roc_auc_score(p["y"], p["p"]), "acc": ((p["p"] >= 0.5) == (p["y"] == 1)).mean()}


def per_year(tr):
    return {int(yr): metrics(g) for yr, g in tr.groupby(tr["entry"].dt.year)} if len(tr) else {}


def setup():
    return {"data": C.DATA, "horizon": C.HORIZON, "barrier_atr": C.BARRIER_ATR, "cost": C.COST,
            "mode": C.MODE, "extra_features": C.EXTRA_FEATURES, "half_life_years": C.HALF_LIFE_YEARS,
            "macro": bool(C.MACRO), "trend_filter": C.TREND_FILTER, "risk_per_trade": C.RISK_PER_TRADE}


def log_history(stage, m):
    row = {"run_time": datetime.now().isoformat(timespec="seconds"), "stage": stage, **setup(), **m}
    path = f"{C.RESULTS}/history.csv"
    old = pd.read_csv(path) if os.path.exists(path) else None
    pd.concat([old, pd.DataFrame([row])]).to_csv(path, index=False)


if __name__ == "__main__":
    o = pd.read_csv(f"{C.RESULTS}/oof.csv", index_col="time", parse_dates=["time", "exit_time"])
    years = o.fold.unique()

    sweep = []
    for thr in C.THRESHOLDS:
        st = short_thr_for(thr, C.MODE, C.SHORT_THR)
        yrs = per_year(bt(o, thr, st))
        sweep.append({"threshold": thr, "short_thr": st, **metrics(bt(o, thr, st)),
                      "years_positive": sum(yrs.get(y, {}).get("total_ret", 0) > 0 for y in years),
                      "years": len(years), "min_year_trades": min(yrs.get(y, {}).get("trades", 0) for y in years)})
    base = bt_base(o)  # baseline: always long
    sweep.append({"threshold": "always_long", **metrics(base)})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(f"{C.RESULTS}/eval_thresholds.csv", index=False)

    ok = sweep[(sweep["threshold"] != "always_long") & (sweep["trades"] >= C.MIN_TRADES)]
    thr = float(ok.loc[ok["ret_over_dd"].idxmax(), "threshold"])
    st = short_thr_for(thr, C.MODE, C.SHORT_THR)

    tr = bt(o, thr, st)
    yrs = per_year(tr)
    folds = pd.DataFrame([{"year": y, **classif(g), **yrs.get(y, {"trades": 0})} for y, g in o.groupby("fold")])
    folds.to_csv(f"{C.RESULTS}/cv_folds.csv", index=False)

    summary = {"threshold": thr, "short_thr": st, **classif(o), **metrics(tr)}
    with open(f"{C.RESULTS}/best.json", "w") as f:
        json.dump({**setup(), **summary, "baseline_always_long": metrics(base)}, f, indent=2, default=float)
    log_history("cv", summary)

    pd.set_option("display.width", 220)
    print(sweep.round(4).to_string(index=False))
    print(f"\nper year @ threshold {thr} (short {st}):\n" + folds.round(4).to_string(index=False))
    print(f"\nbest threshold {thr} -> {C.RESULTS}/best.json | next (rarely): python test.py")
