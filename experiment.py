r"""Grid of setups on D1, judged on walk-forward CV only (holdout untouched).

  .venv\Scripts\python experiment.py
Appends one row per setup x side-mode x threshold to results/experiments.csv.
Score = total_ret / max_dd (return per unit of drawdown). Always-long baseline logged per setup.
"""
import itertools
import os
from datetime import datetime

import pandas as pd

import config as C
import data
import evaluate as ev
import train

LGB_SETS = {
    "base": C.LGB_PARAMS,
    "careful": dict(n_estimators=400, learning_rate=0.02, num_leaves=7, min_child_samples=200,
                    reg_lambda=5.0, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, verbose=-1),
}
GRID = dict(horizon=[5, 10, 20], barrier_atr=[1.0, 1.5, 2.0], extra=[False, True],
            half_life=[None, 5], lgb=list(LGB_SETS))
SIDES = ([("both", t, t) for t in C.THRESHOLDS] + [("long", t, None) for t in C.THRESHOLDS]
         + [("asym", t, s) for t in (0.54, 0.58) for s in (0.62, 0.66, 0.70)])

if __name__ == "__main__":
    df = data.load("data/XAU_1d_data.csv")
    rows, now = [], datetime.now().isoformat(timespec="seconds")
    combos = list(itertools.product(*GRID.values()))
    for i, (hz, bar, extra, hl, lg) in enumerate(combos, 1):
        C.HORIZON, C.BARRIER_ATR, C.EXTRA_FEATURES, C.HALF_LIFE_YEARS, C.LGB_PARAMS = hz, bar, extra, hl, LGB_SETS[lg]
        d, feats = train.build(df)
        dev = d[d["exit_time"] < pd.Timestamp(C.HOLDOUT_START)]
        o = train.oof(dev, feats, C.FIRST_TEST_YEAR)
        key = {"run_time": now, "horizon": hz, "barrier_atr": bar, "extra": extra, "half_life": hl,
               "lgb": lg, "auc": ev.classif(o)["auc"]}
        base = ev.metrics(ev.backtest(o.assign(p=1.0), 0.5, None, C.COST))
        rows.append({**key, "mode": "ALWAYS_LONG", **base})
        for mode, lt, st in SIDES:
            tr = ev.backtest(o, lt, st, C.COST)
            yrs = ev.per_year(tr)
            rows.append({**key, "mode": mode, "long_thr": lt, "short_thr": st, **ev.metrics(tr),
                         "years_positive": sum(m.get("total_ret", 0) > 0 for m in yrs.values()),
                         "beats_long_ret_over_dd": ev.metrics(tr).get("ret_over_dd", 0) > base["ret_over_dd"]})
        print(f"[{i}/{len(combos)}] h={hz} bar={bar} extra={extra} hl={hl} lgb={lg} auc={key['auc']:.4f}")

    res = pd.DataFrame(rows)
    path = f"{C.RESULTS}/experiments.csv"
    pd.concat([pd.read_csv(path) if os.path.exists(path) else None, res]).to_csv(path, index=False)
    pd.set_option("display.width", 250)
    cols = ["horizon", "barrier_atr", "extra", "half_life", "lgb", "mode", "long_thr", "short_thr", "auc",
            "trades", "long_share", "win_rate", "total_ret", "profit_factor", "max_dd", "ret_over_dd", "years_positive"]
    m = res[(res["mode"] != "ALWAYS_LONG") & (res["trades"] >= 150)]
    print("\ntop 20 by ret_over_dd:\n" + m.sort_values("ret_over_dd", ascending=False)[cols].head(20).round(3).to_string(index=False))
    print("\nmedian ret_over_dd by each choice (robustness, not luck):")
    for c in ["mode", "horizon", "barrier_atr", "extra", "half_life", "lgb"]:
        print(m.groupby(c)["ret_over_dd"].median().round(3).to_dict(), "<-", c)
    b = res[res["mode"] == "ALWAYS_LONG"].groupby(["horizon", "barrier_atr"])["ret_over_dd"].first()
    print("\nalways-long ret_over_dd by horizon/barrier:\n" + b.round(3).to_string())
