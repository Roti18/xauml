"""Final check on the holdout (HOLDOUT_START onward) with the frozen model + CV-chosen threshold.

  python test.py   (after train.py and evaluate.py)
Run it rarely: every look at the holdout that changes your choices turns it into training data.
Writes results/test_trades.csv, results/test.json, appends results/history.csv
"""
import json

import lightgbm as lgb
import pandas as pd

import config as C
import data
import evaluate as ev
from train import build

if __name__ == "__main__":
    d, feats = build(data.load(C.DATA), data.load_macro(C.MACRO))
    h = d[d.index >= pd.Timestamp(C.HOLDOUT_START)].copy()
    h["p"] = lgb.Booster(model_file=f"{C.MODELS}/final.txt").predict(h[feats])
    best = json.load(open(f"{C.RESULTS}/best.json"))
    thr, st = best["threshold"], best["short_thr"]

    tr = ev.bt(h, thr, st)
    base = ev.bt_base(h)
    tr.to_csv(f"{C.RESULTS}/test_trades.csv", index=False)
    summary = {"threshold": thr, "short_thr": st, **ev.classif(h), **ev.metrics(tr)}
    with open(f"{C.RESULTS}/test.json", "w") as f:
        json.dump({"holdout": f"{h.index[0]} -> {h.index[-1]}", **ev.setup(), **summary,
                   "per_year": ev.per_year(tr), "baseline_always_long": ev.metrics(base)},
                  f, indent=2, default=float)
    ev.log_history("test", summary)
    print(json.dumps({**summary, "per_year": ev.per_year(tr), "baseline_always_long": ev.metrics(base)},
                     indent=2, default=float))
