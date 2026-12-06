"""Walk-forward CV on the dev period -> results/oof.csv, then final model -> models/final.txt.

  python train.py
"""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C
import cv
import data


def build(df, macro=None):
    X = data.features(df, macro, C.EXTRA_FEATURES)
    d = X.join(data.labels(df, C.HORIZON, C.BARRIER_ATR)).dropna(subset=list(X.columns) + ["ret"])
    return d, list(X.columns)


def fit(t, feats):
    t = t[t["y"].notna()]
    w = None
    if C.HALF_LIFE_YEARS:  # recent rows count more: weight halves every HALF_LIFE_YEARS back
        age = (t.index.max() - t.index).days / 365.25
        w = np.asarray(0.5 ** (age / C.HALF_LIFE_YEARS))
    return lgb.LGBMClassifier(**C.LGB_PARAMS).fit(t[feats], t["y"].astype(int), sample_weight=w)


def oof(d, feats, first_test_year):
    out = []
    for yr, tr, te in cv.folds(d, first_test_year):
        m = fit(d[tr], feats)
        p = d[te].copy()
        p["p"] = m.predict_proba(p[feats])[:, 1]
        p["fold"] = yr
        out.append(p[["fold", "p", "y", "ret", "amb", "exit_time", "risk", "dist_ma200"]])
    return pd.concat(out)


if __name__ == "__main__":
    os.makedirs(C.RESULTS, exist_ok=True)
    os.makedirs(C.MODELS, exist_ok=True)
    d, feats = build(data.load(C.DATA), data.load_macro(C.MACRO))
    dev = d[d["exit_time"] < pd.Timestamp(C.HOLDOUT_START)]  # holdout never seen here
    o = oof(dev, feats, C.FIRST_TEST_YEAR)
    o.to_csv(f"{C.RESULTS}/oof.csv", index_label="time")
    fit(dev, feats).booster_.save_model(f"{C.MODELS}/final.txt")
    print(f"dev rows {len(dev)} | CV folds {o.fold.nunique()} ({o.fold.min()}-{o.fold.max()}) "
          f"| oof -> {C.RESULTS}/oof.csv | model -> {C.MODELS}/final.txt")
    print("next: python evaluate.py")
