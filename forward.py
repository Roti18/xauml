r"""Forward test on candles that did not exist when the setup was chosen (after FORWARD_START).
Config is NOT changed for this. Two models:
  A frozen  : models/final.txt as trained by train.py (data up to HOLDOUT_START)
  B retrain : same config, trained on everything with labels finished by FORWARD_START (= what you'd deploy)

  .venv\Scripts\python forward.py
Writes data/XAU_D1_combined.csv, results/forward.json, results/forward_trades_{A,B}.csv, appends history.csv
"""
import json

import lightgbm as lgb
import pandas as pd

import config as C
import data
import evaluate as ev
import train

FORWARD_START = "2026-01-31"           # day after the Kaggle file ends
NEW = "data/XAUUSD_D1_mt5.csv"         # MT5 export (matches Kaggle prices; also fills its holes)
COMBINED = "data/XAU_D1_combined.csv"

if __name__ == "__main__":
    old, new = data.load(C.DATA), data.load(NEW)
    df = pd.concat([old[old.index < new.index[0]], new])
    df.to_csv(COMBINED, index_label="time")

    d, feats = train.build(df, data.load_macro(C.MACRO))
    start = pd.Timestamp(FORWARD_START)
    fwd = d[d.index >= start].copy()
    thr = json.load(open(f"{C.RESULTS}/best.json"))["threshold"]
    st = ev.short_thr_for(thr, C.MODE, C.SHORT_THR)

    models = {"A_frozen": lgb.Booster(model_file=f"{C.MODELS}/final.txt").predict,
              "B_retrain": lambda X: train.fit(d[d["exit_time"] < start], feats).predict_proba(X)[:, 1]}
    out = {"period": f"{fwd.index[0].date()} -> {fwd.index[-1].date()} (labels need {C.HORIZON} days ahead)",
           "threshold": thr, "short_thr": st, **ev.setup(),
           "baseline_always_long": ev.metrics(ev.bt_base(fwd))}
    for name, predict in models.items():
        f = fwd.assign(p=predict(fwd[feats]))
        tr = ev.bt(f, thr, st)
        tr.to_csv(f"{C.RESULTS}/forward_trades_{name[0]}.csv", index=False)
        m = {**ev.classif(f), **ev.metrics(tr)}
        out[name] = {**m, "per_month": {str(k): round(v, 4) for k, v in
                                        tr.groupby(tr["entry"].dt.to_period("M"))["pnl"].sum().items()} if len(tr) else {}}
        ev.log_history(f"forward_{name}", {"threshold": thr, "short_thr": st, **m})
    with open(f"{C.RESULTS}/forward.json", "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
