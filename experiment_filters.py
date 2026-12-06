r"""Trend filter (MA200) x sizing (full vs 1% risk) for model vs plain rules.
Decision is made on CV (2010-2023). Forward (Feb-Nov 2026) is shown for info only: already seen.

  .venv\Scripts\python experiment_filters.py   (after train.py with the current config)
Writes results/filters.csv
"""
import pandas as pd

import config as C
import data
import evaluate as ev
import train


def table(p, label):
    rows = []
    for trend in (False, True):
        for risk in (None, 0.01):
            runs = {"always_long": ev.backtest(p.assign(p=1.0), 0.5, None, C.COST, trend, risk)}
            runs |= {f"model@{t}": ev.backtest(p, t, None, C.COST, trend, risk) for t in C.THRESHOLDS}
            for name, tr in runs.items():
                yrs = ev.per_year(tr)
                rows.append({"period": label, "who": name, "trend_filter": trend, "risk": risk or "full",
                             **ev.metrics(tr), "years_positive": sum(m["total_ret"] > 0 for m in yrs.values()),
                             "years_traded": len(yrs)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    o = pd.read_csv(f"{C.RESULTS}/oof.csv", index_col="time", parse_dates=["time", "exit_time"])
    cv = table(o, "cv_2010_2023")

    df = data.load("data/XAU_D1_combined.csv")
    d, feats = train.build(df, data.load_macro(C.MACRO))
    start = pd.Timestamp("2026-01-31")
    f = d[d.index >= start].copy()
    f["p"] = train.fit(d[d["exit_time"] < start], feats).predict_proba(f[feats])[:, 1]
    fw = table(f, "forward_2026_seen")

    res = pd.concat([cv, fw])
    res.to_csv(f"{C.RESULTS}/filters.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["who", "trend_filter", "risk", "trades", "win_rate", "total_ret", "max_dd", "ret_over_dd", "years_positive"]
    for per, g in res.groupby("period", sort=False):
        print(f"\n=== {per} ===")
        print(g[cols].round(3).to_string(index=False))
