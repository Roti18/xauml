"""All knobs in one place. Change here, rerun train -> evaluate -> (rarely) test.
experiment.py overrides DATA/HORIZON/BARRIER_ATR/MACRO itself to compare setups."""
# D1 buy-filter chosen from experiment.py grid (2026-12-06): long-only beat always-long on
# return/drawdown in 46 of 48 variants at horizon 20 / barrier 2.0. Sells never had an edge.
# Previous setup: DATA="data/XAU_1h_data.csv", HORIZON=8, BARRIER_ATR=1.0, MIN_TRADES_PER_FOLD=30
DATA = "data/XAU_1d_data.csv"
# daily DXY/US10Y from fetch_macro.py. Off: lowered CV AUC on H1 and on all 4 D1 variants (2026-12-06).
MACRO = None  # "data/macro_daily.csv"

HORIZON = 20         # max candles a trade is held (D1 -> ~1 month)
BARRIER_ATR = 2.0    # TP = SL = BARRIER_ATR * ATR(14) from entry close
COST = 0.0002        # round-trip cost per trade, fraction of price (~spread + slippage)

FIRST_TEST_YEAR = 2010         # CV: first walk-forward test year (trains on everything before)
HOLDOUT_START = "2024-01-01"   # untouched until test.py; don't tune on it

EXTRA_FEATURES = True    # long-lookback context (3m / 1y on D1)
HALF_LIFE_YEARS = 5      # training rows lose half their weight every 5 years back

TREND_FILTER = True      # buy only above MA200 (sell only below). CV: better return/drawdown at all 6 thresholds with 1% sizing
RISK_PER_TRADE = 0.01    # size each trade so hitting the stop loses 1% of the account
                         # (pnl/max_dd then in account terms). None = full size, pnl = price return.

ENTRY_LIMIT_ATR = 0.25  # paper.py: BUY LIMIT this many D1 ATR below price; unfilled -> market buy before day close
                         # (experiment_entry.py: ret/dd 5.4 vs 4.4 market). 0 = market order at once.

MODE = "long"        # "both" | "long" (buy-only) | "asym" (short needs SHORT_THR confidence)
SHORT_THR = 0.66         # only used by MODE="asym": short if p <= 1 - SHORT_THR
THRESHOLDS = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]  # long if p>=thr (short if p<=1-thr in "both")
MIN_TRADES = 100               # threshold ignored if CV has fewer trades in total (whole years flat is fine in "long")
# best threshold on CV = highest total return / max drawdown (not raw return: drawdown is what kills accounts)

LGB_PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)

RESULTS = "results"
MODELS = "models"
