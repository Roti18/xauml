r"""Semi-scalper on the MT5 DEMO account: M5 model (intraday.py scalp), D1 trend filter, buy AND sell.
Runs in a loop: after every M5 candle close it checks the signal, enters with SL/TP = +-2 ATR(M5),
and closes a trade still open after 12 candles (1h). One position at a time, own magic.
CV 2016-2023 at threshold 0.61: ~1 trade a week, win 60%. Holdout NOT tested yet.

  .venv\Scripts\python paper_scalp.py          # loop until Ctrl+C (MT5 open, Algo Trading on)
  .venv\Scripts\python paper_scalp.py --once   # one check, then exit
  .venv\Scripts\python paper_scalp.py --adaptive  # ~1 trade/day: enter when confidence is in the top 1% of
      the last 20 days (CV: 0.9 trades/day, win 54%, +16% in 8y, max DD 36%: near break-even). Own magic/log.
Model cached in models/scalp.txt, retrained when older than 7 days. Log: results/paper_scalp_log.csv
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import lightgbm as lgb
import MetaTrader5 as mt5
import pandas as pd

import config as C
import data
import intraday
import paper
import train

MAGIC = 180630
THR = 0.61
MODEL, FEATS = f"{C.MODELS}/scalp.txt", f"{C.MODELS}/scalp_features.json"
paper.LOG = f"{C.RESULTS}/paper_scalp_log.csv"


def model():
    if not os.path.exists(MODEL) or time.time() - os.path.getmtime(MODEL) > 7 * 86400:
        print("training scalp model on all M5 history (~1 min)...")
        d, feats = intraday.dataset("scalp")
        train.fit(d, feats).booster_.save_model(MODEL)
        json.dump(feats, open(FEATS, "w"))
    intraday.use("scalp")
    return lgb.Booster(model_file=MODEL), json.load(open(FEATS))


def mine():
    return [p for p in (mt5.positions_get(symbol=paper.SYMBOL) or []) if p.magic == MAGIC]


def deal(side, volume, position=None, sl=0.0, tp=0.0, comment="xauml scalp"):
    t = mt5.symbol_info_tick(paper.SYMBOL)
    req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": paper.SYMBOL, "volume": volume,
           "type": mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL, "price": t.ask if side > 0 else t.bid,
           "deviation": 20, "magic": MAGIC, "comment": comment, "type_time": mt5.ORDER_TIME_GTC,
           "type_filling": paper.filling()}
    if position:
        req["position"] = position
    else:
        req.update(sl=sl, tp=tp)
    return {**paper.send(req, False), "price": req["price"]}


ADAPTIVE_DAYS, ADAPTIVE_Q = 20, 0.99


def step(booster, feats, adaptive=False):
    n = 600 + ADAPTIVE_DAYS * 288 if adaptive else 600
    r = mt5.copy_rates_from_pos(paper.SYMBOL, mt5.TIMEFRAME_M5, 1, n)  # pos 0 = candle still forming
    m5 = pd.DataFrame(r)
    m5.index = pd.to_datetime(m5["time"], unit="s")
    m5 = m5[["open", "high", "low", "close"]].astype(float)
    X = data.features(m5, None, False).join(intraday.d1_context(m5.index, paper.candles()))
    x = X.iloc[[-1]]
    p = float(booster.predict(x[feats])[0])
    d1 = float(x["d1_dist_ma200"].iloc[0])
    atr = float(data.atr(m5).iloc[-1])
    now = mt5.symbol_info_tick(paper.SYMBOL).time
    row = {"bar": str(m5.index[-1]), "close": m5.close.iloc[-1], "p": round(p, 4), "d1_dist_ma200": round(d1, 4)}

    for pos in mine():  # time exit after HORIZON candles
        if now - pos.time >= C.HORIZON * 300:
            res = deal(-1 if pos.type == mt5.POSITION_TYPE_BUY else 1, pos.volume, pos.ticket, comment="xauml scalp timeout")
            print(f">>> TIMEOUT close {pos.ticket} P/L {pos.profit:+.2f} {res['comment']}")
    if adaptive:  # confidence in the D1 direction vs its own last 20 days
        P = pd.Series(booster.predict(X[feats].iloc[300:]), X.index[300:])
        conf = P.where(X["d1_dist_ma200"].iloc[300:] > 0, 1 - P)
        ref = float(conf.iloc[:-1].tail(ADAPTIVE_DAYS * 288).quantile(ADAPTIVE_Q))
        row["ref"] = round(ref, 4)
        go = conf.iloc[-1] >= ref and conf.iloc[-1] > 0.5
        side = (1 if d1 > 0 else -1) if go else 0
    else:
        side = 1 if p >= THR and d1 > 0 else -1 if p <= 1 - THR and d1 < 0 else 0
    if mine():
        p0 = mine()[0]
        row["action"] = "HOLD"
        extra = f" | {'BUY' if p0.type == 0 else 'SELL'} {p0.volume} @ {p0.price_open} SL {p0.sl} TP {p0.tp} P/L {p0.profit:+.2f}"
    elif side == 0:
        row["action"], extra = "NO TRADE", ""
    else:
        t = mt5.symbol_info_tick(paper.SYMBOL)
        i = mt5.symbol_info(paper.SYMBOL)
        price, dist = (t.ask if side > 0 else t.bid), C.BARRIER_ATR * atr
        sl, tp = round(price - side * dist, i.digits), round(price + side * dist, i.digits)
        lot, money_per_lot, vmin = paper.lot_for(paper.balance(mt5.account_info()), dist)
        if lot < vmin:
            res = {"ok": False, "comment": f"lot {lot} < min {vmin}"}
        else:
            res = deal(side, lot, sl=sl, tp=tp)
        row.update(res, side="BUY" if side > 0 else "SELL", lot=lot, sl=sl, tp=tp, risk_money=round(lot * money_per_lot, 2))
        row["action"] = row["side"] if res["ok"] else row["side"] + " FAILED"
        extra = f" | {row['side']} {lot} lot @ {res.get('price')} SL {sl} TP {tp} risk {row['risk_money']} {res['comment']}"
    paper.log({"run_time": datetime.now().isoformat(timespec="seconds"), **row})
    way, conf = ("BUY", p) if d1 > 0 else ("SELL", 1 - p)
    need = f" | {way} only, conf {conf:.3f} need {row['ref'] if 'ref' in row else THR:.3f}"
    print(f"{row['bar']} close {row['close']:.2f} p_up={p:.3f}{need} | d1_ma200={d1:+.1%} -> {row['action']}{extra}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--adaptive", action="store_true")
    a = ap.parse_args()
    if a.adaptive:
        MAGIC = 180631
        paper.LOG = f"{C.RESULTS}/paper_scalp_adaptive_log.csv"
    paper.connect()
    if not mt5.terminal_info().trade_allowed:
        sys.exit("Algo Trading is OFF in MT5")
    mt5.symbol_select(paper.SYMBOL, True)
    booster, feats = model()
    rule = f"top {1 - ADAPTIVE_Q:.0%} confidence of last {ADAPTIVE_DAYS} days" if a.adaptive else f"threshold {THR}"
    print(f"scalp loop: {rule}, buy only if D1 above MA200, sell only below. Ctrl+C to stop.")
    try:
        while True:
            try:
                step(booster, feats, a.adaptive)
            except Exception as e:  # keep the loop alive (disconnects, market closed)
                print("error:", e, flush=True)
            if a.once:
                break
            time.sleep(300 - time.time() % 300 + 5)  # wake 5s after the next M5 close
    except KeyboardInterrupt:
        print("stopped")
    finally:
        mt5.shutdown()
