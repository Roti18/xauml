r"""Semi-automatic paper trading on an MT5 DEMO account (refuses anything else).
Run once a day after the D1 candle closes (from ~05:00-06:00 WIB). MT5 must be open, logged in,
with Algo Trading on.

  .venv\Scripts\python paper.py            # close expired trades, signal, BUY if signal
  .venv\Scripts\python paper.py --dry-run  # same, but only order_check (no order sent)
  .venv\Scripts\python paper.py --report   # only evaluate closed paper trades vs backtest
  .venv\Scripts\python paper.py --smoke    # plumbing test: open 0.01 lot BUY, close it at once (own tag)
  .venv\Scripts\python paper.py --no-filter  # side test without MA200 filter (own magic and log files)
  .venv\Scripts\python paper.py --fallback   # before D1 close: unfilled BUY LIMIT -> cancel, market BUY
With ENTRY_LIMIT_ATR > 0 (config.py) the daily run places a BUY LIMIT instead of buying at once.

Writes results/paper_log.csv (every run) and results/paper_trades.csv (closed trades).
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import pandas as pd

import config as C
import data
import train

SYMBOL = "XAUUSD"
MAGIC = 180618                      # tags our orders so manual trades are never touched
SMOKE_MAGIC = MAGIC + 1             # smoke tests, excluded from the report
MT5_FROM = datetime(2024, 1, 1)     # MT5 bars from here, Kaggle history before
LOG = f"{C.RESULTS}/paper_log.csv"
TRADES = f"{C.RESULTS}/paper_trades.csv"


def connect():
    if not mt5.initialize():
        sys.exit(f"MT5 not reachable: {mt5.last_error()}. Open MT5 and log in to the demo account.")
    a = mt5.account_info()
    if a is None or a.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        mt5.shutdown()
        sys.exit("REFUSED: not a demo account. paper.py only trades demo.")
    return a


def balance(acc):
    """BALANCE in .env (account currency) overrides the real equity for sizing; empty/missing = real equity."""
    if os.path.exists(".env"):
        for line in open(".env"):
            k, _, v = line.partition("=")
            if k.strip() == "BALANCE" and v.strip():
                return float(v)
    return acc.equity


def server_now():
    # MetaQuotes-style server time = New York + 7h (D1 candle closes at NY 17:00 = server 00:00)
    return datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None) + timedelta(hours=7)


def candles():
    r = mt5.copy_rates_range(SYMBOL, mt5.TIMEFRAME_D1, MT5_FROM, datetime.now() + timedelta(days=2))
    if r is None or len(r) == 0:
        sys.exit(f"no D1 data for {SYMBOL}: {mt5.last_error()}")
    m = pd.DataFrame(r)
    m.index = pd.to_datetime(m["time"], unit="s")
    m = m[["open", "high", "low", "close"]].astype(float)
    m = m[m.index.normalize() < pd.Timestamp(server_now()).normalize()]  # closed candles only
    old = data.load(C.DATA)
    return pd.concat([old[old.index < m.index[0]], m])


def signal(df):
    X = data.features(df, None, C.EXTRA_FEATURES)
    d, feats = train.build(df)
    p = float(train.fit(d, feats).predict_proba(X.iloc[[-1]][feats])[:, 1][0])
    thr = json.load(open(f"{C.RESULTS}/best.json"))["threshold"]
    dist = float(X["dist_ma200"].iloc[-1])
    buy = p >= thr and (dist > 0 or not C.TREND_FILTER)
    return {"bar": str(df.index[-1].date()), "close": float(df["close"].iloc[-1]), "p": round(p, 4),
            "threshold": thr, "dist_ma200": round(dist, 4), "atr": float(data.atr(df).iloc[-1]), "buy": buy}


def ours():
    return [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC]


def pending():
    return [o for o in (mt5.orders_get(symbol=SYMBOL) or []) if o.magic == MAGIC]


def cancel(o, dry):
    return send({"action": mt5.TRADE_ACTION_REMOVE, "order": o.ticket}, dry)


def send(req, dry):
    res = mt5.order_check(req) if dry else mt5.order_send(req)
    if res is None:
        return {"ok": False, "retcode": None, "comment": str(mt5.last_error())}
    ok = res.retcode == 0 if dry else res.retcode == mt5.TRADE_RETCODE_DONE
    return {"ok": ok, "retcode": res.retcode, "comment": res.comment, "order": getattr(res, "order", 0)}


def filling():
    fm = mt5.symbol_info(SYMBOL).filling_mode
    return mt5.ORDER_FILLING_FOK if fm & 1 else mt5.ORDER_FILLING_IOC if fm & 2 else mt5.ORDER_FILLING_RETURN


def close_expired(df, dry):
    out = []
    for pos in ours():
        opened = pd.Timestamp(pos.time, unit="s").normalize()
        held = int((df.index > opened).sum())          # closed D1 candles since entry day
        if held < C.HORIZON:
            continue
        tick = mt5.symbol_info_tick(SYMBOL)
        req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": SYMBOL, "volume": pos.volume, "type": mt5.ORDER_TYPE_SELL,
               "position": pos.ticket, "price": tick.bid, "deviation": 50, "magic": MAGIC,
               "comment": "xauml timeout", "type_time": mt5.ORDER_TIME_GTC, "type_filling": filling()}
        out.append({"ticket": pos.ticket, "held": held, **send(req, dry)})
    return out


def lot_for(equity, sl_dist):
    i = mt5.symbol_info(SYMBOL)
    money_per_lot = sl_dist / i.trade_tick_size * i.trade_tick_value   # loss of 1 lot if SL is hit
    lot = math.floor(equity * C.RISK_PER_TRADE / money_per_lot / i.volume_step) * i.volume_step
    return round(min(lot, i.volume_max), 2), money_per_lot, i.volume_min


def buy(sig, equity, dry, sl=None, tp=None):
    """SL/TP = price +-BARRIER_ATR*ATR. With ENTRY_LIMIT_ATR > 0 places a BUY LIMIT that far below
    price (same SL/TP, so a fill means less risk, more reward); else a market BUY.
    Passing sl/tp = market BUY against those levels (fallback for an unfilled limit)."""
    tick = mt5.symbol_info_tick(SYMBOL)
    i = mt5.symbol_info(SYMBOL)
    ref = tick.ask
    if sl is None:
        sl, tp = round(ref - C.BARRIER_ATR * sig["atr"], i.digits), round(ref + C.BARRIER_ATR * sig["atr"], i.digits)
        limit = C.ENTRY_LIMIT_ATR > 0
    else:
        limit = False
    price = round(ref - C.ENTRY_LIMIT_ATR * sig["atr"], i.digits) if limit else ref
    if price <= sl:
        return {"ok": False, "comment": f"price {price} already at/below SL {sl}"}
    lot, money_per_lot, vmin = lot_for(equity, price - sl)
    if lot < vmin:
        return {"ok": False, "comment": f"lot {lot} < min {vmin}: account too small for 1% risk"}
    req = {"symbol": SYMBOL, "volume": lot, "price": price, "sl": sl, "tp": tp, "magic": MAGIC,
           "comment": "xauml d1", "type_time": mt5.ORDER_TIME_GTC}
    if limit:
        req.update(action=mt5.TRADE_ACTION_PENDING, type=mt5.ORDER_TYPE_BUY_LIMIT, type_filling=mt5.ORDER_FILLING_RETURN)
    else:
        req.update(action=mt5.TRADE_ACTION_DEAL, type=mt5.ORDER_TYPE_BUY, deviation=50, type_filling=filling())
    return {**send(req, dry), "order_type": "BUY LIMIT" if limit else "BUY", "lot": lot, "price": price,
            "sl": sl, "tp": tp, "risk_money": round(lot * money_per_lot, 2)}


def fallback(equity, dry):
    """Before the D1 close: an unfilled BUY LIMIT is cancelled and replaced by a market BUY, same SL/TP."""
    rows = []
    for o in pending():
        c = cancel(o, dry)
        res = buy(None, equity, dry, sl=o.sl, tp=o.tp) if c["ok"] else {"ok": False}
        rows.append({"run_time": datetime.now().isoformat(timespec="seconds"), "dry_run": dry, "cancelled": o.ticket,
                     **res, "action": "FALLBACK BUY" if res["ok"] else "FALLBACK FAILED"})
        log(rows[-1])
    print(json.dumps(rows, indent=2, default=str) if rows else "fallback: no unfilled BUY LIMIT")


def smoke(dry):
    """Open the minimum BUY with SL/TP and close it right away: proves orders really fill."""
    i, tick = mt5.symbol_info(SYMBOL), mt5.symbol_info_tick(SYMBOL)
    base = {"action": mt5.TRADE_ACTION_DEAL, "symbol": SYMBOL, "volume": i.volume_min, "deviation": 50,
            "magic": SMOKE_MAGIC, "comment": "xauml smoke", "type_time": mt5.ORDER_TIME_GTC, "type_filling": filling()}
    opened = send({**base, "type": mt5.ORDER_TYPE_BUY, "price": tick.ask,
                   "sl": round(tick.ask - 50, i.digits), "tp": round(tick.ask + 50, i.digits)}, dry)
    print("open :", opened)
    if dry or not opened["ok"]:
        return
    pos = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == SMOKE_MAGIC]
    for p in pos:
        closed = send({**base, "type": mt5.ORDER_TYPE_SELL, "position": p.ticket,
                       "price": mt5.symbol_info_tick(SYMBOL).bid}, dry)
        print("close:", closed)
    print("SMOKE OK" if pos else "SMOKE: opened but position not found, check MT5")


def log(row):
    old = pd.read_csv(LOG) if os.path.exists(LOG) else None
    pd.concat([old, pd.DataFrame([row])]).to_csv(LOG, index=False)


def report():
    deals = mt5.history_deals_get(datetime(2026, 1, 1), datetime.now() + timedelta(days=1)) or []
    deals = [d for d in deals if d.magic == MAGIC]
    if not deals:
        print("report: no closed paper trades yet")
        return
    df = pd.DataFrame([d._asdict() for d in deals])
    df["net"] = df["profit"] + df["commission"] + df["swap"] + df.get("fee", 0)
    risk = {}
    if os.path.exists(LOG):
        lg = pd.read_csv(LOG)
        lg = lg[lg["action"].isin(["BUY", "BUY LIMIT", "FALLBACK BUY"])]
        risk = dict(zip(lg["order"], lg["risk_money"]))
    rows = []
    for pid, g in df.groupby("position_id"):
        if not (g["entry"] == mt5.DEAL_ENTRY_OUT).any():
            continue  # still open
        r = risk.get(pid)
        rows.append({"position": pid, "open": pd.Timestamp(g["time"].min(), unit="s"),
                     "close": pd.Timestamp(g["time"].max(), unit="s"), "net": round(g["net"].sum(), 2),
                     "risk_money": r, "R": round(g["net"].sum() / r, 3) if r else None})
    if not rows:
        print("report: no closed paper trades yet")
        return
    t = pd.DataFrame(rows)
    t.to_csv(TRADES, index=False)
    best = json.load(open(f"{C.RESULTS}/best.json"))
    print(t.to_string(index=False))
    print(f"\npaper: {len(t)} trades | win rate {(t.net > 0).mean():.0%} | total R {t.R.sum():.2f} | avg R {t.R.mean():.2f}")
    print(f"backtest CV expects: win rate {best['win_rate']:.0%} | avg R {best['avg_ret'] / C.RISK_PER_TRADE:.2f}")
    if len(t) < 20:
        print("(under 20 trades: too few to judge, keep running)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-filter", action="store_true", help="ignore MA200 filter, separate magic/log")
    ap.add_argument("--fallback", action="store_true", help="before D1 close: unfilled BUY LIMIT -> market BUY")
    a = ap.parse_args()
    if a.no_filter:  # side experiment: more entries, kept apart from the main paper test
        C.TREND_FILTER = False
        MAGIC = 180620
        LOG, TRADES = f"{C.RESULTS}/paper_log_nofilter.csv", f"{C.RESULTS}/paper_trades_nofilter.csv"
    acc = connect()
    try:
        if a.report:
            report()
            sys.exit()
        if not mt5.terminal_info().trade_allowed and not a.dry_run:
            sys.exit("Algo Trading is OFF in MT5: click the 'Algo Trading' button in the toolbar, then rerun.")
        mt5.symbol_select(SYMBOL, True)
        if a.smoke:
            smoke(a.dry_run)
            sys.exit()
        if a.fallback:
            fallback(balance(acc), a.dry_run)
            sys.exit()
        for o in pending():  # yesterday's limit that the fallback run missed: stale, drop it
            print("cancel stale BUY LIMIT", o.ticket, cancel(o, a.dry_run))
        df = candles()
        sig = signal(df)
        closed = close_expired(df, a.dry_run)
        open_now = ours()
        row = {"run_time": datetime.now().isoformat(timespec="seconds"), "dry_run": a.dry_run,
               "equity": acc.equity, "sizing_balance": balance(acc), **sig, "closed_expired": json.dumps(closed), "open_positions": len(open_now)}
        if open_now:
            row["action"] = "HOLD (position open)"
        elif not sig["buy"]:
            row["action"] = "NO TRADE"
        else:
            res = buy(sig, balance(acc), a.dry_run)
            row.update(res)
            kind = res.get("order_type", "BUY")
            row["action"] = kind if res["ok"] and not a.dry_run else (f"{kind} (dry-run ok)" if res["ok"] else f"{kind} FAILED")
        log(row)
        print(json.dumps(row, indent=2, default=str))
        print(f"\n>>> {row['action']}  (signal p={sig['p']} thr={sig['threshold']}, dist_ma200={sig['dist_ma200']:+.1%})")
        for p in ours():
            print(f">>> OPEN BUY {p.volume} lot @ {p.price_open} | SL {p.sl} | TP {p.tp} | now {p.price_current} | P/L {p.profit:+.2f}")
        for o in pending():
            print(f">>> WAITING BUY LIMIT {o.volume_current} lot @ {o.price_open} | SL {o.sl} | TP {o.tp} | unfilled -> market buy at fallback run")
        if row.get("order_type") and row.get("ok"):
            print(f">>> {row['order_type']} {row['lot']} lot @ {row['price']} | SL {row['sl']} | TP {row['tp']} | risk {row['risk_money']}")
        report()
    finally:
        mt5.shutdown()
