#!/usr/bin/env python3
"""
frost-trader: live_session.py
Persistent paper-futures session manager.

Workflow
--------
  --open  [--prices BTC=83946 ETH=2135 ...]   # Open positions at current market prices
  --report [--prices ...]                      # 2-hour P&L report (pass updated prices)
  --close  [--prices ...]                      # Close all positions + log daily result
  --history                                    # Show daily log + self-correction history
  --auto                                       # open + (simulated 2h) + report in one shot

Self-correction
---------------
After each --close the system analyses past sessions and adjusts:
  - buy/sell threshold (±0.02 step)
  - ATR stop multiplier (±0.1 step)
  - ADX trend threshold (±1 step)
based on win-rate, avg RR, and regime accuracy.

State files
-----------
  ~/.frost-trader/live_positions.json   active open positions
  ~/.frost-trader/daily_log.json        cumulative daily results + param history
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── sys.path setup ─────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from market_analysis import generate_candles, MARKET_PARAMS
from strategy import (
    indicator_snapshot, detect_regime, MarketRegime,
    bollinger_bands, macd, obv,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("~/.frost-trader").expanduser()
POS_FILE   = DATA_DIR / "live_positions.json"
LOG_FILE   = DATA_DIR / "daily_log.json"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour helpers ─────────────────────────────────────────────────────────────
R  = "\033[91m"; G  = "\033[92m"; Y  = "\033[93m"
B  = "\033[94m"; M  = "\033[95m"; C  = "\033[96m"
W  = "\033[97m"; DIM = "\033[2m"; BOLD = "\033[1m"; RST = "\033[0m"

def _pct_color(v: float) -> str:
    if v > 0: return f"{G}+{v:.2f}%{RST}"
    if v < 0: return f"{R}{v:.2f}%{RST}"
    return f"{v:.2f}%"

def _score_color(v: float) -> str:
    if v >  0.5: return f"{G}{BOLD}STRONG BUY {RST}"
    if v >  0.2: return f"{G}BUY        {RST}"
    if v > -0.2: return f"{Y}HOLD       {RST}"
    if v > -0.5: return f"{R}SELL       {RST}"
    return              f"{R}{BOLD}STRONG SELL{RST}"

# ── Default strategy params (can be overridden by self-correction) ─────────────
DEFAULT_PARAMS = {
    "buy_threshold":     0.20,   # live: lower than backtest (0.30) to be responsive
    "sell_threshold":    0.20,
    "atr_stop_mult":     2.5,
    "tp_mult":           2.0,
    "adx_threshold":     18.0,
    "risk_per_trade":    0.01,
    "leverage":          5.0,
}

# ── Load / save helpers ────────────────────────────────────────────────────────

def _load_positions() -> Dict:
    if POS_FILE.exists():
        return json.loads(POS_FILE.read_text())
    return {"positions": [], "session_id": None, "opened_at": None, "params": DEFAULT_PARAMS.copy()}

def _save_positions(data: Dict):
    POS_FILE.write_text(json.dumps(data, indent=2))

def _load_log() -> Dict:
    if LOG_FILE.exists():
        return json.loads(LOG_FILE.read_text())
    return {"sessions": [], "current_params": DEFAULT_PARAMS.copy(), "corrections": []}

def _save_log(data: Dict):
    LOG_FILE.write_text(json.dumps(data, indent=2))

# ── Price helpers ──────────────────────────────────────────────────────────────

def _symbol_to_short(sym: str) -> str:
    return sym.replace("USDT", "").replace("BUSD", "")

def _get_candles(sym: str, params: Dict, bars: int = 400, seed: int = 0) -> List[Dict]:
    short = _symbol_to_short(sym)
    candles = generate_candles(sym, "1h", bars, seed=seed)
    real_price = params.get("price", None)
    if real_price and candles:
        ratio = real_price / candles[-1]["close"]
        for c in candles:
            for k in ("open", "high", "low", "close"):
                c[k] = round(c[k] * ratio, 8)
    return candles

# ── Signal generation ──────────────────────────────────────────────────────────

def _generate_signal(sym: str, candles: List[Dict], strat_params: Dict) -> Dict:
    """Return a signal dict with score, direction, indicators."""
    snap = indicator_snapshot(candles)
    regime, adx_val, regime_meta = detect_regime(candles)

    price = candles[-1]["close"]
    closes = [c["close"] for c in candles]

    # ── MACD ──
    macd_line, sig_line, hist = macd(closes, 12, 26, 9)
    macd_score = 0.0
    macd_cross = "NONE"
    if len(hist) >= 2 and hist[-1] is not None and hist[-2] is not None:
        if hist[-2] < 0 and hist[-1] > 0:
            macd_score = 0.7; macd_cross = "BULLISH"
        elif hist[-2] > 0 and hist[-1] < 0:
            macd_score = -0.7; macd_cross = "BEARISH"
        elif hist[-1] > hist[-2]:
            macd_score = 0.3
        else:
            macd_score = -0.3

    # ── Bollinger Bands ──
    upper_list, _mid_list, lower_list = bollinger_bands(closes, 20, 2.0)
    bb_score = 0.0
    bb_status = "MID"
    upper_val = next((v for v in reversed(upper_list) if v is not None), None)
    lower_val = next((v for v in reversed(lower_list) if v is not None), None)
    if upper_val and lower_val and upper_val != lower_val:
        pct_b = (price - lower_val) / (upper_val - lower_val)
        if pct_b > 0.85:
            bb_score = 0.6; bb_status = f"%B={pct_b:.2f} UPPER"
        elif pct_b < 0.15:
            bb_score = -0.6; bb_status = f"%B={pct_b:.2f} LOWER"
        else:
            bb_score = (pct_b - 0.5) * 0.8; bb_status = f"%B={pct_b:.2f}"
        if pct_b > 1.0:
            bb_score = 0.85; bb_status = f"BREAKOUT UP (%B={pct_b:.2f})"
        elif pct_b < 0.0:
            bb_score = -0.85; bb_status = f"BREAKOUT DOWN (%B={pct_b:.2f})"

    # ── RSI ──
    rsi_val = snap.get("rsi_14")
    rsi_score = 0.0
    if rsi_val:
        if rsi_val < 32:   rsi_score = 0.7
        elif rsi_val > 68: rsi_score = -0.7
        elif rsi_val < 45: rsi_score = 0.2
        elif rsi_val > 55: rsi_score = -0.2

    # ── EMA trend ──
    ema_score = 0.0
    ema9  = snap.get("ema_9")
    ema21 = snap.get("ema_21")
    ema200 = snap.get("ema_200")
    if ema9 and ema21:
        ema_score = 0.4 if ema9 > ema21 else -0.4
    if ema200 and price:
        ema_score += 0.2 if price > ema200 else -0.2

    # ── OBV divergence ──
    obv_vals = obv(candles)
    obv_score = 0.0
    if len(obv_vals) >= 20:
        obv_slope = _slope(obv_vals[-20:])
        price_slope = _slope([c["close"] for c in candles[-20:]])
        if obv_slope > 0 and price_slope < 0:
            obv_score = 0.4   # bullish divergence
        elif obv_slope < 0 and price_slope > 0:
            obv_score = -0.4  # bearish divergence
        elif obv_slope > 0:
            obv_score = 0.2
        else:
            obv_score = -0.2

    # ── Combined score ──
    raw_score = (
        ema_score * 0.25 +
        rsi_score * 0.20 +
        macd_score * 0.20 +
        bb_score  * 0.20 +
        obv_score * 0.15
    )

    # ADX regime filter
    adx_block = False
    if regime in (MarketRegime.RANGING,) and strat_params.get("adx_threshold", 18.0) > 0:
        adx_block = True
        raw_score *= 0.4   # dampen in ranging market
    if regime == MarketRegime.TRENDING_DOWN:
        raw_score -= 0.1   # slight bear bias in downtrend

    buy_thr  = strat_params.get("buy_threshold",  0.30)
    sell_thr = strat_params.get("sell_threshold", 0.30)

    if raw_score >= buy_thr:
        direction = "LONG"
    elif raw_score <= -sell_thr:
        direction = "SHORT"
    else:
        direction = "HOLD"

    return {
        "symbol":    sym,
        "price":     price,
        "score":     round(raw_score, 4),
        "direction": direction,
        "regime":    regime.value,
        "adx":       round(adx_val, 2) if adx_val else None,
        "adx_block": adx_block,
        "rsi":       round(rsi_val, 2) if rsi_val else None,
        "macd_cross": macd_cross,
        "bb_status": bb_status,
        "ema_trend": "UP" if ema_score > 0 else "DOWN",
    }

def _slope(values: List[float]) -> float:
    n = len(values)
    if n < 2: return 0.0
    x_mean = (n - 1) / 2
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return num / den if den else 0.0

# ── Position sizing ────────────────────────────────────────────────────────────

def _size_position(equity: float, price: float, atr: float, params: Dict) -> Tuple[float, float, float]:
    """Returns (qty, stop_loss, take_profit) for a LONG position. Caller inverts for SHORT."""
    stop_dist = atr * params["atr_stop_mult"] if atr else price * 0.02
    risk_amt   = equity * params["risk_per_trade"]
    qty        = risk_amt / stop_dist
    leverage   = params["leverage"]
    notional   = qty * price
    margin     = notional / leverage
    max_margin = equity * 0.05
    if margin > max_margin:
        margin = max_margin
        qty    = margin * leverage / price
    return qty, stop_dist, params["tp_mult"]

# ── OPEN command ───────────────────────────────────────────────────────────────

def cmd_open(prices: Dict[str, float], symbols: List[str], seed: int):
    log = _load_log()
    params = log["current_params"]

    session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    positions  = []
    equity     = 10_000.0   # paper portfolio start

    print(f"\n{BOLD}{C}{'═'*68}{RST}")
    print(f"{BOLD}{C}🧊 frost-trader │ LIVE SESSION OPEN │ {session_id} UTC{RST}")
    print(f"{BOLD}{C}{'═'*68}{RST}")
    print(f"{DIM}  Leverage: {params['leverage']}x  │  Risk/trade: {params['risk_per_trade']*100:.1f}%  │  ADX≥{params['adx_threshold']}{RST}")
    print(f"{DIM}  Buy thr: {params['buy_threshold']}  │  Sell thr: {params['sell_threshold']}  │  ATR×{params['atr_stop_mult']}{RST}")
    print()

    for sym in symbols:
        short = _symbol_to_short(sym)
        mparams = MARKET_PARAMS.get(short, {})
        if sym in prices:
            mparams = dict(mparams)
            mparams["price"] = prices[sym]
        sym_seed = seed + (abs(hash(sym)) % 9999)
        candles = _get_candles(sym, mparams, bars=400, seed=sym_seed)
        sig = _generate_signal(sym, candles, params)
        price = prices.get(sym, sig["price"])
        sig["price"] = price

        atr_vals = [abs(c["high"] - c["low"]) for c in candles[-20:]]
        atr = sum(atr_vals) / len(atr_vals) if atr_vals else price * 0.01

        direction = sig["direction"]
        label_dir = f"{G}▶ LONG {RST}" if direction == "LONG" else (f"{R}▼ SHORT{RST}" if direction == "SHORT" else f"{Y}── HOLD{RST}")

        print(f"  {BOLD}{sym:<10}{RST}  score={sig['score']:+.3f}  {_score_color(sig['score'])}  {label_dir}")
        rsi_str = f"{sig['rsi']:.1f}" if sig['rsi'] else "?"
        adx_str = f"{sig['adx']:.1f}" if sig['adx'] else "?"
        print(f"             price=${price:,.2f}  RSI={rsi_str}  ADX={adx_str}  regime={sig['regime']}")
        print(f"             MACD={sig['macd_cross']}  BB={sig['bb_status']}")

        if direction == "HOLD":
            print(f"             {DIM}⏭  No trade (score in hold zone){RST}")
        elif sig["adx_block"]:
            print(f"             {Y}⚠  ADX regime block — signal dampened{RST}")

        if direction in ("LONG", "SHORT"):
            qty, stop_dist, tp_mult = _size_position(equity, price, atr, params)
            if direction == "LONG":
                sl = price - stop_dist
                tp = price + stop_dist * tp_mult
            else:
                sl = price + stop_dist
                tp = price - stop_dist * tp_mult

            margin = (qty * price) / params["leverage"]
            notional = qty * price

            pos = {
                "symbol":     sym,
                "direction":  direction,
                "entry_price": price,
                "quantity":   qty,
                "stop_loss":  sl,
                "take_profit": tp,
                "margin":     margin,
                "notional":   notional,
                "leverage":   params["leverage"],
                "opened_at":  datetime.now(timezone.utc).isoformat(),
                "signal":     sig,
                "atr":        atr,
            }
            positions.append(pos)

            tp_pct = abs(tp - price) / price * 100
            sl_pct = abs(sl - price) / price * 100
            print(f"             {BOLD}→ Open {direction}  qty={qty:.4f}  margin=${margin:.2f}  notional=${notional:,.2f}{RST}")
            print(f"             SL=${sl:,.2f} (-{sl_pct:.2f}%)   TP=${tp:,.2f} (+{tp_pct:.2f}%)")

        print()

    state = {
        "session_id":  session_id,
        "opened_at":   datetime.now(timezone.utc).isoformat(),
        "equity_open": equity,
        "positions":   positions,
        "params":      params,
    }
    _save_positions(state)

    n = len(positions)
    total_margin = sum(p["margin"] for p in positions)
    print(f"  {BOLD}Positions opened: {n}   Total margin deployed: ${total_margin:,.2f}{RST}")
    print(f"  {DIM}State saved → {POS_FILE}{RST}")
    print(f"\n  {Y}⏰ Run  python3 live_session.py --report --prices BTC=<new> ETH=<new> ...  in ~2h{RST}")
    print(f"{C}{'═'*68}{RST}\n")

# ── REPORT command ─────────────────────────────────────────────────────────────

def cmd_report(prices: Dict[str, float]):
    state = _load_positions()
    positions = state.get("positions", [])
    if not positions:
        print(f"{Y}No open positions found. Run --open first.{RST}")
        return

    now = datetime.now(timezone.utc)
    opened_at = datetime.fromisoformat(state["opened_at"]) if state.get("opened_at") else now
    elapsed = (now - opened_at).total_seconds() / 3600

    print(f"\n{BOLD}{C}{'═'*68}{RST}")
    print(f"{BOLD}{C}🧊 frost-trader │ P&L REPORT │ +{elapsed:.1f}h elapsed{RST}")
    print(f"{BOLD}{C}{'═'*68}{RST}\n")

    total_pnl   = 0.0
    total_margin = 0.0
    results = []

    for pos in positions:
        sym       = pos["symbol"]
        direction = pos["direction"]
        entry     = pos["entry_price"]
        qty       = pos["quantity"]
        sl        = pos["stop_loss"]
        tp        = pos["take_profit"]
        margin    = pos["margin"]
        leverage  = pos["leverage"]
        total_margin += margin

        current = prices.get(sym, entry)   # fallback to entry if no new price

        if direction == "LONG":
            gross_pnl = (current - entry) * qty * leverage
            # check SL/TP
            if current <= sl:
                status = f"{R}SL HIT{RST}"; current = sl
                gross_pnl = (sl - entry) * qty * leverage
            elif current >= tp:
                status = f"{G}TP HIT{RST}"; current = tp
                gross_pnl = (tp - entry) * qty * leverage
            else:
                status = f"{Y}OPEN  {RST}"
        else:  # SHORT
            gross_pnl = (entry - current) * qty * leverage
            if current >= sl:
                status = f"{R}SL HIT{RST}"; current = sl
                gross_pnl = (entry - sl) * qty * leverage
            elif current <= tp:
                status = f"{G}TP HIT{RST}"; current = tp
                gross_pnl = (entry - tp) * qty * leverage
            else:
                status = f"{Y}OPEN  {RST}"

        pnl_pct = gross_pnl / margin * 100 if margin else 0
        total_pnl += gross_pnl

        move_pct = (current - entry) / entry * 100
        dir_icon = f"{G}▶{RST}" if direction == "LONG" else f"{R}▼{RST}"

        print(f"  {BOLD}{sym:<10}{RST} {dir_icon} {direction:<5}  {status}")
        print(f"             Entry:   ${entry:>12,.2f}")
        print(f"             Current: ${current:>12,.2f}  ({_pct_color(move_pct)})")
        if direction == "SHORT":
            move_pct = -move_pct
        print(f"             P&L:     ${gross_pnl:>+10,.2f}  ({_pct_color(pnl_pct)})  │  {leverage}x")
        print(f"             SL=${sl:,.2f}   TP=${tp:,.2f}")
        print()

        results.append({
            "symbol": sym, "direction": direction, "entry": entry,
            "exit": current, "pnl": gross_pnl, "pnl_pct": pnl_pct,
            "status": "SL" if "SL" in status else ("TP" if "TP" in status else "OPEN"),
        })

    equity_close = state["equity_open"] + total_pnl
    total_pnl_pct = total_pnl / state["equity_open"] * 100

    print(f"{'─'*68}")
    print(f"  Equity open:  ${state['equity_open']:>10,.2f}")
    print(f"  Total P&L:    ${total_pnl:>+10,.2f}  ({_pct_color(total_pnl_pct)})")
    print(f"  Equity now:   ${equity_close:>10,.2f}")
    print(f"  Margin used:  ${total_margin:>10,.2f}")
    print(f"{C}{'═'*68}{RST}\n")

    # Store interim results for --close
    state["last_report"] = {
        "reported_at": now.isoformat(),
        "elapsed_h":   elapsed,
        "prices":      {r["symbol"]: r["exit"] for r in results},
        "results":     results,
        "total_pnl":   total_pnl,
    }
    _save_positions(state)

# ── CLOSE command ──────────────────────────────────────────────────────────────

def cmd_close(prices: Dict[str, float]):
    """Close all positions, log the session, run self-correction."""
    cmd_report(prices)   # show final P&L first

    state     = _load_positions()
    positions = state.get("positions", [])
    if not positions:
        return

    log     = _load_log()
    params  = state.get("params", DEFAULT_PARAMS.copy())
    session = {
        "session_id":  state["session_id"],
        "opened_at":   state["opened_at"],
        "closed_at":   datetime.now(timezone.utc).isoformat(),
        "equity_open": state["equity_open"],
        "positions":   [],
        "total_pnl":   0.0,
        "params":      params,
    }

    for pos in positions:
        sym       = pos["symbol"]
        direction = pos["direction"]
        entry     = pos["entry_price"]
        qty       = pos["quantity"]
        sl        = pos["stop_loss"]
        tp        = pos["take_profit"]
        margin    = pos["margin"]
        leverage  = pos["leverage"]
        current   = prices.get(sym, entry)

        if direction == "LONG":
            if current <= sl: current = sl
            elif current >= tp: current = tp
            pnl = (current - entry) * qty * leverage
        else:
            if current >= sl: current = sl
            elif current <= tp: current = tp
            pnl = (entry - current) * qty * leverage

        pnl_pct = pnl / margin * 100 if margin else 0
        win = pnl > 0

        session["positions"].append({
            "symbol": sym, "direction": direction,
            "entry": entry, "exit": current,
            "pnl": pnl, "pnl_pct": pnl_pct,
            "win": win, "signal_score": pos["signal"]["score"],
        })
        session["total_pnl"] += pnl

    log["sessions"].append(session)

    # ── Self-correction ────────────────────────────────────────────────────────
    correction_msg = _self_correct(log)
    log["corrections"].append({
        "after_session": state["session_id"],
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "message":       correction_msg,
        "new_params":    log["current_params"],
    })
    _save_log(log)

    # Clear positions
    POS_FILE.write_text(json.dumps({"positions": [], "session_id": None, "opened_at": None, "params": log["current_params"]}, indent=2))

    total_pnl     = session["total_pnl"]
    equity_close  = state["equity_open"] + total_pnl
    pnl_pct_total = total_pnl / state["equity_open"] * 100

    print(f"\n{BOLD}{G if total_pnl >= 0 else R}{'═'*68}{RST}")
    print(f"{BOLD}  SESSION CLOSED  │  P&L: ${total_pnl:+,.2f} ({pnl_pct_total:+.2f}%){RST}")
    print(f"{'═'*68}")
    print(f"\n{BOLD}{Y}🔧 SELF-CORRECTION:{RST}")
    for line in correction_msg.split("\n"):
        print(f"   {line}")
    print(f"\n  {DIM}New params saved → {LOG_FILE}{RST}")
    print(f"{C}{'═'*68}{RST}\n")

# ── Self-correction algorithm ──────────────────────────────────────────────────

def _self_correct(log: Dict) -> str:
    sessions = log["sessions"]
    params   = log["current_params"]
    lines    = []

    if len(sessions) < 1:
        return "Not enough sessions for correction yet."

    # analyse last 5 sessions
    recent    = sessions[-5:]
    all_trades = [p for s in recent for p in s["positions"]]

    if not all_trades:
        return "No closed trades to analyse."

    total = len(all_trades)
    wins  = sum(1 for t in all_trades if t["win"])
    win_rate = wins / total if total else 0

    avg_pnl_pct = sum(t["pnl_pct"] for t in all_trades) / total if total else 0

    # Win rate correction
    if win_rate < 0.40 and params["buy_threshold"] < 0.50:
        params["buy_threshold"]  = round(params["buy_threshold"]  + 0.02, 3)
        params["sell_threshold"] = round(params["sell_threshold"] + 0.02, 3)
        lines.append(f"Win rate {win_rate:.0%} < 40% → raise thresholds to {params['buy_threshold']:.2f}")
    elif win_rate > 0.65 and params["buy_threshold"] > 0.15:
        params["buy_threshold"]  = round(params["buy_threshold"]  - 0.02, 3)
        params["sell_threshold"] = round(params["sell_threshold"] - 0.02, 3)
        lines.append(f"Win rate {win_rate:.0%} > 65% → lower thresholds to {params['buy_threshold']:.2f} (capture more trades)")

    # ATR stop correction
    sl_hits = sum(1 for t in all_trades if t.get("pnl_pct", 0) < -8)
    if sl_hits / total > 0.30 and params["atr_stop_mult"] < 4.0:
        params["atr_stop_mult"] = round(params["atr_stop_mult"] + 0.2, 2)
        lines.append(f"SL hit rate {sl_hits/total:.0%} > 30% → widen stop to ATR×{params['atr_stop_mult']}")
    elif sl_hits / total < 0.10 and params["atr_stop_mult"] > 1.5:
        params["atr_stop_mult"] = round(params["atr_stop_mult"] - 0.1, 2)
        lines.append(f"Low SL rate {sl_hits/total:.0%} → tighten stop to ATR×{params['atr_stop_mult']}")

    # ADX threshold correction
    ranging_losses = [t for t in all_trades
                      if not t["win"] and abs(t["signal_score"]) < 0.35]
    if len(ranging_losses) > total * 0.25 and params["adx_threshold"] < 25:
        params["adx_threshold"] = round(params["adx_threshold"] + 1.0, 1)
        lines.append(f"Many losses near threshold → raise ADX filter to {params['adx_threshold']}")

    # Overall poor performance
    if avg_pnl_pct < -3 and params["leverage"] > 2.0:
        params["leverage"] = round(params["leverage"] - 0.5, 1)
        lines.append(f"Avg P&L {avg_pnl_pct:.2f}% poor → reduce leverage to {params['leverage']}x")
    elif avg_pnl_pct > 5 and params["leverage"] < 10.0:
        params["leverage"] = round(params["leverage"] + 0.5, 1)
        lines.append(f"Avg P&L {avg_pnl_pct:.2f}% strong → increase leverage to {params['leverage']}x")

    log["current_params"] = params

    if not lines:
        lines.append(f"Win rate {win_rate:.0%}, avg P&L {avg_pnl_pct:.2f}% — no param changes (within tolerance)")

    lines.append(f"Sessions analysed: {len(recent)}  │  Trades: {total}  │  Win rate: {win_rate:.0%}")
    return "\n".join(lines)

# ── HISTORY command ────────────────────────────────────────────────────────────

def cmd_history():
    log = _load_log()
    sessions = log["sessions"]
    if not sessions:
        print(f"{Y}No sessions logged yet.{RST}")
        return

    print(f"\n{BOLD}{C}{'═'*68}{RST}")
    print(f"{BOLD}{C}🧊 frost-trader │ DAILY LOG │ {len(sessions)} sessions{RST}")
    print(f"{BOLD}{C}{'═'*68}{RST}\n")

    cumulative = 0.0
    for s in sessions:
        equity = s.get("equity_open", 10000)
        pnl    = s["total_pnl"]
        pct    = pnl / equity * 100
        cumulative += pnl
        wins   = sum(1 for p in s["positions"] if p["win"])
        total  = len(s["positions"])
        date   = s["opened_at"][:10]
        print(f"  {BOLD}{date}{RST}  {s['session_id']}")
        print(f"    P&L: ${pnl:>+9,.2f}  ({_pct_color(pct)})   Trades: {total}   Wins: {wins}/{total}")
        for p in s["positions"]:
            icon = G + "✓" + RST if p["win"] else R + "✗" + RST
            print(f"    {icon}  {p['symbol']:<10} {p['direction']:<5}  entry=${p['entry']:,.2f} → exit=${p['exit']:,.2f}  {_pct_color(p['pnl_pct'])}")
        print()

    print(f"{'─'*68}")
    print(f"  Cumulative P&L: ${cumulative:+,.2f}")

    print(f"\n{BOLD}{Y}Parameter Evolution:{RST}")
    print(f"  {'Parameter':<22} {'Current':>10}")
    print(f"  {'─'*34}")
    for k, v in log["current_params"].items():
        print(f"  {k:<22} {v:>10}")

    if log["corrections"]:
        print(f"\n{BOLD}{Y}Recent Corrections:{RST}")
        for c in log["corrections"][-3:]:
            print(f"  [{c['timestamp'][:10]}]")
            for line in c["message"].split("\n"):
                print(f"    {line}")
    print(f"{C}{'═'*68}{RST}\n")

# ── AUTO command (open + simulate 2h + report in one shot) ────────────────────

def cmd_auto(prices: Dict[str, float], symbols: List[str], seed: int):
    """For demo: open positions then simulate 2h of price movement and report."""
    cmd_open(prices, symbols, seed)

    print(f"\n{DIM}  ⏩ Simulating 2h price movement...{RST}\n")

    state     = _load_positions()
    positions = state.get("positions", [])
    sim_prices = {}

    for pos in positions:
        sym   = pos["symbol"]
        short = _symbol_to_short(sym)
        mp    = MARKET_PARAMS.get(short, {})
        # GBM step: 2 hours out of 8760 hours/year
        vol_h = mp.get("annual_vol", 0.7) / math.sqrt(8760)
        drift_h = mp.get("annual_drift", 0.05) / 8760

        import random
        rng = random.Random(seed + hash(sym) % 1000)
        entry = pos["entry_price"]
        price = entry
        for _ in range(2):
            z = rng.gauss(0, 1)
            price *= math.exp((drift_h - 0.5 * vol_h**2) + vol_h * z)

        sim_prices[sym] = round(price, 2)

    cmd_report(sim_prices)

# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_prices(raw: List[str]) -> Dict[str, float]:
    """Parse  BTC=83946  BTCUSDT=83946  etc."""
    out = {}
    for item in raw:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip().upper()
        if not k.endswith("USDT"):
            k += "USDT"
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out

def main():
    ap = argparse.ArgumentParser(description="frost-trader live session manager")
    ap.add_argument("--open",    action="store_true", help="Open new positions")
    ap.add_argument("--report",  action="store_true", help="Report P&L of open positions")
    ap.add_argument("--close",   action="store_true", help="Close all + log + self-correct")
    ap.add_argument("--history", action="store_true", help="Show daily log")
    ap.add_argument("--auto",    action="store_true", help="Open + simulate 2h + report")
    ap.add_argument("--prices",  nargs="+", default=[], metavar="SYM=PRICE",
                    help="Current prices, e.g. BTC=83946 ETH=2135")
    ap.add_argument("--symbols", nargs="+",
                    default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"])
    ap.add_argument("--seed",    type=int, default=20260404)
    args = ap.parse_args()

    prices = _parse_prices(args.prices)

    if args.history:
        cmd_history()
    elif args.open:
        cmd_open(prices, args.symbols, args.seed)
    elif args.report:
        cmd_report(prices)
    elif args.close:
        cmd_close(prices)
    elif args.auto:
        cmd_auto(prices, args.symbols, args.seed)
    else:
        ap.print_help()

if __name__ == "__main__":
    main()
