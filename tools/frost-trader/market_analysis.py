#!/usr/bin/env python3
"""
frost-trader: market_analysis.py
Offline market analysis demo using synthetic OHLCV data.

Generates realistic candlestick data via a seeded random-walk model
(drift + volatility calibrated to historical crypto behaviour), then
runs the full indicator / strategy / backtest pipeline and prints a
comprehensive report.

Usage:
    python3 market_analysis.py                       # default 5 symbols
    python3 market_analysis.py --symbols BTC ETH     # subset
    python3 market_analysis.py --interval 4h --candles 500
    python3 market_analysis.py --backtest            # include backtest per symbol
    python3 market_analysis.py --seed 42             # reproducible
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from strategy import (
    indicator_snapshot, Signal, TradeSignal,
    EmaCrossover, RsiMeanReversion, MacdSignal, BollingerBreakout,
    MultiStrategy,
)
from backtest import Backtester, BacktestConfig, monte_carlo


# ── Synthetic Market Parameters ───────────────────────────────────────────────
# Price / vol calibrated to early-2026 crypto environment
MARKET_PARAMS = {
    # Prices updated 2026-04-04 via WebSearch (CoinMarketCap / CoinDesk live data)
    "BTC": {
        "price":    67_119.0,     # $67,119 as of 2026-04-04
        "annual_vol": 0.72,
        "annual_drift": 0.05,     # reduced drift reflecting post-ATH correction
        "label":    "Bitcoin",
    },
    "ETH": {
        "price":    2_059.0,      # $2,059 as of 2026-04-04
        "annual_vol": 0.85,
        "annual_drift": 0.04,
        "label":    "Ethereum",
    },
    "SOL": {
        "price":    80.32,        # $80.32 as of 2026-04-04
        "annual_vol": 1.10,
        "annual_drift": 0.06,
        "label":    "Solana",
    },
    "BNB": {
        "price":    589.0,        # $589 as of 2026-04-04
        "annual_vol": 0.65,
        "annual_drift": 0.03,
        "label":    "BNB",
    },
    "XRP": {
        "price":    1.32,         # $1.32 as of 2026-04-04
        "annual_vol": 0.95,
        "annual_drift": 0.02,
        "label":    "XRP",
    },
}

INTERVAL_HOURS = {
    "1m": 1/60, "5m": 5/60, "15m": 15/60, "30m": 30/60,
    "1h": 1.0, "4h": 4.0, "1d": 24.0,
}


# ── Candle Generator ──────────────────────────────────────────────────────────

def generate_candles(
    symbol: str,
    interval: str = "1h",
    n: int = 500,
    seed: Optional[int] = None,
) -> List[Dict]:
    """
    Generate realistic OHLCV candles using a geometric Brownian motion model
    with intra-bar high/low simulation.
    """
    params = MARKET_PARAMS.get(symbol.upper().replace("USDT", ""))
    if params is None:
        # Fallback generic crypto
        params = {"price": 1.0, "annual_vol": 0.80, "annual_drift": 0.05}

    rng = random.Random(seed if seed is not None else random.randint(0, 2**32))
    hours_per_bar = INTERVAL_HOURS.get(interval, 1.0)
    dt = hours_per_bar / 8760            # fraction of a year per bar

    vol   = params["annual_vol"]   * math.sqrt(dt)
    drift = params["annual_drift"] * dt - 0.5 * params["annual_vol"] ** 2 * dt

    # Start time: `n` bars ago from now
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    bar_ms = int(hours_per_bar * 3_600_000)
    start_ms = now_ms - n * bar_ms

    price = params["price"]
    candles = []

    for i in range(n):
        open_p = price

        # GBM log-return for close
        z = rng.gauss(0, 1)
        log_ret = drift + vol * z
        close_p = open_p * math.exp(log_ret)

        # Intra-bar high/low (Brownian bridge approximation)
        intra_vol = vol * 0.6
        wick_scale = abs(rng.gauss(0, intra_vol))
        direction = 1 if close_p >= open_p else -1
        high_p = max(open_p, close_p) * (1 + wick_scale * (0.5 + rng.random() * 0.5))
        low_p  = min(open_p, close_p) * (1 - wick_scale * (0.5 + rng.random() * 0.5))
        high_p = max(high_p, open_p, close_p)
        low_p  = min(low_p,  open_p, close_p)

        # Volume: lognormal, higher on volatile bars
        base_vol = params["price"] * 1000
        vol_multiplier = 1 + abs(log_ret) / vol * 2
        volume = base_vol * math.exp(rng.gauss(0, 0.4)) * vol_multiplier

        open_ms  = start_ms + i * bar_ms
        close_ms = open_ms + bar_ms - 1

        candles.append({
            "open_time":      open_ms,
            "open":           round(open_p,  8),
            "high":           round(high_p,  8),
            "low":            round(low_p,   8),
            "close":          round(close_p, 8),
            "volume":         round(volume,  2),
            "close_time":     close_ms,
            "quote_volume":   round(volume * (open_p + close_p) / 2, 2),
            "trades":         rng.randint(500, 5000),
            "taker_buy_volume": round(volume * rng.uniform(0.4, 0.6), 2),
        })

        price = close_p

    return candles


# ── Analysis Helpers ──────────────────────────────────────────────────────────

def _bar(value: float, min_v: float, max_v: float, width: int = 20) -> str:
    """ASCII progress bar."""
    if max_v == min_v:
        filled = width // 2
    else:
        filled = int((value - min_v) / (max_v - min_v) * width)
    filled = max(0, min(width, filled))
    return f"[{'█' * filled}{'░' * (width - filled)}]"


def _rsi_label(rsi: Optional[float]) -> str:
    if rsi is None:
        return "N/A"
    if rsi < 30:
        return f"{rsi:.1f} ⚡ OVERSOLD"
    if rsi > 70:
        return f"{rsi:.1f} 🔥 OVERBOUGHT"
    return f"{rsi:.1f}"


def _macd_label(macd: Optional[float], signal: Optional[float]) -> str:
    if macd is None or signal is None:
        return "N/A"
    diff = macd - signal
    arrow = "▲" if diff > 0 else "▼"
    return f"{macd:.6f}  sig={signal:.6f}  diff={diff:+.6f} {arrow}"


def _pct_b_label(pct_b: Optional[float]) -> str:
    if pct_b is None:
        return "N/A"
    bar = _bar(pct_b, 0, 1, 16)
    zone = "upper" if pct_b > 0.8 else ("lower" if pct_b < 0.2 else "mid")
    return f"{pct_b:.3f} {bar} {zone}"


def signal_emoji(sig: Signal) -> str:
    return {"BUY": "🟢 BUY", "SELL": "🔴 SELL", "HOLD": "⚪ HOLD"}[sig.value]


# ── Full Analysis ─────────────────────────────────────────────────────────────

def run_analysis(
    symbols: List[str],
    interval: str,
    n_candles: int,
    seed: Optional[int],
    run_backtest: bool,
) -> None:
    strategy = MultiStrategy([
        (EmaCrossover(fast=9, slow=21), 1.0),
        (RsiMeanReversion(oversold=30, overbought=70), 1.0),
        (MacdSignal(), 1.0),
        (BollingerBreakout(), 0.5),
    ])

    now_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    bar_hours = INTERVAL_HOURS.get(interval, 1.0)

    print(f"\n{'═' * 68}")
    print(f"  🧊 frost-trader  |  Market Analysis  |  {now_str}")
    print(f"     Interval: {interval}  |  Lookback: {n_candles} bars  "
          f"({n_candles * bar_hours:.0f}h / {n_candles * bar_hours / 24:.1f}d)")
    print(f"{'═' * 68}")

    results_summary = []

    for sym_short in symbols:
        symbol = sym_short.upper()
        full_sym = symbol + "USDT" if not symbol.endswith("USDT") else symbol
        params = MARKET_PARAMS.get(symbol.replace("USDT", ""), {})
        label = params.get("label", symbol)

        candles = generate_candles(symbol.replace("USDT", ""), interval, n_candles, seed)
        snap = indicator_snapshot(candles)
        sig = strategy.generate(full_sym, candles)

        price  = snap["price"]
        rsi14  = snap.get("rsi_14")
        ema9   = snap.get("ema_9")
        ema21  = snap.get("ema_21")
        ema50  = snap.get("ema_50")
        ema200 = snap.get("ema_200")
        macd_v = snap.get("macd")
        macd_s = snap.get("macd_signal")
        atr14  = snap.get("atr_14")
        bb_l   = snap.get("bb_lower")
        bb_u   = snap.get("bb_upper")
        pct_b  = snap.get("pct_b")

        # 24h change (last 24 bars vs previous 24 bars close, approx)
        if len(candles) >= 25:
            prev_close = candles[-25]["close"]
            chg_24h = (price - prev_close) / prev_close
        else:
            chg_24h = 0.0

        chg_sign = "+" if chg_24h >= 0 else ""

        print(f"\n  ┌─ {label} ({full_sym}) {'─' * (44 - len(label) - len(full_sym))}")
        print(f"  │  Price  : ${price:>14,.4f}   24h: {chg_sign}{chg_24h:.2%}")
        print(f"  │  Signal : {signal_emoji(sig.signal)}   conf={sig.confidence:.2f}")

        if ema9 and ema21 and ema50:
            trend = "UPTREND" if ema9 > ema21 > ema50 else \
                    "DOWNTREND" if ema9 < ema21 < ema50 else "MIXED"
            cross = "↑" if ema9 > ema21 else "↓"
            print(f"  │  EMAs   : 9={ema9:,.4f}  21={ema21:,.4f}  50={ema50:,.4f}  [{trend}]  EMA9/21{cross}")
            if ema200:
                pos = "above" if price > ema200 else "below"
                print(f"  │  EMA200 : {ema200:,.4f}  (price {pos} EMA200)")

        print(f"  │  RSI 14 : {_rsi_label(rsi14)}")
        print(f"  │  MACD   : {_macd_label(macd_v, macd_s)}")

        if bb_l and bb_u:
            bb_width_pct = (bb_u - bb_l) / price * 100
            print(f"  │  BB     : {bb_l:,.4f} — {bb_u:,.4f}  "
                  f"width={bb_width_pct:.2f}%  %B={_pct_b_label(pct_b)}")

        if atr14:
            atr_pct = atr14 / price * 100
            print(f"  │  ATR 14 : {atr14:,.4f}  ({atr_pct:.2f}% of price)")
            stop_dist = atr14 * 1.5
            sl = price - stop_dist
            tp = price + stop_dist * 2.0
            print(f"  │  Risk   : entry={price:,.4f}  SL={sl:,.4f}  TP={tp:,.4f}  R:R=2.0")

        print(f"  │  Reason : {sig.reason[:64]}")

        if run_backtest:
            # Use individual strategies for backtest to ensure enough signals
            from strategy import RsiMeanReversion as RSIStrat
            bt_strategy = MultiStrategy([
                (EmaCrossover(fast=9, slow=21), 1.0),
                (RsiMeanReversion(oversold=35, overbought=65), 1.0),
                (MacdSignal(), 1.0),
            ], buy_threshold=0.25, sell_threshold=0.25)
            bt_cfg = BacktestConfig(
                initial_balance=10_000,
                risk_per_trade_pct=0.01,
                min_candles_required=30,
                cooldown_candles=2,
            )
            bt = Backtester(bt_strategy, bt_cfg)
            bt_result = bt.run(candles, full_sym)
            mc = monte_carlo(bt_result, n_simulations=500)

            print(f"  │")
            print(f"  │  ── Backtest ({n_candles} bars) ─────────────────────────")
            print(f"  │  Trades    : {bt_result.to_dict()['total_trades']}  "
                  f"Win rate: {bt_result.win_rate():.2%}  "
                  f"PF: {bt_result.profit_factor():.2f}")
            print(f"  │  Return    : {bt_result.total_return():+.2%}  "
                  f"MaxDD: {bt_result.max_drawdown():.2%}  "
                  f"Sharpe: {bt_result.sharpe():.3f}")
            if "error" in mc:
                print(f"  │  Monte Carlo: {mc['error']}")
            else:
                print(f"  │  MC P(profit): {mc['prob_profit']:.2%}  "
                      f"Median: ${mc['final_balance']['median']:,.0f}  "
                      f"CI95: ${mc['final_balance']['ci_95_low']:,.0f}–"
                      f"${mc['final_balance']['ci_95_high']:,.0f}")

        print(f"  └{'─' * 65}")

        results_summary.append({
            "symbol":     full_sym,
            "price":      round(price, 4),
            "chg_24h":    round(chg_24h, 4),
            "signal":     sig.signal.value,
            "confidence": round(sig.confidence, 3),
            "rsi":        round(rsi14, 2) if rsi14 else None,
            "atr":        round(atr14, 4) if atr14 else None,
        })

    # ── Summary Table ─────────────────────────────────────────────────────────
    print(f"\n{'═' * 68}")
    print(f"  Summary")
    print(f"{'─' * 68}")
    print(f"  {'Symbol':<12} {'Price':>14}  {'24h':>7}  {'Signal':<6}  {'Conf':>5}  {'RSI':>6}")
    print(f"  {'─'*12} {'─'*14}  {'─'*7}  {'─'*6}  {'─'*5}  {'─'*6}")

    actionable = []
    for r in results_summary:
        sign = "+" if r["chg_24h"] >= 0 else ""
        sig_arrow = "▲" if r["signal"] == "BUY" else ("▼" if r["signal"] == "SELL" else "─")
        rsi_str = f"{r['rsi']:.1f}" if r["rsi"] else "N/A"
        print(f"  {r['symbol']:<12} ${r['price']:>13,.4f}  {sign}{r['chg_24h']:>6.2%}  "
              f"{sig_arrow} {r['signal']:<4}  {r['confidence']:>5.2f}  {rsi_str:>6}")
        if r["signal"] in ("BUY", "SELL"):
            actionable.append(r)

    if actionable:
        print(f"\n  Actionable signals:")
        for r in actionable:
            emoji = "🟢" if r["signal"] == "BUY" else "🔴"
            print(f"    {emoji} {r['symbol']:<12} {r['signal']}  conf={r['confidence']:.2f}")

    print(f"\n  Note: Prices are synthetic (geometric Brownian motion, calibrated to")
    print(f"  early-2026 ranges). Live data requires BINANCE_API_KEY in config.")
    print(f"{'═' * 68}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="market_analysis",
        description="frost-trader offline market analysis",
    )
    parser.add_argument("--symbols", nargs="+",
                        default=["BTC", "ETH", "SOL", "BNB", "XRP"])
    parser.add_argument("--interval", default="1h",
                        choices=list(INTERVAL_HOURS.keys()))
    parser.add_argument("--candles", type=int, default=400)
    parser.add_argument("--backtest", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    run_analysis(
        symbols=args.symbols,
        interval=args.interval,
        n_candles=args.candles,
        seed=args.seed,
        run_backtest=args.backtest,
    )


if __name__ == "__main__":
    main()
