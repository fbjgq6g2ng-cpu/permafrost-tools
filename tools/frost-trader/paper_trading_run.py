#!/usr/bin/env python3
"""
frost-trader: paper_trading_run.py
Offline paper trading simulator — bar-by-bar replay of synthetic candles.

Simulates a fully live trading loop:
  1.  Generates N candles per symbol via the GBM model
  2.  Replays bars one at a time (like a real market clock)
  3.  On each bar: runs MultiStrategy → checks risk → executes paper orders
  4.  Manages open positions (stop-loss, take-profit, trailing stop)
  5.  Prints a real-time execution log with colour-coded trade events
  6.  Produces a final portfolio + performance report

Usage:
    python3 paper_trading_run.py                         # default session
    python3 paper_trading_run.py --symbols BTC ETH SOL   # custom symbols
    python3 paper_trading_run.py --interval 4h --bars 200
    python3 paper_trading_run.py --balance 50000 --risk 0.02
    python3 paper_trading_run.py --seed 42               # reproducible
    python3 paper_trading_run.py --no-trail              # disable trailing stop
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from market_analysis import generate_candles, MARKET_PARAMS, INTERVAL_HOURS
from strategy import (
    Signal, TradeSignal,
    EmaCrossover, RsiMeanReversion, MacdSignal, BollingerBreakout,
    MultiStrategy, RegimeFilteredStrategy, indicator_snapshot, atr as calc_atr,
)
from risk import RiskConfig, RiskManager, PositionSize
from portfolio import Portfolio, Position, Trade


# ── ANSI colour helpers ───────────────────────────────────────────────────────

def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"

GREEN  = lambda t: _c(t, "32")
RED    = lambda t: _c(t, "31")
YELLOW = lambda t: _c(t, "33")
CYAN   = lambda t: _c(t, "36")
BOLD   = lambda t: _c(t, "1")
DIM    = lambda t: _c(t, "2")


# ── Execution Config ──────────────────────────────────────────────────────────

@dataclass
class ExecConfig:
    symbols: List[str]
    interval: str          = "1h"
    total_bars: int        = 400
    warmup_bars: int       = 60        # bars needed before signals fire
    initial_balance: float = 10_000.0
    commission_rate: float = 0.001     # 0.1%
    slippage_pct: float    = 0.0003    # 0.03%
    risk_per_trade: float  = 0.01      # 1% per trade
    max_positions: int     = 3
    atr_stop_mult: float   = 1.5
    tp_mult: float         = 2.0
    trail_pct: float       = 0.015     # 1.5% trailing stop
    trailing_stop: bool    = True
    buy_threshold: float   = 0.30
    sell_threshold: float  = 0.30
    cooldown_bars: int     = 5
    seed: Optional[int]    = None
    speed: float           = 0.0       # seconds between bars (0 = instant)
    save: bool             = True      # persist session JSON to disk
    use_regime: bool       = False     # wrap strategy with ADX regime filter
    adx_threshold: float   = 18.0     # ADX minimum to allow entries
    futures: bool          = False     # enable futures mode (long + short)
    leverage: float        = 5.0      # leverage multiplier for futures


# ── Open Position Tracker ─────────────────────────────────────────────────────

@dataclass
class LivePosition:
    symbol: str
    entry_bar: int
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    cost_basis: float
    strategy: str
    direction: str        = "LONG"    # "LONG" | "SHORT"
    leverage: float       = 1.0
    trail_active: bool    = False
    peak_price: float     = 0.0

    def __post_init__(self):
        if self.peak_price == 0:
            self.peak_price = self.entry_price

    def unrealized_pnl(self, price: float) -> float:
        if self.direction == "SHORT":
            return (self.entry_price - price) * self.quantity * self.leverage
        return (price - self.entry_price) * self.quantity * self.leverage

    def unrealized_pct(self, price: float) -> float:
        if self.direction == "SHORT":
            return (self.entry_price - price) / self.entry_price
        return (price - self.entry_price) / self.entry_price


# ── Closed Trade ──────────────────────────────────────────────────────────────

@dataclass
class ClosedTrade:
    symbol: str
    entry_bar: int
    exit_bar: int
    entry_price: float
    exit_price: float
    quantity: float
    gross_pnl: float
    commission: float
    net_pnl: float
    pnl_pct: float
    exit_reason: str
    strategy: str
    duration_bars: int


# ── Paper Trading Engine ──────────────────────────────────────────────────────

class PaperTradingEngine:

    def __init__(self, cfg: ExecConfig):
        self.cfg = cfg

        _base = MultiStrategy([
            (EmaCrossover(fast=9, slow=21, trend_period=50), 1.0),
            (RsiMeanReversion(oversold=32, overbought=68, trend_period=50), 1.2),
            (MacdSignal(fast=12, slow=26, signal_period=9), 1.0),
            (BollingerBreakout(period=20, std_dev=2.0, rsi_period=14), 0.6),
        ], buy_threshold=cfg.buy_threshold, sell_threshold=cfg.sell_threshold)

        if cfg.use_regime:
            self.strategy = RegimeFilteredStrategy(
                _base,
                adx_period=14,
                adx_trend_threshold=cfg.adx_threshold,
                ema_trend_period=50,
                block_ranging=True,
                block_downtrend_buys=True,
                confidence_boost_trending=0.10,
            )
        else:
            self.strategy = _base

        self.cash: float = cfg.initial_balance
        self.positions: Dict[str, LivePosition] = {}
        self.closed_trades: List[ClosedTrade] = []
        self.equity_curve: List[float] = [cfg.initial_balance]
        self.last_trade_bar: Dict[str, int] = {}
        self.bar_index: int = 0

        # Pre-generate full candles for all symbols
        self.candles: Dict[str, List[Dict]] = {}
        for sym in cfg.symbols:
            short = sym.upper().replace("USDT", "")
            self.candles[sym] = generate_candles(
                short, cfg.interval, cfg.total_bars, seed=cfg.seed
            )

    # ── Main Loop ─────────────────────────────────────────────────────────────

    def run(self):
        cfg = self.cfg
        total = cfg.total_bars
        warmup = cfg.warmup_bars

        self._header()

        for bar_i in range(warmup, total):
            self.bar_index = bar_i

            # Current prices
            prices = {
                sym: self.candles[sym][bar_i]["close"]
                for sym in cfg.symbols
            }

            # ── 1. Manage open positions first ────────────────────────────────
            for sym in list(self.positions.keys()):
                self._manage_position(sym, bar_i, prices[sym])

            # ── 2. Scan for entries ───────────────────────────────────────────
            if len(self.positions) < cfg.max_positions:
                for sym in cfg.symbols:
                    if sym in self.positions:
                        continue
                    cooldown_ok = (bar_i - self.last_trade_bar.get(sym, 0)) >= cfg.cooldown_bars
                    if not cooldown_ok:
                        continue
                    window = self.candles[sym][: bar_i + 1]
                    sig = self.strategy.generate(sym, window)
                    if sig.signal == Signal.BUY:
                        self._open_position(sym, bar_i, prices[sym], sig, window, "LONG")
                    elif sig.signal == Signal.SELL and cfg.futures:
                        self._open_position(sym, bar_i, prices[sym], sig, window, "SHORT")

            # ── 3. Equity snapshot ────────────────────────────────────────────
            equity = self._equity(prices)
            self.equity_curve.append(equity)

            if cfg.speed > 0:
                time.sleep(cfg.speed)

        # ── Force-close all remaining positions ───────────────────────────────
        final_prices = {sym: self.candles[sym][-1]["close"] for sym in cfg.symbols}
        for sym in list(self.positions.keys()):
            self._close_position(sym, self.bar_index, final_prices[sym], "SESSION_END")

        self._final_report(final_prices)

    # ── Position Management ───────────────────────────────────────────────────

    def _open_position(
        self,
        sym: str,
        bar_i: int,
        price: float,
        sig: TradeSignal,
        window: List[Dict],
        direction: str = "LONG",
    ):
        cfg = self.cfg
        slip = cfg.slippage_pct
        # For SHORT, we sell at a slightly lower fill price
        fill_price = price * (1 + slip) if direction == "LONG" else price * (1 - slip)

        # ATR-based stop / take-profit
        atr_vals = calc_atr(window, 14)
        atr_val = next((v for v in reversed(atr_vals) if v is not None), None)
        stop_dist = (atr_val * cfg.atr_stop_mult) if atr_val else fill_price * 0.02

        if direction == "LONG":
            sl = fill_price - stop_dist
            tp = fill_price + stop_dist * cfg.tp_mult
        else:  # SHORT
            sl = fill_price + stop_dist          # stop above entry
            tp = fill_price - stop_dist * cfg.tp_mult  # profit below entry

        # Position sizing: risk 1% of equity per trade (on notional basis)
        equity = self._equity({sym: price})
        risk_amount = equity * cfg.risk_per_trade
        qty = risk_amount / stop_dist if stop_dist > 0 else 0

        # Futures: margin = notional / leverage; cap margin at 5% of equity
        notional  = qty * fill_price
        margin    = notional / cfg.leverage if cfg.futures else notional
        max_margin = equity * 0.05
        if margin > max_margin:
            margin = max_margin
            qty = (margin * cfg.leverage if cfg.futures else margin) / fill_price

        commission = (qty * fill_price) * cfg.commission_rate
        total_cost = margin + commission

        if total_cost > self.cash or qty <= 0:
            return  # insufficient funds

        self.cash -= total_cost

        pos = LivePosition(
            symbol=sym,
            entry_bar=bar_i,
            entry_price=fill_price,
            quantity=qty,
            stop_loss=sl,
            take_profit=tp,
            cost_basis=total_cost,
            strategy=sig.strategy,
            direction=direction,
            leverage=cfg.leverage if cfg.futures else 1.0,
            trail_active=cfg.trailing_stop and direction == "LONG",
        )
        self.positions[sym] = pos
        self.last_trade_bar[sym] = bar_i

        bar = self.candles[sym][bar_i]
        dt  = _bar_dt(bar)
        rr  = round((abs(tp - fill_price)) / stop_dist, 2) if stop_dist > 0 else 0
        lev_tag = f"  {cfg.leverage:.0f}x" if cfg.futures else ""
        dir_color = GREEN if direction == "LONG" else RED
        dir_arrow = "▶ LONG " if direction == "LONG" else "▼ SHORT"

        print(
            f"  {dt}  {dir_color(BOLD(dir_arrow))}  {BOLD(sym):14s}"
            f"  price={dir_color(f'${fill_price:,.4f}')}"
            f"  qty={qty:.6f}{lev_tag}"
            f"  SL={RED(f'${sl:,.4f}')}"
            f"  TP={GREEN(f'${tp:,.4f}')}"
            f"  R:R={rr}"
            f"  [{sig.strategy}  conf={sig.confidence:.2f}]"
        )

    def _manage_position(self, sym: str, bar_i: int, price: float):
        pos = self.positions[sym]
        bar = self.candles[sym][bar_i]
        high = bar["high"]
        low  = bar["low"]
        slip = self.cfg.slippage_pct

        if pos.direction == "LONG":
            # Trailing stop (long only)
            if pos.trail_active and price > pos.peak_price:
                pos.peak_price = price
                new_sl = price * (1 - self.cfg.trail_pct)
                if new_sl > pos.stop_loss:
                    pos.stop_loss = new_sl

            # SL: candle low breaches stop
            if low <= pos.stop_loss:
                self._close_position(sym, bar_i, pos.stop_loss * (1 - slip), "STOP_LOSS")
                return
            # TP: candle high reaches target
            if high >= pos.take_profit:
                self._close_position(sym, bar_i, pos.take_profit * (1 - slip), "TAKE_PROFIT")
                return
            # Exit on SELL signal
            window = self.candles[sym][: bar_i + 1]
            if self.strategy.generate(sym, window).signal == Signal.SELL:
                self._close_position(sym, bar_i, price * (1 - slip), "SIGNAL")

        else:  # SHORT
            # SL: candle high breaches stop (above entry)
            if high >= pos.stop_loss:
                self._close_position(sym, bar_i, pos.stop_loss * (1 + slip), "STOP_LOSS")
                return
            # TP: candle low reaches target (below entry)
            if low <= pos.take_profit:
                self._close_position(sym, bar_i, pos.take_profit * (1 + slip), "TAKE_PROFIT")
                return
            # Exit on BUY signal (cover short)
            window = self.candles[sym][: bar_i + 1]
            if self.strategy.generate(sym, window).signal == Signal.BUY:
                self._close_position(sym, bar_i, price * (1 + slip), "SIGNAL")

    def _close_position(self, sym: str, bar_i: int, exit_price: float, reason: str):
        if sym not in self.positions:
            return
        pos = self.positions.pop(sym)
        self.last_trade_bar[sym] = bar_i

        notional   = exit_price * pos.quantity
        commission = notional * self.cfg.commission_rate

        if pos.direction == "LONG":
            gross_pnl = (exit_price - pos.entry_price) * pos.quantity * pos.leverage
        else:  # SHORT: profit when price falls
            gross_pnl = (pos.entry_price - exit_price) * pos.quantity * pos.leverage

        entry_comm = pos.entry_price * pos.quantity * self.cfg.commission_rate
        net_pnl    = gross_pnl - commission - entry_comm
        pnl_pct    = gross_pnl / pos.cost_basis if pos.cost_basis else 0.0

        # Return margin + net P&L
        self.cash += pos.cost_basis + net_pnl

        trade = ClosedTrade(
            symbol=sym,
            entry_bar=pos.entry_bar,
            exit_bar=bar_i,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            quantity=pos.quantity,
            gross_pnl=round(gross_pnl, 4),
            commission=round(commission * 2, 4),
            net_pnl=round(net_pnl, 4),
            pnl_pct=round(pnl_pct, 6),
            exit_reason=reason,
            strategy=pos.strategy,
            duration_bars=bar_i - pos.entry_bar,
        )
        self.closed_trades.append(trade)

        bar = self.candles[sym][bar_i]
        dt  = _bar_dt(bar)
        sign = "+" if net_pnl >= 0 else ""

        reason_icons = {
            "STOP_LOSS":   RED("✗ STOP  "),
            "TAKE_PROFIT": GREEN("✓ TP    "),
            "SIGNAL":      YELLOW("◆ SIGNAL"),
            "SESSION_END": DIM("⏹ END   "),
        }
        icon = reason_icons.get(reason, reason)
        pnl_str = GREEN(f"{sign}${net_pnl:,.2f} ({sign}{pnl_pct:.2%})") \
                  if net_pnl >= 0 else RED(f"{sign}${net_pnl:,.2f} ({sign}{pnl_pct:.2%})")

        print(
            f"  {dt}  {icon}  {BOLD(sym):14s}"
            f"  exit={f'${exit_price:,.4f}':>14s}"
            f"  pnl={pnl_str}"
            f"  bars={trade.duration_bars}"
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _equity(self, prices: Dict[str, float]) -> float:
        total = self.cash
        for sym, pos in self.positions.items():
            price = prices.get(sym, pos.entry_price)
            total += price * pos.quantity
        return total

    # ── Reports ───────────────────────────────────────────────────────────────

    def _header(self):
        cfg = self.cfg
        hours = cfg.total_bars * INTERVAL_HOURS.get(cfg.interval, 1)
        print()
        print(BOLD("═" * 72))
        print(BOLD(f"  🧊 frost-trader  |  PAPER TRADING SESSION"))
        print(f"  Symbols  : {', '.join(cfg.symbols)}")
        print(f"  Interval : {cfg.interval}  ×  {cfg.total_bars} bars  "
              f"({hours:.0f}h / {hours/24:.1f}d)")
        print(f"  Balance  : ${cfg.initial_balance:,.2f}   "
              f"Risk/trade: {cfg.risk_per_trade:.1%}   "
              f"Max pos: {cfg.max_positions}")
        strategy_name = f"RegimeFiltered[ADX≥{cfg.adx_threshold}]" if cfg.use_regime else "MultiStrategy"
        mode_tag = f"FUTURES {cfg.leverage:.0f}x" if cfg.futures else "SPOT"
        print(f"  Mode     : {mode_tag}")
        print(f"  Strategy : {strategy_name}  "
              f"(buy≥{cfg.buy_threshold}  sell≥{cfg.sell_threshold})")
        print(f"  SL/TP    : ATR×{cfg.atr_stop_mult} / ATR×{cfg.atr_stop_mult * cfg.tp_mult}  "
              f"{'| Trailing ' + str(cfg.trail_pct*100)+'%' if cfg.trailing_stop else ''}")
        print(BOLD("─" * 72))
        print(f"  {'Timestamp':19s}  {'Action':10s}  {'Symbol':12s}  Details")
        print(BOLD("─" * 72))

    def _final_report(self, prices: Dict[str, float]):
        trades = self.closed_trades
        equity = self._equity(prices)
        initial = self.cfg.initial_balance

        winners   = [t for t in trades if t.net_pnl > 0]
        losers    = [t for t in trades if t.net_pnl <= 0]
        total_pnl = sum(t.net_pnl for t in trades)
        win_rate  = len(winners) / len(trades) if trades else 0

        avg_win  = sum(t.net_pnl for t in winners) / len(winners) if winners else 0
        avg_loss = sum(t.net_pnl for t in losers)  / len(losers)  if losers  else 0
        pf       = sum(t.net_pnl for t in winners) / abs(sum(t.net_pnl for t in losers)) \
                   if losers else float("inf")

        # Max drawdown from equity curve
        peak = self.equity_curve[0]
        max_dd = 0.0
        for eq in self.equity_curve:
            if eq > peak:
                peak = eq
            if peak > 0:
                dd = (peak - eq) / peak
                max_dd = max(max_dd, dd)

        # Sharpe (trade-level)
        if len(trades) >= 2:
            pnls  = [t.net_pnl for t in trades]
            mean  = sum(pnls) / len(pnls)
            std   = math.sqrt(sum((p - mean)**2 for p in pnls) / (len(pnls)-1))
            sharpe = (mean / std) * math.sqrt(252) if std > 0 else 0
        else:
            sharpe = 0.0

        total_ret = (equity - initial) / initial

        print()
        print(BOLD("═" * 72))
        print(BOLD("  📋  SESSION REPORT"))
        print(BOLD("─" * 72))

        # ── Trade log ─────────────────────────────────────────────────────────
        if trades:
            print(f"\n  {'#':>3}  {'Symbol':10}  {'Entry':>10}  {'Exit':>10}"
                  f"  {'PnL':>10}  {'PnL%':>7}  {'Bars':>5}  Reason")
            print(f"  {'─'*3}  {'─'*10}  {'─'*10}  {'─'*10}"
                  f"  {'─'*10}  {'─'*7}  {'─'*5}  {'─'*12}")
            for i, t in enumerate(trades, 1):
                sign = "+" if t.net_pnl >= 0 else ""
                pnl_s  = f"{sign}${t.net_pnl:,.2f}"
                pct_s  = f"{sign}{t.pnl_pct:.2%}"
                row = (f"  {i:>3}  {t.symbol:10}  ${t.entry_price:>9,.4f}  "
                       f"${t.exit_price:>9,.4f}  {pnl_s:>10}  {pct_s:>7}  "
                       f"{t.duration_bars:>5}  {t.exit_reason}")
                print(GREEN(row) if t.net_pnl > 0 else (RED(row) if t.net_pnl < 0 else row))

        # ── By-symbol summary ─────────────────────────────────────────────────
        print(f"\n  {'Symbol':10}  {'Trades':>6}  {'Win%':>6}  {'PnL':>10}  {'Avg W':>8}  {'Avg L':>8}")
        print(f"  {'─'*10}  {'─'*6}  {'─'*6}  {'─'*10}  {'─'*8}  {'─'*8}")
        sym_trades: Dict[str, List[ClosedTrade]] = {}
        for t in trades:
            sym_trades.setdefault(t.symbol, []).append(t)
        for sym, ts in sorted(sym_trades.items()):
            wins_ = [t.net_pnl for t in ts if t.net_pnl > 0]
            loss_ = [t.net_pnl for t in ts if t.net_pnl <= 0]
            wr_   = len(wins_) / len(ts)
            pnl_  = sum(t.net_pnl for t in ts)
            aw_   = sum(wins_) / len(wins_) if wins_ else 0
            al_   = sum(loss_) / len(loss_) if loss_ else 0
            sign  = "+" if pnl_ >= 0 else ""
            print(f"  {sym:10}  {len(ts):>6}  {wr_:>6.1%}  {sign}${pnl_:>8,.2f}  "
                  f"+${aw_:>6,.2f}  -${abs(al_):>6,.2f}")

        # ── Performance metrics ───────────────────────────────────────────────
        sign = "+" if total_ret >= 0 else ""
        print()
        print(BOLD("  Performance Metrics"))
        print(f"  {'─'*40}")

        def _metric(label, value):
            print(f"  {label:28s}: {value}")

        _metric("Initial balance",   f"${initial:>12,.2f}")
        _metric("Final equity",
                GREEN(f"${equity:>12,.2f}") if equity >= initial else RED(f"${equity:>12,.2f}"))
        _metric("Total return",
                GREEN(f"{sign}{total_ret:.2%}") if total_ret >= 0 else RED(f"{sign}{total_ret:.2%}"))
        _metric("Total P&L",
                GREEN(f"{sign}${total_pnl:,.2f}") if total_pnl >= 0 else RED(f"{sign}${total_pnl:,.2f}"))
        _metric("Total trades",        str(len(trades)))
        _metric("Winning trades",      GREEN(str(len(winners))))
        _metric("Losing trades",       RED(str(len(losers))))
        _metric("Win rate",
                (GREEN if win_rate >= 0.5 else RED)(f"{win_rate:.2%}"))
        _metric("Avg win",             GREEN(f"+${avg_win:,.2f}"))
        _metric("Avg loss",            RED(f"-${abs(avg_loss):,.2f}"))
        _metric("Win/Loss ratio",
                (GREEN if avg_win >= abs(avg_loss) else YELLOW)(
                    f"{abs(avg_win/avg_loss):.2f}x" if avg_loss else "∞"))
        _metric("Profit factor",
                (GREEN if pf >= 1.5 else (YELLOW if pf >= 1 else RED))(
                    f"{pf:.3f}" if pf != float("inf") else "∞"))
        _metric("Max drawdown",
                (RED if max_dd > 0.1 else YELLOW if max_dd > 0.05 else GREEN)(
                    f"{max_dd:.2%}"))
        _metric("Sharpe ratio",
                (GREEN if sharpe > 1 else YELLOW if sharpe > 0 else RED)(f"{sharpe:.3f}"))
        _metric("Remaining cash",      f"${self.cash:>12,.2f}")

        # ── Exit reason breakdown ─────────────────────────────────────────────
        reasons: Dict[str, int] = {}
        for t in trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        print(f"\n  Exit breakdown: {reasons}")
        print()
        print(BOLD("═" * 72))
        print()

        # ── Persist session to disk ───────────────────────────────────────────
        if self.cfg.save:
            self._save_session(trades, equity, total_pnl, total_ret,
                               win_rate, avg_win, avg_loss, pf,
                               max_dd, sharpe, reasons)

    def _save_session(
        self,
        trades: List[ClosedTrade],
        equity: float,
        total_pnl: float,
        total_ret: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        pf: float,
        max_dd: float,
        sharpe: float,
        reasons: Dict[str, int],
    ):
        cfg = self.cfg
        now = datetime.now(tz=timezone.utc)
        sym_slug = "_".join(cfg.symbols[:3])
        session_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{sym_slug}_{cfg.interval}"

        by_symbol: Dict[str, Dict] = {}
        for sym in cfg.symbols:
            ts = [t for t in trades if t.symbol == sym]
            wins = [t for t in ts if t.net_pnl > 0]
            by_symbol[sym] = {
                "trades": len(ts),
                "win_rate": round(len(wins) / len(ts), 4) if ts else 0,
                "total_pnl": round(sum(t.net_pnl for t in ts), 4),
                "avg_win":  round(sum(t.net_pnl for t in wins) / len(wins), 4) if wins else 0,
                "avg_loss": round(sum(t.net_pnl for t in ts if t.net_pnl <= 0) /
                                  max(1, len([t for t in ts if t.net_pnl <= 0])), 4),
            }

        doc = {
            "session_id":   session_id,
            "run_at":       now.isoformat(),
            "config": {
                "symbols":        cfg.symbols,
                "interval":       cfg.interval,
                "total_bars":     cfg.total_bars,
                "initial_balance": cfg.initial_balance,
                "risk_per_trade": cfg.risk_per_trade,
                "max_positions":  cfg.max_positions,
                "buy_threshold":  cfg.buy_threshold,
                "sell_threshold": cfg.sell_threshold,
                "trailing_stop":  cfg.trailing_stop,
                "trail_pct":      cfg.trail_pct,
                "atr_stop_mult":  cfg.atr_stop_mult,
                "tp_mult":        cfg.tp_mult,
                "seed":           cfg.seed,
                "use_regime":     cfg.use_regime,
                "adx_threshold":  cfg.adx_threshold,
            },
            "summary": {
                "total_trades":    len(trades),
                "winning_trades":  sum(1 for t in trades if t.net_pnl > 0),
                "losing_trades":   sum(1 for t in trades if t.net_pnl <= 0),
                "win_rate":        round(win_rate, 4),
                "total_pnl":       round(total_pnl, 4),
                "total_return":    round(total_ret, 6),
                "final_equity":    round(equity, 4),
                "initial_balance": cfg.initial_balance,
                "avg_win":         round(avg_win, 4),
                "avg_loss":        round(avg_loss, 4),
                "profit_factor":   round(pf, 4) if pf != float("inf") else None,
                "max_drawdown":    round(max_dd, 6),
                "sharpe_ratio":    round(sharpe, 4),
            },
            "by_symbol":     by_symbol,
            "exit_breakdown": reasons,
            "trades": [
                {
                    "symbol":       t.symbol,
                    "entry_bar":    t.entry_bar,
                    "exit_bar":     t.exit_bar,
                    "entry_price":  t.entry_price,
                    "exit_price":   t.exit_price,
                    "quantity":     t.quantity,
                    "net_pnl":      t.net_pnl,
                    "pnl_pct":      t.pnl_pct,
                    "commission":   t.commission,
                    "exit_reason":  t.exit_reason,
                    "strategy":     t.strategy,
                    "duration_bars": t.duration_bars,
                }
                for t in trades
            ],
            "equity_curve": self.equity_curve[-100:],
        }

        sessions_dir = Path(os.path.expanduser("~/.frost-trader/sessions"))
        sessions_dir.mkdir(parents=True, exist_ok=True)
        out_path = sessions_dir / f"{session_id}.json"
        out_path.write_text(json.dumps(doc, indent=2))
        print(f"  💾 Session saved → {out_path}\n")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _bar_dt(bar: Dict) -> str:
    return datetime.fromtimestamp(
        bar["open_time"] / 1000, tz=timezone.utc
    ).strftime("%Y-%m-%d %H:%M")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="paper_trading_run",
        description="frost-trader — offline paper trading simulator",
    )
    parser.add_argument("--symbols",  nargs="+", default=["BTCUSDT","ETHUSDT","SOLUSDT"])
    parser.add_argument("--interval", default="1h",
                        choices=list(INTERVAL_HOURS.keys()))
    parser.add_argument("--bars",     type=int,   default=400)
    parser.add_argument("--balance",  type=float, default=10_000.0)
    parser.add_argument("--risk",     type=float, default=0.01)
    parser.add_argument("--max-pos",  type=int,   default=3)
    parser.add_argument("--buy-thr",  type=float, default=0.28)
    parser.add_argument("--sell-thr", type=float, default=0.28)
    parser.add_argument("--atr-mult",  type=float, default=2.5,
                        help="ATR stop-loss multiplier (default 2.5)")
    parser.add_argument("--no-trail", action="store_true")
    parser.add_argument("--speed",    type=float, default=0.0,
                        help="Seconds between bars (0=instant)")
    parser.add_argument("--seed",     type=int,   default=20260403)
    parser.add_argument("--no-save",  action="store_true",
                        help="Do not persist session JSON to disk")
    parser.add_argument("--regime",   action="store_true",
                        help="Enable ADX regime filter (block ranging/downtrend entries)")
    parser.add_argument("--adx-thr",  type=float, default=18.0,
                        help="ADX threshold for trend detection (default 18.0)")
    parser.add_argument("--futures",  action="store_true",
                        help="Futures mode: allow SHORT positions on SELL signals")
    parser.add_argument("--leverage", type=float, default=5.0,
                        help="Leverage multiplier for futures mode (default 5x)")
    args = parser.parse_args()

    cfg = ExecConfig(
        symbols=args.symbols,
        interval=args.interval,
        total_bars=args.bars,
        initial_balance=args.balance,
        risk_per_trade=args.risk,
        max_positions=args.max_pos,
        buy_threshold=args.buy_thr,
        sell_threshold=args.sell_thr,
        atr_stop_mult=args.atr_mult,
        trailing_stop=not args.no_trail,
        speed=args.speed,
        seed=args.seed,
        save=not args.no_save,
        use_regime=args.regime,
        adx_threshold=args.adx_thr,
        futures=args.futures,
        leverage=args.leverage,
    )

    engine = PaperTradingEngine(cfg)
    engine.run()


if __name__ == "__main__":
    main()
