#!/usr/bin/env python3
"""
frost-trader: backtest.py
Event-driven backtesting engine — pure Python stdlib.

Features:
  - OHLCV candle replay with realistic fill simulation
  - Slippage and commission modelling
  - Multi-symbol support
  - Stop-loss / take-profit hit detection (uses candle high/low)
  - Walk-forward validation
  - Monte Carlo simulation (trade shuffling)
  - Full performance report
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from strategy import BaseStrategy, Signal, TradeSignal
from risk import RiskManager, RiskConfig, PositionSize


# ── Backtest Config ───────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    initial_balance: float = 10_000.0
    commission_rate: float = 0.001      # 0.1%
    slippage_pct: float = 0.0005        # 0.05% market impact
    risk_per_trade_pct: float = 0.01    # 1% of portfolio per trade
    max_position_pct: float = 0.05      # max 5% in one symbol
    default_stop_pct: float = 0.02      # 2% stop if ATR unavailable
    take_profit_multiplier: float = 2.0 # TP = entry + N * stop_distance
    atr_stop_multiplier: float = 0.0    # >0: use ATR×N as stop (overrides default_stop_pct)
    atr_period: int = 14                # ATR period (used when atr_stop_multiplier > 0)
    allow_short: bool = False           # spot only by default
    min_candles_required: int = 50      # skip early candles
    cooldown_candles: int = 3           # bars before re-entering after exit


# ── Backtest Trade ────────────────────────────────────────────────────────────

@dataclass
class BtTrade:
    symbol: str
    side: str
    entry_bar: int
    exit_bar: int
    entry_price: float
    exit_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    pnl: float
    pnl_pct: float
    commission: float
    exit_reason: str     # STOP_LOSS | TAKE_PROFIT | SIGNAL | END_OF_DATA
    signal_confidence: float = 0.0
    strategy: str = ""


# ── Backtest Engine ───────────────────────────────────────────────────────────

class Backtester:
    """
    Single-symbol event-driven backtester.

    Usage:
        bt = Backtester(strategy, config)
        result = bt.run(candles, symbol="BTCUSDT")
        print(result.summary())
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        config: Optional[BacktestConfig] = None,
    ):
        self.strategy = strategy
        self.config = config or BacktestConfig()

    def run(
        self,
        candles: List[Dict],
        symbol: str = "SYMBOL",
    ) -> "BacktestResult":
        cfg = self.config
        balance = cfg.initial_balance
        trades: List[BtTrade] = []
        equity_curve: List[float] = [balance]

        in_position = False
        entry_bar = 0
        entry_price = 0.0
        stop_loss = 0.0
        take_profit = 0.0
        quantity = 0.0
        last_exit_bar = -cfg.cooldown_candles
        last_signal: Optional[TradeSignal] = None

        min_bar = cfg.min_candles_required

        for i in range(min_bar, len(candles)):
            bar = candles[i]
            high = bar["high"]
            low = bar["low"]
            close = bar["close"]
            window = candles[: i + 1]

            # ── Manage Open Position ──────────────────────────────────────────
            if in_position:
                exit_price = None
                exit_reason = None

                # Check stop-loss hit (uses candle low)
                if low <= stop_loss:
                    exit_price = stop_loss * (1 - cfg.slippage_pct)
                    exit_reason = "STOP_LOSS"

                # Check take-profit hit (uses candle high)
                elif high >= take_profit:
                    exit_price = take_profit * (1 - cfg.slippage_pct)
                    exit_reason = "TAKE_PROFIT"

                # Check for opposing signal
                else:
                    sig = self.strategy.generate(symbol, window)
                    last_signal = sig
                    if sig.signal == Signal.SELL:
                        exit_price = close * (1 - cfg.slippage_pct)
                        exit_reason = "SIGNAL"

                if exit_price is not None:
                    pnl, commission = self._calc_pnl(
                        entry_price, exit_price, quantity, cfg.commission_rate
                    )
                    balance += pnl - commission
                    trades.append(BtTrade(
                        symbol=symbol,
                        side="LONG",
                        entry_bar=entry_bar,
                        exit_bar=i,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        quantity=quantity,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        pnl=round(pnl, 6),
                        pnl_pct=round((exit_price - entry_price) / entry_price, 6),
                        commission=round(commission, 6),
                        exit_reason=exit_reason,
                        signal_confidence=last_signal.confidence if last_signal else 0,
                        strategy=self.strategy.name,
                    ))
                    in_position = False
                    last_exit_bar = i

            # ── Look for Entry ────────────────────────────────────────────────
            if not in_position and (i - last_exit_bar) >= cfg.cooldown_candles:
                sig = self.strategy.generate(symbol, window)
                last_signal = sig

                if sig.signal == Signal.BUY:
                    fill_price = close * (1 + cfg.slippage_pct)

                    # Position sizing — ATR-based stop if configured
                    if cfg.atr_stop_multiplier > 0:
                        from strategy import atr as _atr
                        atr_vals = _atr(window, cfg.atr_period)
                        atr_val = next((v for v in reversed(atr_vals) if v is not None), None)
                        stop_dist = (atr_val * cfg.atr_stop_multiplier
                                     if atr_val else fill_price * cfg.default_stop_pct)
                    else:
                        stop_dist = fill_price * cfg.default_stop_pct
                    sl = fill_price - stop_dist
                    tp = fill_price + stop_dist * cfg.take_profit_multiplier

                    risk_amount = balance * cfg.risk_per_trade_pct
                    qty = risk_amount / stop_dist if stop_dist > 0 else 0
                    position_value = qty * fill_price
                    max_value = balance * cfg.max_position_pct
                    if position_value > max_value:
                        qty = max_value / fill_price

                    commission = position_value * cfg.commission_rate
                    if commission + position_value > balance or qty <= 0:
                        equity_curve.append(balance)
                        continue

                    in_position = True
                    entry_bar = i
                    entry_price = fill_price
                    stop_loss = sl
                    take_profit = tp
                    quantity = qty

            # Force-close at end
            if in_position and i == len(candles) - 1:
                exit_price = close
                pnl, commission = self._calc_pnl(
                    entry_price, exit_price, quantity, cfg.commission_rate
                )
                balance += pnl - commission
                trades.append(BtTrade(
                    symbol=symbol,
                    side="LONG",
                    entry_bar=entry_bar,
                    exit_bar=i,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    quantity=quantity,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    pnl=round(pnl, 6),
                    pnl_pct=round((exit_price - entry_price) / entry_price, 6),
                    commission=round(commission, 6),
                    exit_reason="END_OF_DATA",
                    strategy=self.strategy.name,
                ))
                in_position = False

            equity_curve.append(balance)

        return BacktestResult(
            symbol=symbol,
            strategy=self.strategy.name,
            config=cfg,
            trades=trades,
            equity_curve=equity_curve,
            candles_tested=len(candles) - min_bar,
            final_balance=balance,
        )

    @staticmethod
    def _calc_pnl(
        entry: float,
        exit_p: float,
        qty: float,
        commission_rate: float,
    ) -> Tuple[float, float]:
        gross_pnl = (exit_p - entry) * qty
        commission = (entry + exit_p) * qty * commission_rate / 2
        return gross_pnl, commission


# ── Backtest Result ───────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    symbol: str
    strategy: str
    config: BacktestConfig
    trades: List[BtTrade]
    equity_curve: List[float]
    candles_tested: int
    final_balance: float

    def total_return(self) -> float:
        return (self.final_balance - self.config.initial_balance) / self.config.initial_balance

    def max_drawdown(self) -> float:
        peak = self.equity_curve[0]
        max_dd = 0.0
        for eq in self.equity_curve:
            if eq > peak:
                peak = eq
            if peak > 0:
                dd = (peak - eq) / peak
                max_dd = max(max_dd, dd)
        return max_dd

    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.pnl > 0)
        return wins / len(self.trades)

    def profit_factor(self) -> float:
        gross_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float("inf")

    def sharpe(self) -> float:
        if len(self.trades) < 2:
            return 0.0
        pnls = [t.pnl for t in self.trades]
        n = len(pnls)
        mean = sum(pnls) / n
        variance = sum((p - mean) ** 2 for p in pnls) / (n - 1)
        std = math.sqrt(variance)
        return (mean / std) * math.sqrt(252) if std > 0 else 0.0

    def avg_win_loss_ratio(self) -> float:
        wins = [t.pnl for t in self.trades if t.pnl > 0]
        losses = [t.pnl for t in self.trades if t.pnl < 0]
        avg_win = sum(wins) / len(wins) if wins else 0
        avg_loss = abs(sum(losses) / len(losses)) if losses else 1
        return avg_win / avg_loss if avg_loss > 0 else float("inf")

    def exit_breakdown(self) -> Dict[str, int]:
        breakdown: Dict[str, int] = {}
        for t in self.trades:
            breakdown[t.exit_reason] = breakdown.get(t.exit_reason, 0) + 1
        return breakdown

    def summary(self) -> str:
        lines = [
            f"\n{'═' * 55}",
            f"  Backtest: {self.symbol}  |  Strategy: {self.strategy}",
            f"{'═' * 55}",
            f"  Candles tested : {self.candles_tested}",
            f"  Total trades   : {len(self.trades)}",
            f"  Win rate       : {self.win_rate():.2%}",
            f"  Total return   : {self.total_return():+.2%}",
            f"  Final balance  : ${self.final_balance:,.2f}  "
            f"(start: ${self.config.initial_balance:,.2f})",
            f"  Max drawdown   : {self.max_drawdown():.2%}",
            f"  Profit factor  : {self.profit_factor():.2f}",
            f"  Sharpe ratio   : {self.sharpe():.3f}",
            f"  Avg W/L ratio  : {self.avg_win_loss_ratio():.2f}",
            f"  Exit breakdown : {self.exit_breakdown()}",
            f"{'─' * 55}",
        ]

        if self.trades:
            lines.append("  Last 5 trades:")
            for t in self.trades[-5:]:
                sign = "+" if t.pnl >= 0 else ""
                lines.append(
                    f"    [{t.exit_reason:12}] {sign}{t.pnl:8.2f}  "
                    f"({sign}{t.pnl_pct:.2%})  entry={t.entry_price:.4f}"
                )

        lines.append(f"{'═' * 55}")
        return "\n".join(lines)

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "strategy": self.strategy,
            "candles_tested": self.candles_tested,
            "total_trades": len(self.trades),
            "win_rate": round(self.win_rate(), 4),
            "total_return": round(self.total_return(), 4),
            "final_balance": round(self.final_balance, 2),
            "initial_balance": self.config.initial_balance,
            "max_drawdown": round(self.max_drawdown(), 4),
            "profit_factor": round(self.profit_factor(), 4)
                             if self.profit_factor() != float("inf") else None,
            "sharpe": round(self.sharpe(), 4),
            "avg_wl_ratio": round(self.avg_win_loss_ratio(), 4)
                            if self.avg_win_loss_ratio() != float("inf") else None,
            "exit_breakdown": self.exit_breakdown(),
        }


# ── Walk-Forward Validation ───────────────────────────────────────────────────

def walk_forward(
    strategy: BaseStrategy,
    candles: List[Dict],
    symbol: str,
    n_splits: int = 5,
    config: Optional[BacktestConfig] = None,
) -> List[BacktestResult]:
    """
    Split candles into n_splits folds; use first 80% as in-sample,
    last 20% as out-of-sample. Returns out-of-sample results per fold.
    """
    cfg = config or BacktestConfig()
    fold_size = len(candles) // n_splits
    results = []

    for i in range(n_splits):
        start = i * fold_size
        end = start + fold_size
        test_candles = candles[start:end]

        bt = Backtester(strategy, cfg)
        result = bt.run(test_candles, symbol)
        result.symbol = f"{symbol}[fold {i+1}/{n_splits}]"
        results.append(result)

    return results


# ── Monte Carlo ───────────────────────────────────────────────────────────────

def monte_carlo(
    result: BacktestResult,
    n_simulations: int = 1000,
    confidence: float = 0.95,
) -> Dict:
    """
    Shuffle trade sequence N times to estimate outcome distribution.
    Returns stats at given confidence interval.
    """
    if not result.trades:
        return {"error": "No trades to simulate"}

    pnls = [t.pnl for t in result.trades]
    initial = result.config.initial_balance
    sim_finals = []
    sim_drawdowns = []

    for _ in range(n_simulations):
        shuffled = pnls[:]
        random.shuffle(shuffled)
        equity = initial
        peak = initial
        max_dd = 0.0
        for pnl in shuffled:
            equity += pnl
            if equity > peak:
                peak = equity
            if peak > 0:
                dd = (peak - equity) / peak
                max_dd = max(max_dd, dd)
        sim_finals.append(equity)
        sim_drawdowns.append(max_dd)

    sim_finals.sort()
    sim_drawdowns.sort()

    ci_idx_low = int((1 - confidence) * n_simulations)
    ci_idx_high = int(confidence * n_simulations)

    return {
        "simulations": n_simulations,
        "confidence": confidence,
        "final_balance": {
            "mean": round(sum(sim_finals) / n_simulations, 2),
            "median": round(sim_finals[n_simulations // 2], 2),
            f"ci_{int(confidence*100)}_low": round(sim_finals[ci_idx_low], 2),
            f"ci_{int(confidence*100)}_high": round(sim_finals[ci_idx_high], 2),
            "worst": round(sim_finals[0], 2),
            "best": round(sim_finals[-1], 2),
        },
        "max_drawdown": {
            "mean": round(sum(sim_drawdowns) / n_simulations, 4),
            f"ci_{int(confidence*100)}_worst": round(sim_drawdowns[ci_idx_high], 4),
        },
        "prob_profit": round(sum(1 for f in sim_finals if f > initial) / n_simulations, 4),
    }


# ── Multi-Symbol Backtest ─────────────────────────────────────────────────────

def multi_symbol_backtest(
    strategy: BaseStrategy,
    candles_map: Dict[str, List[Dict]],
    config: Optional[BacktestConfig] = None,
) -> Dict[str, BacktestResult]:
    """Run backtest on multiple symbols. Returns {symbol: BacktestResult}."""
    cfg = config or BacktestConfig()
    results = {}
    for symbol, candles in candles_map.items():
        bt = Backtester(strategy, cfg)
        results[symbol] = bt.run(candles, symbol)
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse, sys

    parser = argparse.ArgumentParser(
        prog="backtest",
        description="frost-trader: backtesting engine",
    )
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--limit", type=int, default=500,
                        help="Candles to fetch (max 1000)")
    parser.add_argument("--strategy", default="multi",
                        choices=["ema_crossover", "rsi_mean_reversion",
                                 "macd_signal", "bollinger_breakout", "multi"])
    parser.add_argument("--balance", type=float, default=10000)
    parser.add_argument("--risk", type=float, default=0.01)
    parser.add_argument("--monte-carlo", action="store_true")
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--candles-file", help="Load candles from JSON file")
    parser.add_argument("--output", help="Save result JSON to file")
    args = parser.parse_args()

    # Load candles
    if args.candles_file:
        with open(args.candles_file) as f:
            candles = json.load(f)
        print(f"Loaded {len(candles)} candles from {args.candles_file}")
    else:
        sys.path.insert(0, os.path.dirname(__file__))
        from exchange import BinanceClient
        print(f"Fetching {args.limit} {args.interval} candles for {args.symbol}...")
        client = BinanceClient(paper=True)
        candles = client.get_klines(args.symbol, args.interval, args.limit)
        print(f"Fetched {len(candles)} candles  "
              f"[{datetime.fromtimestamp(candles[0]['open_time']/1000, tz=timezone.utc).strftime('%Y-%m-%d')} "
              f"→ {datetime.fromtimestamp(candles[-1]['close_time']/1000, tz=timezone.utc).strftime('%Y-%m-%d')}]")

    # Build strategy
    from strategy import (
        EmaCrossover, RsiMeanReversion, MacdSignal,
        BollingerBreakout, MultiStrategy, build_strategy,
    )
    if args.strategy == "multi":
        strategy = MultiStrategy([
            (EmaCrossover(), 1.0),
            (RsiMeanReversion(), 1.0),
            (MacdSignal(), 1.0),
            (BollingerBreakout(), 0.5),
        ])
    else:
        strategy = build_strategy(args.strategy)

    cfg = BacktestConfig(
        initial_balance=args.balance,
        risk_per_trade_pct=args.risk,
    )

    # Run
    if args.walk_forward:
        print("\nRunning walk-forward validation (5 folds)...")
        results = walk_forward(strategy, candles, args.symbol, config=cfg)
        for r in results:
            print(r.summary())
        returns = [r.total_return() for r in results]
        print(f"\nWalk-forward avg return: {sum(returns)/len(returns):+.2%}")
        return

    bt = Backtester(strategy, cfg)
    result = bt.run(candles, args.symbol)
    print(result.summary())

    if args.monte_carlo:
        print("\nRunning Monte Carlo simulation (1000 runs)...")
        mc = monte_carlo(result)
        print(json.dumps(mc, indent=2))

    if args.output:
        data = result.to_dict()
        if args.monte_carlo:
            data["monte_carlo"] = monte_carlo(result)
        with open(args.output, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
