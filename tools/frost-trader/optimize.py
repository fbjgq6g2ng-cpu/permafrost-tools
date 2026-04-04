#!/usr/bin/env python3
"""
frost-trader: optimize.py
Parameter grid search + before/after comparison.

Runs Session B conditions (4h, seed=77) under:
  1. BASELINE  — original params (buy_thr=0.25, no regime filter)
  2. OPTIMIZED — tuned params (buy_thr=0.42, ATR×2.0, regime filter ADX≥25)

Also sweeps a small grid of buy_threshold × atr_stop_mult combinations
and prints a ranked results table.

Usage:
    python3 optimize.py                    # full grid search + comparison
    python3 optimize.py --quick            # only before/after, no grid
    python3 optimize.py --interval 1h      # change timeframe
    python3 optimize.py --seed 42          # different market seed
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from market_analysis import generate_candles, INTERVAL_HOURS
from strategy import (
    Signal,
    EmaCrossover, RsiMeanReversion, MacdSignal, BollingerBreakout,
    MultiStrategy, RegimeFilteredStrategy,
)
from backtest import Backtester, BacktestConfig, BacktestResult


# ── ANSI ─────────────────────────────────────────────────────────────────────

def _c(t, code): return f"\033[{code}m{t}\033[0m"
G = lambda t: _c(t, "32")
R = lambda t: _c(t, "31")
Y = lambda t: _c(t, "33")
B = lambda t: _c(t, "1")
D = lambda t: _c(t, "2")

def _pct(v):  return G(f"{v:+.2%}") if v >= 0 else R(f"{v:+.2%}")
def _pf(v):   return (G if v >= 1.5 else (Y if v >= 1.0 else R))(f"{v:.3f}" if v != float("inf") else "∞")
def _wr(v):   return (G if v >= 0.5 else (Y if v >= 0.4 else R))(f"{v:.1%}")
def _dd(v):   return (G if v < 0.05 else (Y if v < 0.10 else R))(f"{v:.2%}")
def _sr(v):   return (G if v > 1 else (Y if v >= 0 else R))(f"{v:.3f}")


# ── Strategy Builders ─────────────────────────────────────────────────────────

def _base_multi(buy_thr: float = 0.25, sell_thr: float = 0.25) -> MultiStrategy:
    return MultiStrategy([
        (EmaCrossover(fast=9, slow=21, trend_period=50), 1.0),
        (RsiMeanReversion(oversold=32, overbought=68, trend_period=50), 1.2),
        (MacdSignal(fast=12, slow=26, signal_period=9), 1.0),
        (BollingerBreakout(period=20, std_dev=2.0, rsi_period=14), 0.6),
    ], buy_threshold=buy_thr, sell_threshold=sell_thr)


def _regime_multi(
    buy_thr: float = 0.42,
    sell_thr: float = 0.42,
    adx_threshold: float = 25.0,
) -> RegimeFilteredStrategy:
    base = _base_multi(buy_thr, sell_thr)
    return RegimeFilteredStrategy(
        base,
        adx_period=14,
        adx_trend_threshold=adx_threshold,
        ema_trend_period=50,
        block_ranging=True,
        block_downtrend_buys=True,
        confidence_boost_trending=0.08,
    )


# ── Single Run ────────────────────────────────────────────────────────────────

def _run_one(
    candles: List[Dict],
    symbol: str,
    strategy,
    atr_stop_mult: float = 1.5,
    tp_mult: float = 2.0,
    risk: float = 0.015,
    balance: float = 10_000.0,
) -> BacktestResult:
    cfg = BacktestConfig(
        initial_balance=balance,
        risk_per_trade_pct=risk,
        commission_rate=0.001,
        slippage_pct=0.0003,
        atr_stop_multiplier=atr_stop_mult,
        take_profit_multiplier=tp_mult,
        min_candles_required=60,
        cooldown_candles=3,
    )
    bt = Backtester(strategy, cfg)
    return bt.run(candles, symbol)


# ── Before / After Comparison ─────────────────────────────────────────────────

def compare_before_after(
    symbols: List[str],
    interval: str,
    bars: int,
    seed: int,
    risk: float = 0.015,
    balance: float = 10_000.0,
):
    print()
    print(B("═" * 72))
    print(B("  🔬 策略優化：BEFORE vs AFTER"))
    print(f"  幣種: {', '.join(symbols)}  |  {interval} × {bars}根  |  seed={seed}")
    print(B("─" * 72))
    print(f"  {'':25s} {'筆數':>5} {'勝率':>7} {'報酬':>9} {'損益':>10} {'回撤':>7} {'Sharpe':>7} {'PF':>7}")
    print(f"  {'─'*25} {'─'*5} {'─'*7} {'─'*9} {'─'*10} {'─'*7} {'─'*7} {'─'*7}")

    total_before = {"trades": 0, "pnl": 0.0}
    total_after  = {"trades": 0, "pnl": 0.0}

    for sym_short in symbols:
        sym = sym_short.upper().replace("USDT", "")
        full = sym + "USDT"
        candles = generate_candles(sym, interval, bars, seed=seed)

        # BEFORE: original params (matches paper_trading_run Session B)
        strat_before = _base_multi(buy_thr=0.25, sell_thr=0.25)
        r_before = _run_one(candles, full, strat_before,
                            atr_stop_mult=1.5, risk=risk, balance=balance)

        # AFTER: regime filter + tuned params (ADX≥20, wider stop, higher threshold)
        strat_after = _regime_multi(buy_thr=0.40, sell_thr=0.40, adx_threshold=20.0)
        r_after = _run_one(candles, full, strat_after,
                           atr_stop_mult=2.0, risk=risk, balance=balance)

        def _row(label, r):
            t  = r.to_dict()
            pf = r.profit_factor()
            return (f"  {label:25s} {t['total_trades']:>5}"
                    f" {_wr(r.win_rate())}"
                    f" {_pct(r.total_return())}"
                    f" {'+'if r.total_return()>=0 else ''}${r.final_balance-balance:>8,.2f}"
                    f" {_dd(r.max_drawdown())}"
                    f" {_sr(r.sharpe())}"
                    f" {_pf(pf)}")

        print(f"  {B(full)}")
        print(_row("  ├─ BEFORE (無過濾)", r_before))
        print(_row("  └─ AFTER  (ADX過濾)", r_after))

        delta_pnl  = (r_after.final_balance - balance) - (r_before.final_balance - balance)
        delta_sign = "+" if delta_pnl >= 0 else ""
        delta_col  = G if delta_pnl >= 0 else R
        print(f"     {'改善':25s} "
              f"{'Δ trades: '}{r_after.to_dict()['total_trades']-r_before.to_dict()['total_trades']:+d}  "
              f"Δ P&L: {delta_col(f'{delta_sign}${delta_pnl:,.2f}')}")

        total_before["trades"] += r_before.to_dict()["total_trades"]
        total_before["pnl"]    += r_before.final_balance - balance
        total_after["trades"]  += r_after.to_dict()["total_trades"]
        total_after["pnl"]     += r_after.final_balance - balance

    print(B("─" * 72))
    delta_total = total_after["pnl"] - total_before["pnl"]
    print(f"  合計BEFORE: {total_before['trades']}筆 / "
          f"P&L {'+'if total_before['pnl']>=0 else ''}${total_before['pnl']:,.2f}")
    after_pnl_str = f"${total_after['pnl']:,.2f}"
    after_pnl_col = G(after_pnl_str) if total_after['pnl'] >= 0 else R(after_pnl_str)
    print(f"  合計AFTER : {total_after['trades']}筆 / P&L {after_pnl_col}")
    net_sign = "+ " if delta_total >= 0 else ""
    net_col = G if delta_total >= 0 else R
    delta_trades = total_after['trades'] - total_before['trades']
    print(f"  {B('淨改善')}     : {net_col(f'{net_sign}${delta_total:,.2f}')}  交易次數{delta_trades:+d}筆")
    print(B("═" * 72))


# ── Grid Search ───────────────────────────────────────────────────────────────

@dataclass
class GridResult:
    buy_thr: float
    atr_mult: float
    adx_thr: float
    total_trades: int
    win_rate: float
    total_return: float
    max_drawdown: float
    sharpe: float
    profit_factor: float
    pnl: float


def grid_search(
    symbols: List[str],
    interval: str,
    bars: int,
    seed: int,
    risk: float = 0.015,
    balance: float = 10_000.0,
) -> List[GridResult]:
    buy_thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    atr_mults      = [1.5, 2.0, 2.5]
    adx_thresholds = [18.0, 20.0, 25.0]

    print()
    print(B("═" * 72))
    print(B(f"  🔎 參數網格搜尋  ({len(buy_thresholds)}×{len(atr_mults)}×{len(adx_thresholds)} = "
            f"{len(buy_thresholds)*len(atr_mults)*len(adx_thresholds)} 組合)"))
    print(f"  buy_threshold × ATR倍數 × ADX門檻  |  {interval} × {bars}根  |  seed={seed}")
    print(B("─" * 72))

    # Pre-generate all candles
    all_candles = {}
    for sym_short in symbols:
        sym = sym_short.upper().replace("USDT", "")
        all_candles[sym] = generate_candles(sym, interval, bars, seed=seed)

    results: List[GridResult] = []
    total = len(buy_thresholds) * len(atr_mults) * len(adx_thresholds)
    done = 0

    for buy_thr in buy_thresholds:
        for atr_mult in atr_mults:
            for adx_thr in adx_thresholds:
                agg_trades = 0
                agg_wins   = 0
                agg_pnl    = 0.0
                all_pnls:  List[float] = []
                all_dds:   List[float] = []
                all_pfs:   List[float] = []

                for sym_short in symbols:
                    sym  = sym_short.upper().replace("USDT", "")
                    full = sym + "USDT"
                    candles = all_candles[sym]

                    strat = _regime_multi(buy_thr=buy_thr, sell_thr=buy_thr,
                                          adx_threshold=adx_thr)
                    r = _run_one(candles, full, strat,
                                 atr_stop_mult=atr_mult, risk=risk, balance=balance)
                    d = r.to_dict()
                    agg_trades += d["total_trades"]
                    agg_wins   += int(d["total_trades"] * d["win_rate"])
                    agg_pnl    += r.final_balance - balance
                    all_pnls.append(r.total_return())
                    all_dds.append(r.max_drawdown())
                    pf = r.profit_factor()
                    all_pfs.append(pf if pf != float("inf") else 10.0)

                wr  = agg_wins / max(agg_trades, 1)
                ret = agg_pnl / (balance * len(symbols))
                dd  = max(all_dds)
                sr  = r.sharpe()  # last symbol's sharpe as proxy
                pf_avg = sum(all_pfs) / len(all_pfs)

                results.append(GridResult(
                    buy_thr=buy_thr, atr_mult=atr_mult, adx_thr=adx_thr,
                    total_trades=agg_trades, win_rate=wr,
                    total_return=ret, max_drawdown=dd,
                    sharpe=sr, profit_factor=pf_avg, pnl=agg_pnl,
                ))

                done += 1
                print(f"  [{done:>3}/{total}] buy={buy_thr:.2f} ATR={atr_mult:.1f} ADX={adx_thr:.0f}"
                      f"  →  trades={agg_trades:>3}  wr={wr:.0%}"
                      f"  ret={_pct(ret)}  dd={_dd(dd)}  sr={_sr(sr)}")

    return results


def print_grid_ranking(results: List[GridResult]):
    # Rank by: positive return first, then Sharpe
    sorted_r = sorted(results, key=lambda r: (r.total_return, r.sharpe), reverse=True)
    top10 = sorted_r[:10]

    print()
    print(B("═" * 80))
    print(B("  🏆 最佳參數組合 Top 10"))
    print(B("─" * 80))
    print(f"  {'Rank':>4}  {'buy_thr':>7}  {'ATR×':>4}  {'ADX≥':>4}"
          f"  {'筆數':>5}  {'勝率':>6}  {'報酬':>8}  {'回撤':>7}  {'Sharpe':>7}  {'PF':>6}")
    print(f"  {'─'*4}  {'─'*7}  {'─'*4}  {'─'*4}"
          f"  {'─'*5}  {'─'*6}  {'─'*8}  {'─'*7}  {'─'*7}  {'─'*6}")

    for i, r in enumerate(top10, 1):
        rank_icon = "🥇" if i == 1 else ("🥈" if i == 2 else ("🥉" if i == 3 else f" {i:>2}"))
        print(f"  {rank_icon}    {r.buy_thr:>7.2f}  {r.atr_mult:>4.1f}  {r.adx_thr:>4.0f}"
              f"  {r.total_trades:>5}  {_wr(r.win_rate)}"
              f"  {_pct(r.total_return)}"
              f"  {_dd(r.max_drawdown)}"
              f"  {_sr(r.sharpe)}"
              f"  {_pf(r.profit_factor)}")

    best = top10[0]
    print()
    print(B("  📌 建議最佳配置："))
    print(f"     buy_threshold  = {best.buy_thr}")
    print(f"     atr_stop_mult  = {best.atr_mult}")
    print(f"     adx_threshold  = {best.adx_thr}")
    print(f"     → 預期勝率 {best.win_rate:.1%}，最大回撤 {best.max_drawdown:.2%}，Sharpe {best.sharpe:.3f}")
    print(B("═" * 80))


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="optimize",
        description="frost-trader — 策略參數優化工具",
    )
    parser.add_argument("--symbols",  nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--interval", default="4h")
    parser.add_argument("--bars",     type=int,   default=1000)
    parser.add_argument("--seed",     type=int,   default=77)
    parser.add_argument("--risk",     type=float, default=0.015)
    parser.add_argument("--balance",  type=float, default=10_000.0)
    parser.add_argument("--quick",    action="store_true",
                        help="只跑 before/after，不做完整網格搜尋")
    args = parser.parse_args()

    compare_before_after(
        args.symbols, args.interval, args.bars, args.seed,
        risk=args.risk, balance=args.balance,
    )

    if not args.quick:
        results = grid_search(
            args.symbols, args.interval, args.bars, args.seed,
            risk=args.risk, balance=args.balance,
        )
        print_grid_ranking(results)


if __name__ == "__main__":
    main()
