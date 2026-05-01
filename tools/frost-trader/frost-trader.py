#!/usr/bin/env python3
"""
frost-trader: frost-trader.py
Main CLI and automated trading daemon — pure Python stdlib.

Commands:
    run         Start live/paper trading loop
    backtest    Run backtests with live or cached data
    analyze     Indicator snapshot + signal scan across symbols
    report      Portfolio performance report
    positions   Show open positions
    config      Show / validate configuration

Environment variables (or config.json):
    BINANCE_API_KEY
    BINANCE_API_SECRET
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

# ── stdlib path setup (all modules in same dir) ───────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from exchange import BinanceClient, ExchangeError, RateLimitError
from strategy import (
    Signal, TradeSignal,
    EmaCrossover, RsiMeanReversion, MacdSignal, BollingerBreakout,
    MultiStrategy, build_strategy, indicator_snapshot,
)
from risk import RiskConfig, RiskManager
from portfolio import Portfolio
from backtest import Backtester, BacktestConfig, walk_forward, monte_carlo


# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "api_key": "",
    "api_secret": "",
    "paper": True,
    "testnet": False,
    "symbols": ["BTCUSDT", "ETHUSDT"],
    "interval": "1h",
    "candles_lookback": 300,
    "poll_interval_seconds": 60,
    "strategy": {
        "name": "multi",
        "components": [
            {"name": "ema_crossover",      "weight": 1.0, "params": {"fast": 9, "slow": 21}},
            {"name": "rsi_mean_reversion", "weight": 1.0, "params": {"oversold": 30, "overbought": 70}},
            {"name": "macd_signal",        "weight": 1.0},
            {"name": "bollinger_breakout", "weight": 0.5},
        ],
        "buy_threshold": 0.4,
        "sell_threshold": 0.4,
    },
    "risk": {
        "max_position_pct": 0.05,
        "max_open_positions": 3,
        "risk_per_trade_pct": 0.01,
        "min_risk_reward": 2.0,
        "max_daily_loss_pct": 0.05,
        "max_drawdown_pct": 0.15,
        "trade_cooldown_seconds": 300,
        "sizing_method": "fixed_fractional",
        "trailing_stop": True,
        "trail_pct": 0.015,
    },
    "portfolio": {
        "initial_balance": 10000.0,
        "commission_rate": 0.001,
    },
    "notifications": {
        "log_file": "~/.frost-trader/trader.log",
    },
}

CONFIG_FILE = Path(os.path.expanduser("~/.frost-trader/config.json"))


def load_config(path: Optional[str] = None) -> Dict:
    cfg_path = Path(path) if path else CONFIG_FILE
    cfg = dict(DEFAULT_CONFIG)

    if cfg_path.exists():
        try:
            user_cfg = json.loads(cfg_path.read_text())
            _deep_merge(cfg, user_cfg)
        except Exception as e:
            print(f"[WARN] Could not load config: {e}. Using defaults.")

    # Env var overrides
    if os.getenv("BINANCE_API_KEY"):
        cfg["api_key"] = os.getenv("BINANCE_API_KEY")
    if os.getenv("BINANCE_API_SECRET"):
        cfg["api_secret"] = os.getenv("BINANCE_API_SECRET")

    return cfg


def _deep_merge(base: Dict, override: Dict):
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def save_default_config():
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
    print(f"Default config written to {CONFIG_FILE}")


# ── Logger ────────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self, log_file: Optional[str] = None, verbose: bool = True):
        self.verbose = verbose
        self.log_path = Path(os.path.expanduser(log_file or "~/.frost-trader/trader.log"))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _ts(self) -> str:
        return datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    def _write(self, level: str, msg: str):
        line = f"[{self._ts()}] [{level}] {msg}"
        if self.verbose:
            print(line)
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def info(self, msg: str):    self._write("INFO ", msg)
    def warn(self, msg: str):    self._write("WARN ", msg)
    def error(self, msg: str):   self._write("ERROR", msg)
    def trade(self, msg: str):   self._write("TRADE", msg)
    def signal(self, msg: str):  self._write("SIGNAL", msg)


# ── Strategy Builder ──────────────────────────────────────────────────────────

def build_strategy_from_config(cfg: Dict) -> MultiStrategy:
    s_cfg = cfg.get("strategy", {})
    components = s_cfg.get("components", [])

    if not components:
        # Default multi-strategy
        return MultiStrategy([
            (EmaCrossover(), 1.0),
            (RsiMeanReversion(), 1.0),
            (MacdSignal(), 1.0),
            (BollingerBreakout(), 0.5),
        ])

    strategies = []
    for item in components:
        s = build_strategy(item["name"], item.get("params"))
        w = float(item.get("weight", 1.0))
        strategies.append((s, w))

    return MultiStrategy(
        strategies,
        buy_threshold=s_cfg.get("buy_threshold", 0.4),
        sell_threshold=s_cfg.get("sell_threshold", 0.4),
    )


# ── Trading Loop ──────────────────────────────────────────────────────────────

class TradingEngine:
    def __init__(self, cfg: Dict, log: Logger):
        self.cfg = cfg
        self.log = log
        self.paper = cfg.get("paper", True)

        self.client = BinanceClient(
            api_key=cfg.get("api_key", ""),
            api_secret=cfg.get("api_secret", ""),
            paper=self.paper,
            testnet=cfg.get("testnet", False),
        )

        self.strategy = build_strategy_from_config(cfg)

        risk_cfg = RiskConfig.from_dict(cfg.get("risk", {}))
        self.risk = RiskManager(risk_cfg)

        p_cfg = cfg.get("portfolio", {})
        self.portfolio = Portfolio(
            initial_balance=p_cfg.get("initial_balance", 10000.0),
            commission_rate=p_cfg.get("commission_rate", 0.001),
        )

        self.symbols: List[str] = cfg.get("symbols", ["BTCUSDT"])
        self.interval: str = cfg.get("interval", "1h")
        self.lookback: int = cfg.get("candles_lookback", 300)
        self.poll_interval: int = cfg.get("poll_interval_seconds", 60)

    def run(self, max_iterations: Optional[int] = None):
        mode = "PAPER" if self.paper else "LIVE"
        self.log.info(f"Starting frost-trader [{mode}] | symbols={self.symbols} | interval={self.interval}")

        iteration = 0
        while True:
            if max_iterations and iteration >= max_iterations:
                break
            try:
                self._tick()
            except RateLimitError:
                self.log.warn("Rate limit hit. Sleeping 60s...")
                time.sleep(60)
            except ExchangeError as e:
                self.log.error(f"Exchange error: {e}")
                time.sleep(10)
            except KeyboardInterrupt:
                self.log.info("Interrupted. Saving state...")
                self.portfolio.save()
                break
            except Exception as e:
                self.log.error(f"Unexpected error: {e}")
                time.sleep(5)

            iteration += 1
            if not (max_iterations and iteration >= max_iterations):
                time.sleep(self.poll_interval)

    def _tick(self):
        prices: Dict[str, float] = {}
        self.log.info(f"── Tick {datetime.now(tz=timezone.utc).strftime('%H:%M:%S')} ──")

        for symbol in self.symbols:
            try:
                candles = self.client.get_klines(symbol, self.interval, self.lookback)
                price = candles[-1]["close"]
                prices[symbol] = price

                sig = self.strategy.generate(symbol, candles)

                if sig.is_actionable():
                    self.log.signal(
                        f"{symbol} [{sig.signal.value}] conf={sig.confidence:.2f} | {sig.reason}"
                    )

                # Update open positions tracking
                self.portfolio.update_prices({symbol: price})

                # Check existing position for exit
                if symbol in self.portfolio._positions:
                    pos = self.portfolio._positions[symbol]

                    # Update trailing stop before checking exit conditions
                    if pos.trailing_stop:
                        new_sl = self.risk.trailing_stop(
                            entry_price=pos.entry_price,
                            current_price=price,
                            current_stop=pos.stop_loss,
                            trail_pct=self.risk.config.trail_pct,
                        )
                        if new_sl > pos.stop_loss:
                            self.portfolio.update_trailing_stop(symbol, new_sl)
                            self.log.info(
                                f"Trailing stop updated {symbol}: "
                                f"SL {pos.stop_loss:.4f} → {new_sl:.4f}"
                            )

                    if pos.should_stop_out(price):
                        self._exit_position(symbol, price, "STOP_LOSS")
                    elif pos.should_take_profit(price):
                        self._exit_position(symbol, price, "TAKE_PROFIT")
                    elif sig.signal == Signal.SELL:
                        self._exit_position(symbol, price, "SIGNAL")

                # Enter new position
                elif sig.signal == Signal.BUY:
                    self._enter_position(symbol, price, sig, candles)

            except ExchangeError as e:
                self.log.error(f"{symbol}: {e}")
                continue

        # Portfolio equity snapshot
        equity = self.portfolio.total_equity(prices)
        self.log.info(f"Equity: ${equity:,.2f} | Cash: ${self.portfolio._cash:,.2f} | "
                      f"Open: {list(self.portfolio._positions.keys())}")

        risk_status = self.risk.status(equity)
        if risk_status["circuit_breaker"]:
            self.log.warn(f"⚠ CIRCUIT BREAKER ACTIVE — halting new trades | "
                          f"DD={risk_status['drawdown_pct']:.2%} "
                          f"DailyLoss={risk_status['daily_loss_pct']:.2%}")

        self.portfolio.save()

    def _enter_position(
        self,
        symbol: str,
        price: float,
        sig: TradeSignal,
        candles: List[Dict],
    ):
        equity = self.portfolio.total_equity({symbol: price})

        # ATR for sizing
        from strategy import atr as calc_atr
        atr_vals = calc_atr(candles, 14)
        atr_val = next((v for v in reversed(atr_vals) if v is not None), None)

        size = self.risk.calculate_position(symbol, price, equity, atr=atr_val)
        check = self.risk.pre_trade_check(symbol, "BUY", size, equity)

        if not check:
            self.log.warn(f"Risk check REJECTED {symbol}: {check.reason}")
            return

        for w in check.warnings:
            self.log.warn(f"Risk warning [{symbol}]: {w}")

        # Place order
        try:
            order = self.client.market_buy(symbol, quote_qty=size.quote_value)
            filled_qty = float(order.get("executedQty", size.quantity))
            filled_price = price  # market order approximation

            self.portfolio.open_position(
                symbol=symbol,
                side="LONG",
                entry_price=filled_price,
                quantity=filled_qty,
                stop_loss=size.stop_loss,
                take_profit=size.take_profit,
                strategy=sig.strategy,
                order_id=str(order.get("orderId", "")),
                trailing_stop=self.risk.config.trailing_stop,
            )
            self.risk.record_trade(symbol, "BUY", filled_price, filled_qty, equity)

            paper_tag = "[PAPER] " if self.paper else ""
            self.log.trade(
                f"{paper_tag}BUY  {symbol}  qty={filled_qty:.6f}  "
                f"price={filled_price:.4f}  SL={size.stop_loss:.4f}  "
                f"TP={size.take_profit:.4f}  R:R={size.risk_reward}"
            )
        except Exception as e:
            self.log.error(f"Failed to BUY {symbol}: {e}")

    def _exit_position(self, symbol: str, price: float, reason: str):
        if symbol not in self.portfolio._positions:
            return

        pos = self.portfolio._positions[symbol]
        try:
            order = self.client.market_sell(symbol, pos.quantity)
            filled_price = price

            trade = self.portfolio.close_position(symbol, filled_price, reason)
            if trade:
                equity = self.portfolio.total_equity({symbol: filled_price})
                self.risk.record_trade(symbol, "SELL", filled_price, pos.quantity, equity)
                self.risk.record_pnl(trade.realized_pnl, equity)

                sign = "+" if trade.realized_pnl >= 0 else ""
                paper_tag = "[PAPER] " if self.paper else ""
                self.log.trade(
                    f"{paper_tag}SELL {symbol}  reason={reason}  "
                    f"pnl={sign}{trade.realized_pnl:.2f} ({sign}{trade.pnl_pct:.2%})"
                )
        except Exception as e:
            self.log.error(f"Failed to SELL {symbol}: {e}")


# ── CLI Commands ──────────────────────────────────────────────────────────────

def cmd_run(args, cfg, log):
    engine = TradingEngine(cfg, log)
    engine.run(max_iterations=args.max_iterations)


def cmd_analyze(args, cfg, log):
    client = BinanceClient(paper=True)
    strategy = build_strategy_from_config(cfg)
    symbols = args.symbols or cfg.get("symbols", ["BTCUSDT", "ETHUSDT"])
    interval = args.interval or cfg.get("interval", "1h")
    lookback = args.lookback or cfg.get("candles_lookback", 300)

    print(f"\n{'═'*65}")
    print(f"  Market Analysis  |  {interval}  |  {datetime.now(tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"{'═'*65}")

    for symbol in symbols:
        try:
            candles = client.get_klines(symbol, interval, lookback)
            sig = strategy.generate(symbol, candles)
            snap = indicator_snapshot(candles)

            arrow = {"BUY": "▲", "SELL": "▼", "HOLD": "─"}.get(sig.signal.value, "?")
            color_mark = "✓" if sig.signal == Signal.BUY else ("✗" if sig.signal == Signal.SELL else " ")

            print(f"\n  {symbol:<12}  {arrow} [{sig.signal.value:<4}]  conf={sig.confidence:.2f}  price={snap['price']}")
            print(f"  {'─'*60}")
            print(f"    EMA 9/21/50 : {snap.get('ema_9','N/A'):.4f} / {snap.get('ema_21','N/A'):.4f} / {snap.get('ema_50','N/A'):.4f}")
            print(f"    RSI 14      : {snap.get('rsi_14','N/A'):.2f}")
            print(f"    MACD / Sig  : {snap.get('macd','N/A'):.6f} / {snap.get('macd_signal','N/A'):.6f}")
            bb_l = snap.get('bb_lower')
            bb_u = snap.get('bb_upper')
            pct_b = snap.get('pct_b')
            if bb_l and bb_u:
                print(f"    BB L/U      : {bb_l:.4f} / {bb_u:.4f}  (%B={pct_b:.3f})")
            if snap.get('atr_14'):
                print(f"    ATR 14      : {snap.get('atr_14'):.4f}")
            print(f"    Signal      : {sig.reason[:70]}")

        except Exception as e:
            print(f"\n  {symbol}: ERROR — {e}")

    print(f"\n{'═'*65}\n")


def cmd_backtest(args, cfg, log):
    client = BinanceClient(paper=True)
    symbols = args.symbols or cfg.get("symbols", ["BTCUSDT"])
    interval = args.interval or cfg.get("interval", "1h")
    limit = args.limit or 500

    strategy = build_strategy_from_config(cfg)
    bt_cfg = BacktestConfig(
        initial_balance=args.balance or cfg["portfolio"].get("initial_balance", 10000),
        risk_per_trade_pct=cfg["risk"].get("risk_per_trade_pct", 0.01),
        commission_rate=cfg["portfolio"].get("commission_rate", 0.001),
    )

    all_results = []
    for symbol in symbols:
        print(f"\nFetching {limit} {interval} candles for {symbol}...")
        candles = client.get_klines(symbol, interval, limit)

        if args.walk_forward:
            print("Running walk-forward validation...")
            results = walk_forward(strategy, candles, symbol, config=bt_cfg)
            for r in results:
                print(r.summary())
        else:
            bt = Backtester(strategy, bt_cfg)
            result = bt.run(candles, symbol)
            print(result.summary())
            all_results.append(result)

            if args.monte_carlo:
                print("Running Monte Carlo (1000 sims)...")
                mc = monte_carlo(result)
                print(json.dumps(mc, indent=2))

    if args.output and all_results:
        data = [r.to_dict() for r in all_results]
        Path(args.output).write_text(json.dumps(data, indent=2))
        print(f"Saved to {args.output}")


def cmd_report(args, cfg, log):
    portfolio = Portfolio(
        initial_balance=cfg["portfolio"].get("initial_balance", 10000.0),
        data_dir=os.path.expanduser("~/.frost-trader"),
    )

    print(f"\n{'═'*60}")
    print(f"  frost-trader Portfolio Report")
    print(f"{'═'*60}")
    print(f"\n  Cash: ${portfolio._cash:,.2f}")
    print(f"  Total equity: ${portfolio.total_equity():,.2f}")
    print(f"\n── Open Positions ──────────────────────────────────────")
    print(portfolio.open_positions_summary())
    print(f"\n── Recent Trades ───────────────────────────────────────")
    print(portfolio.recent_trades_summary(20))
    print(f"\n── Performance Metrics ─────────────────────────────────")
    metrics = portfolio.performance_metrics()
    for k, v in metrics.items():
        if k == "message":
            print(f"  {v}")
        elif isinstance(v, float) and ("pct" in k or "rate" in k):
            print(f"  {k:25s}: {v:.2%}")
        elif isinstance(v, float):
            print(f"  {k:25s}: {v:.4f}")
        else:
            print(f"  {k:25s}: {v}")

    by_strat = portfolio.get_win_rate_by_strategy()
    if by_strat:
        print(f"\n── By Strategy ─────────────────────────────────────────")
        for strat, info in by_strat.items():
            print(f"  {strat}: trades={info['trades']} win={info['win_rate']:.2%} pnl=${info['total_pnl']:.2f}")

    if args.export:
        portfolio.export_trades_csv(args.export)
        print(f"\nExported trades to {args.export}")

    print(f"\n{'═'*60}")


def cmd_config(args, cfg, log):
    if args.init:
        save_default_config()
        return
    print(json.dumps(cfg, indent=2))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="frost-trader",
        description="Automated cryptocurrency trading system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  frost-trader.py analyze                          # Scan configured symbols
  frost-trader.py analyze --symbols BTCUSDT SOLUSDT --interval 4h
  frost-trader.py backtest --symbols BTCUSDT --limit 1000 --monte-carlo
  frost-trader.py run --paper                      # Paper trading
  frost-trader.py run                              # Live trading (needs API key)
  frost-trader.py report --export trades.csv
  frost-trader.py config --init                    # Write default config
        """,
    )
    parser.add_argument("--config", help="Path to config.json")
    parser.add_argument("--verbose", action="store_true", default=True)

    sub = parser.add_subparsers(dest="cmd")

    # run
    p = sub.add_parser("run", help="Start trading loop")
    p.add_argument("--paper", action="store_true", default=True)
    p.add_argument("--max-iterations", type=int, default=None,
                   help="Stop after N iterations (default: run forever)")

    # analyze
    p = sub.add_parser("analyze", help="Market analysis & signal scan")
    p.add_argument("--symbols", nargs="+")
    p.add_argument("--interval")
    p.add_argument("--lookback", type=int)

    # backtest
    p = sub.add_parser("backtest", help="Backtest strategies on historical data")
    p.add_argument("--symbols", nargs="+")
    p.add_argument("--interval")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--balance", type=float)
    p.add_argument("--monte-carlo", action="store_true")
    p.add_argument("--walk-forward", action="store_true")
    p.add_argument("--output", help="Save JSON results to file")

    # report
    p = sub.add_parser("report", help="Portfolio performance report")
    p.add_argument("--export", help="Export trades to CSV")

    # config
    p = sub.add_parser("config", help="Show or init configuration")
    p.add_argument("--init", action="store_true", help="Write default config")

    args = parser.parse_args()

    cfg = load_config(args.config)
    log = Logger(
        cfg.get("notifications", {}).get("log_file"),
        verbose=args.verbose,
    )

    if args.cmd == "run":
        if args.paper:
            cfg["paper"] = True
        cmd_run(args, cfg, log)
    elif args.cmd == "analyze":
        cmd_analyze(args, cfg, log)
    elif args.cmd == "backtest":
        cmd_backtest(args, cfg, log)
    elif args.cmd == "report":
        cmd_report(args, cfg, log)
    elif args.cmd == "config":
        cmd_config(args, cfg, log)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
