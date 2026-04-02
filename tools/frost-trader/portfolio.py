#!/usr/bin/env python3
"""
frost-trader: portfolio.py
Portfolio tracking, trade history, and P&L — pure Python stdlib.

Features:
  - Track open positions with entry price, quantity, stop-loss, take-profit
  - Record closed trades with realized P&L
  - Unrealized P&L at current prices
  - Performance metrics: Sharpe, Sortino, win rate, avg win/loss, max drawdown
  - Equity curve tracking
  - Trade log with full details (JSON + human-readable)
  - Paper/live mode (same interface, paper has no real funds)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class Position:
    symbol: str
    side: str              # "LONG" or "SHORT"
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    entry_time: float      # unix timestamp
    order_id: str = ""
    strategy: str = ""
    trailing_stop: bool = False
    notes: str = ""
    # Tracking
    highest_price: float = 0.0   # for trailing stop
    lowest_price: float = 0.0

    def __post_init__(self):
        if self.highest_price == 0:
            self.highest_price = self.entry_price
        if self.lowest_price == 0:
            self.lowest_price = self.entry_price

    @property
    def cost_basis(self) -> float:
        return self.entry_price * self.quantity

    def unrealized_pnl(self, current_price: float) -> float:
        if self.side == "LONG":
            return (current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - current_price) * self.quantity

    def unrealized_pnl_pct(self, current_price: float) -> float:
        if self.entry_price == 0:
            return 0.0
        if self.side == "LONG":
            return (current_price - self.entry_price) / self.entry_price
        else:
            return (self.entry_price - current_price) / self.entry_price

    def should_stop_out(self, current_price: float) -> bool:
        if self.side == "LONG":
            return current_price <= self.stop_loss
        return current_price >= self.stop_loss

    def should_take_profit(self, current_price: float) -> bool:
        if self.side == "LONG":
            return current_price >= self.take_profit
        return current_price <= self.take_profit

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Trade:
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    entry_time: float
    exit_time: float
    realized_pnl: float
    pnl_pct: float
    commission: float
    exit_reason: str       # "STOP_LOSS", "TAKE_PROFIT", "SIGNAL", "MANUAL"
    strategy: str = ""
    order_id: str = ""

    @property
    def duration_hours(self) -> float:
        return (self.exit_time - self.entry_time) / 3600

    def to_dict(self) -> Dict:
        return asdict(self)


# ── Portfolio ─────────────────────────────────────────────────────────────────

class Portfolio:
    """
    Tracks positions, trades, and performance metrics.

    Usage:
        p = Portfolio(initial_balance=10000)
        p.open_position(symbol, side, entry_price, quantity, stop_loss, take_profit, strategy)
        p.update_prices({"BTCUSDT": 67000, "ETHUSDT": 3500})
        p.close_position(symbol, exit_price, reason)
        metrics = p.performance_metrics()
        p.save()
    """

    def __init__(
        self,
        initial_balance: float = 10000.0,
        data_dir: Optional[str] = None,
        commission_rate: float = 0.001,  # 0.1% Binance spot fee
    ):
        self.initial_balance = initial_balance
        self.commission_rate = commission_rate
        self.data_dir = Path(data_dir or os.path.expanduser("~/.frost-trader"))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self._positions: Dict[str, Position] = {}   # symbol -> Position
        self._trades: List[Trade] = []
        self._equity_curve: List[Dict] = []         # {time, equity}
        self._cash: float = initial_balance

        self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _portfolio_file(self) -> Path:
        return self.data_dir / "portfolio.json"

    def _trades_file(self) -> Path:
        return self.data_dir / "trades.json"

    def _load(self):
        pf = self._portfolio_file()
        tf = self._trades_file()

        if pf.exists():
            try:
                data = json.loads(pf.read_text())
                self._cash = data.get("cash", self.initial_balance)
                self.initial_balance = data.get("initial_balance", self.initial_balance)
                self._equity_curve = data.get("equity_curve", [])
                for sym, pos_data in data.get("positions", {}).items():
                    self._positions[sym] = Position(**pos_data)
            except Exception:
                pass

        if tf.exists():
            try:
                data = json.loads(tf.read_text())
                self._trades = [Trade(**t) for t in data]
            except Exception:
                pass

    def save(self):
        """Persist state to disk."""
        portfolio_data = {
            "initial_balance": self.initial_balance,
            "cash": self._cash,
            "equity_curve": self._equity_curve[-1000:],  # keep last 1000 points
            "positions": {sym: pos.to_dict() for sym, pos in self._positions.items()},
            "saved_at": time.time(),
        }
        self._portfolio_file().write_text(json.dumps(portfolio_data, indent=2))

        trades_data = [t.to_dict() for t in self._trades]
        self._trades_file().write_text(json.dumps(trades_data, indent=2))

    # ── Position Management ───────────────────────────────────────────────────

    def open_position(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float,
        strategy: str = "",
        order_id: str = "",
        trailing_stop: bool = False,
        notes: str = "",
    ) -> Position:
        """Open a new position. Deducts cost from cash."""
        if symbol in self._positions:
            raise ValueError(f"Position already open for {symbol}. Close it first.")

        cost = entry_price * quantity
        commission = cost * self.commission_rate

        if self._cash < cost + commission:
            raise ValueError(
                f"Insufficient cash: need {cost + commission:.2f}, have {self._cash:.2f}"
            )

        self._cash -= cost + commission

        pos = Position(
            symbol=symbol,
            side=side.upper(),
            entry_price=entry_price,
            quantity=quantity,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_time=time.time(),
            order_id=order_id,
            strategy=strategy,
            trailing_stop=trailing_stop,
            notes=notes,
        )
        self._positions[symbol] = pos
        self._record_equity()
        self.save()
        return pos

    def close_position(
        self,
        symbol: str,
        exit_price: float,
        reason: str = "SIGNAL",
        partial_qty: Optional[float] = None,
    ) -> Optional[Trade]:
        """Close an open position (fully or partially). Returns Trade record."""
        if symbol not in self._positions:
            return None

        pos = self._positions[symbol]
        qty = partial_qty if partial_qty else pos.quantity

        proceeds = exit_price * qty
        commission = proceeds * self.commission_rate

        if pos.side == "LONG":
            pnl = (exit_price - pos.entry_price) * qty - commission
        else:
            pnl = (pos.entry_price - exit_price) * qty - commission

        pnl_pct = pnl / (pos.entry_price * qty) if (pos.entry_price * qty) > 0 else 0

        trade = Trade(
            symbol=symbol,
            side=pos.side,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            quantity=qty,
            entry_time=pos.entry_time,
            exit_time=time.time(),
            realized_pnl=round(pnl, 8),
            pnl_pct=round(pnl_pct, 6),
            commission=round(commission, 8),
            exit_reason=reason,
            strategy=pos.strategy,
            order_id=pos.order_id,
        )
        self._trades.append(trade)

        # Update cash
        self._cash += proceeds - commission

        # Remove or shrink position
        if partial_qty and partial_qty < pos.quantity:
            pos.quantity -= partial_qty
        else:
            del self._positions[symbol]

        self._record_equity()
        self.save()
        return trade

    def update_prices(self, prices: Dict[str, float]):
        """Update position tracking (trailing stops, high/low watermarks)."""
        for symbol, price in prices.items():
            if symbol not in self._positions:
                continue
            pos = self._positions[symbol]
            pos.highest_price = max(pos.highest_price, price)
            pos.lowest_price = min(pos.lowest_price, price) if pos.lowest_price > 0 else price

    def update_trailing_stop(self, symbol: str, new_stop: float):
        """Update trailing stop for a position."""
        if symbol in self._positions:
            pos = self._positions[symbol]
            if pos.side == "LONG":
                pos.stop_loss = max(pos.stop_loss, new_stop)
            else:
                pos.stop_loss = min(pos.stop_loss, new_stop)

    # ── Equity Tracking ───────────────────────────────────────────────────────

    def _record_equity(self, prices: Optional[Dict[str, float]] = None):
        equity = self.total_equity(prices or {})
        self._equity_curve.append({
            "time": time.time(),
            "equity": equity,
            "cash": self._cash,
        })

    def total_equity(self, prices: Optional[Dict[str, float]] = None) -> float:
        """Total portfolio value: cash + unrealized position values."""
        prices = prices or {}
        equity = self._cash
        for symbol, pos in self._positions.items():
            price = prices.get(symbol, pos.entry_price)  # fallback to entry
            equity += price * pos.quantity
        return equity

    def unrealized_pnl(self, prices: Dict[str, float]) -> Dict[str, float]:
        """Unrealized P&L per position and total."""
        result = {}
        total = 0.0
        for symbol, pos in self._positions.items():
            if symbol in prices:
                upnl = pos.unrealized_pnl(prices[symbol])
                result[symbol] = round(upnl, 4)
                total += upnl
        result["_total"] = round(total, 4)
        return result

    # ── Performance Metrics ───────────────────────────────────────────────────

    def performance_metrics(self) -> Dict:
        """
        Compute comprehensive performance metrics from closed trades.
        """
        if not self._trades:
            return {
                "total_trades": 0,
                "total_pnl": 0.0,
                "win_rate": 0.0,
                "message": "No closed trades yet",
            }

        pnls = [t.realized_pnl for t in self._trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p < 0]

        total_pnl = sum(pnls)
        win_rate = len(winners) / len(pnls) if pnls else 0
        avg_win = sum(winners) / len(winners) if winners else 0
        avg_loss = sum(losers) / len(losers) if losers else 0
        profit_factor = sum(winners) / abs(sum(losers)) if losers else float("inf")
        avg_win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

        # Max drawdown from equity curve
        max_dd = self._max_drawdown_from_trades()

        # Sharpe ratio (annualized, using daily returns)
        sharpe = self._sharpe_ratio(pnls)
        sortino = self._sortino_ratio(pnls)

        # Duration stats
        durations = [t.duration_hours for t in self._trades]
        avg_duration_h = sum(durations) / len(durations) if durations else 0

        # Expectancy
        expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

        return {
            "total_trades": len(self._trades),
            "winning_trades": len(winners),
            "losing_trades": len(losers),
            "win_rate": round(win_rate, 4),
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl / self.initial_balance, 4),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "avg_win_loss_ratio": round(avg_win_loss_ratio, 2),
            "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else "∞",
            "expectancy": round(expectancy, 2),
            "max_drawdown_pct": round(max_dd, 4),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "avg_trade_duration_h": round(avg_duration_h, 2),
            "current_cash": round(self._cash, 2),
            "initial_balance": self.initial_balance,
        }

    def _max_drawdown_from_trades(self) -> float:
        """Max drawdown from equity curve or trade PnLs."""
        if not self._equity_curve:
            # Approximate from trade PnLs
            equity = self.initial_balance
            peak = equity
            max_dd = 0.0
            for t in self._trades:
                equity += t.realized_pnl
                if equity > peak:
                    peak = equity
                elif peak > 0:
                    dd = (peak - equity) / peak
                    max_dd = max(max_dd, dd)
            return max_dd

        equities = [e["equity"] for e in self._equity_curve]
        peak = equities[0]
        max_dd = 0.0
        for eq in equities:
            if eq > peak:
                peak = eq
            elif peak > 0:
                dd = (peak - eq) / peak
                max_dd = max(max_dd, dd)
        return max_dd

    def _sharpe_ratio(self, pnls: List[float], risk_free_rate: float = 0.0) -> float:
        """Annualized Sharpe ratio (assumes each trade = 1 period)."""
        if len(pnls) < 2:
            return 0.0
        n = len(pnls)
        mean = sum(pnls) / n
        variance = sum((p - mean) ** 2 for p in pnls) / (n - 1)
        std = math.sqrt(variance)
        if std == 0:
            return 0.0
        # Annualize (assume ~252 trades/year)
        return (mean - risk_free_rate) / std * math.sqrt(252)

    def _sortino_ratio(self, pnls: List[float], risk_free_rate: float = 0.0) -> float:
        """Sortino ratio (penalizes downside deviation only)."""
        if len(pnls) < 2:
            return 0.0
        n = len(pnls)
        mean = sum(pnls) / n
        downside = [min(p - risk_free_rate, 0) ** 2 for p in pnls]
        downside_std = math.sqrt(sum(downside) / n)
        if downside_std == 0:
            return 0.0
        return (mean - risk_free_rate) / downside_std * math.sqrt(252)

    # ── Reporting ─────────────────────────────────────────────────────────────

    def open_positions_summary(self, prices: Optional[Dict[str, float]] = None) -> str:
        """Human-readable open positions table."""
        prices = prices or {}
        if not self._positions:
            return "No open positions."

        lines = [
            f"{'Symbol':12} {'Side':6} {'Entry':>10} {'Current':>10} "
            f"{'Qty':>12} {'P&L':>10} {'P&L%':>8} {'SL':>10} {'TP':>10}"
        ]
        lines.append("─" * 95)

        for sym, pos in self._positions.items():
            cur = prices.get(sym, pos.entry_price)
            upnl = pos.unrealized_pnl(cur)
            upnl_pct = pos.unrealized_pnl_pct(cur)
            sign = "+" if upnl >= 0 else ""
            lines.append(
                f"{sym:12} {pos.side:6} {pos.entry_price:>10.4f} {cur:>10.4f} "
                f"{pos.quantity:>12.6f} {sign}{upnl:>9.2f} {sign}{upnl_pct:>7.2%} "
                f"{pos.stop_loss:>10.4f} {pos.take_profit:>10.4f}"
            )

        total_upnl = sum(
            pos.unrealized_pnl(prices.get(sym, pos.entry_price))
            for sym, pos in self._positions.items()
        )
        lines.append("─" * 95)
        lines.append(f"  Unrealized P&L Total: {'+' if total_upnl >= 0 else ''}{total_upnl:.2f}")
        return "\n".join(lines)

    def recent_trades_summary(self, n: int = 10) -> str:
        """Human-readable recent trades table."""
        trades = self._trades[-n:]
        if not trades:
            return "No closed trades."

        lines = [
            f"{'Symbol':12} {'Side':6} {'Entry':>10} {'Exit':>10} "
            f"{'Qty':>12} {'P&L':>10} {'P&L%':>8} {'Reason':12} {'Strategy'}"
        ]
        lines.append("─" * 100)

        for t in reversed(trades):
            sign = "+" if t.realized_pnl >= 0 else ""
            dt = datetime.fromtimestamp(t.exit_time, tz=timezone.utc)
            lines.append(
                f"{t.symbol:12} {t.side:6} {t.entry_price:>10.4f} {t.exit_price:>10.4f} "
                f"{t.quantity:>12.6f} {sign}{t.realized_pnl:>9.2f} {sign}{t.pnl_pct:>7.2%} "
                f"{t.exit_reason:12} {t.strategy}"
            )

        lines.append("─" * 100)
        total = sum(t.realized_pnl for t in trades)
        lines.append(f"  Total P&L (last {n}): {'+' if total >= 0 else ''}{total:.2f}")
        return "\n".join(lines)

    def export_trades_csv(self, path: str):
        """Export trade history to CSV."""
        import csv
        if not self._trades:
            return

        fields = [
            "symbol", "side", "entry_price", "exit_price", "quantity",
            "entry_time", "exit_time", "realized_pnl", "pnl_pct",
            "commission", "exit_reason", "strategy", "duration_hours",
        ]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for t in self._trades:
                row = t.to_dict()
                row["duration_hours"] = round(t.duration_hours, 2)
                # Format timestamps
                row["entry_time"] = datetime.fromtimestamp(t.entry_time, tz=timezone.utc).isoformat()
                row["exit_time"] = datetime.fromtimestamp(t.exit_time, tz=timezone.utc).isoformat()
                writer.writerow({k: row.get(k) for k in fields})

    def get_win_rate_by_strategy(self) -> Dict[str, Dict]:
        """Win rate breakdown per strategy."""
        by_strategy: Dict[str, List[float]] = {}
        for t in self._trades:
            s = t.strategy or "unknown"
            by_strategy.setdefault(s, []).append(t.realized_pnl)

        result = {}
        for strat, pnls in by_strategy.items():
            wins = [p for p in pnls if p > 0]
            result[strat] = {
                "trades": len(pnls),
                "win_rate": round(len(wins) / len(pnls), 4) if pnls else 0,
                "total_pnl": round(sum(pnls), 2),
            }
        return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        prog="portfolio",
        description="frost-trader: portfolio management",
    )
    parser.add_argument("--data-dir", default=os.path.expanduser("~/.frost-trader"))
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("positions", help="Show open positions")
    sub.add_parser("trades", help="Show recent trades")
    sub.add_parser("metrics", help="Performance metrics")

    p = sub.add_parser("export", help="Export trades to CSV")
    p.add_argument("path", help="Output CSV path")

    p = sub.add_parser("close", help="Close a position (paper)")
    p.add_argument("symbol")
    p.add_argument("price", type=float)
    p.add_argument("--reason", default="MANUAL")

    args = parser.parse_args()
    portfolio = Portfolio(data_dir=args.data_dir)

    if args.cmd == "positions":
        print(portfolio.open_positions_summary())
        print(f"\nCash: ${portfolio._cash:.2f}")
        print(f"Total equity: ${portfolio.total_equity():.2f}")

    elif args.cmd == "trades":
        print(portfolio.recent_trades_summary(20))

    elif args.cmd == "metrics":
        m = portfolio.performance_metrics()
        print("\nPerformance Metrics")
        print("─" * 40)
        for k, v in m.items():
            if k == "message":
                print(f"  {v}")
                continue
            if isinstance(v, float):
                if "pct" in k or "rate" in k:
                    print(f"  {k:25s}: {v:.2%}")
                else:
                    print(f"  {k:25s}: {v:.4f}")
            else:
                print(f"  {k:25s}: {v}")

        print("\nBy Strategy:")
        for strat, info in portfolio.get_win_rate_by_strategy().items():
            print(f"  {strat}: {info}")

    elif args.cmd == "export":
        portfolio.export_trades_csv(args.path)
        print(f"Exported {len(portfolio._trades)} trades to {args.path}")

    elif args.cmd == "close":
        trade = portfolio.close_position(args.symbol, args.price, args.reason)
        if trade:
            sign = "+" if trade.realized_pnl >= 0 else ""
            print(f"Closed {args.symbol}: P&L = {sign}{trade.realized_pnl:.2f} ({sign}{trade.pnl_pct:.2%})")
        else:
            print(f"No open position for {args.symbol}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
