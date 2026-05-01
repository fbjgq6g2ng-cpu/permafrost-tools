#!/usr/bin/env python3
"""
frost-trader: risk.py
Risk management and position sizing — pure Python stdlib.

Features:
  - Position sizing: Fixed fractional, Kelly criterion, ATR-based
  - Stop-loss / take-profit calculation
  - Daily loss limit enforcement
  - Max drawdown circuit-breaker
  - Trade cooldown (don't overtrade)
  - Symbol-level risk limits
  - Risk/reward ratio validation
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class RiskCheck:
    approved: bool
    reason: str
    warnings: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.approved


@dataclass
class PositionSize:
    quantity: float          # base asset qty
    quote_value: float       # USDT/quote value
    risk_amount: float       # max loss at stop-loss
    stop_loss: float         # stop-loss price
    take_profit: float       # take-profit price
    risk_reward: float       # R:R ratio
    method: str              # how it was calculated


# ── Risk Config ───────────────────────────────────────────────────────────────

@dataclass
class RiskConfig:
    # Portfolio limits
    max_position_pct: float = 0.05        # max 5% of portfolio per trade
    max_open_positions: int = 5           # max concurrent open positions
    max_portfolio_risk_pct: float = 0.20  # max 20% portfolio at risk

    # Per-trade limits
    risk_per_trade_pct: float = 0.01      # risk 1% of portfolio per trade
    min_risk_reward: float = 2.0          # minimum R:R ratio
    max_risk_reward: float = 10.0         # sanity cap

    # Stop-loss / take-profit
    default_stop_pct: float = 0.02        # 2% stop-loss if ATR not available
    default_tp_multiplier: float = 2.0    # TP = entry + (risk * multiplier)
    atr_stop_multiplier: float = 1.5      # stop = entry - ATR * multiplier

    # Circuit breakers
    max_daily_loss_pct: float = 0.05      # halt if daily loss > 5%
    max_drawdown_pct: float = 0.15        # halt if drawdown from peak > 15%
    trade_cooldown_seconds: int = 300     # 5 min between trades on same symbol

    # Sizing method
    sizing_method: str = "fixed_fractional"  # fixed_fractional | kelly | atr_based

    # Trailing stop
    trailing_stop: bool  = True    # enable trailing stop on new positions
    trail_pct:    float = 0.015   # trail distance as fraction of price (1.5%)

    @classmethod
    def from_dict(cls, d: Dict) -> "RiskConfig":
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


# ── Risk Manager ──────────────────────────────────────────────────────────────

class RiskManager:
    """
    Stateful risk manager. Tracks daily P&L, drawdown, and cooldowns.

    Usage:
        rm = RiskManager(config, state_file="~/.frost-trader/risk_state.json")
        size = rm.calculate_position(symbol="BTCUSDT", price=65000,
                                     portfolio_value=10000, atr=1200)
        check = rm.pre_trade_check(symbol, side, size, portfolio_value)
        if check:
            # place order ...
            rm.record_trade(symbol, side, price, quantity, portfolio_value)
    """

    def __init__(
        self,
        config: Optional[RiskConfig] = None,
        state_file: Optional[str] = None,
    ):
        self.config = config or RiskConfig()
        self.state_file = Path(
            state_file or os.path.expanduser("~/.frost-trader/risk_state.json")
        )
        self._state: Dict = self._load_state()

    # ── State Persistence ─────────────────────────────────────────────────────

    def _load_state(self) -> Dict:
        if self.state_file.exists():
            try:
                with open(self.state_file) as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "peak_portfolio": 0.0,
            "daily_start": {},       # {date_str: portfolio_value}
            "last_trade_ts": {},     # {symbol: timestamp}
            "open_positions": [],    # [symbol, ...]
            "daily_pnl": {},         # {date_str: pnl_value}
            "trade_count_today": {}, # {date_str: count}
        }

    def _save_state(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_file, "w") as f:
            json.dump(self._state, f, indent=2)

    def _today(self) -> str:
        return date.today().isoformat()

    # ── Position Sizing ───────────────────────────────────────────────────────

    def calculate_position(
        self,
        symbol: str,
        price: float,
        portfolio_value: float,
        atr: Optional[float] = None,
        win_rate: Optional[float] = None,
        avg_win_loss_ratio: Optional[float] = None,
    ) -> PositionSize:
        """
        Calculate position size using the configured method.

        Args:
            symbol:             Trading pair
            price:              Current entry price
            portfolio_value:    Total portfolio in quote currency
            atr:                Average True Range (for ATR-based sizing)
            win_rate:           Historical win rate (for Kelly)
            avg_win_loss_ratio: Avg win / avg loss (for Kelly)
        """
        method = self.config.sizing_method

        if method == "kelly" and win_rate is not None and avg_win_loss_ratio is not None:
            size = self._kelly_size(price, portfolio_value, win_rate, avg_win_loss_ratio)
        elif method == "atr_based" and atr is not None:
            size = self._atr_size(price, portfolio_value, atr)
        else:
            size = self._fixed_fractional_size(price, portfolio_value, atr)

        return size

    def _fixed_fractional_size(
        self,
        price: float,
        portfolio_value: float,
        atr: Optional[float],
    ) -> PositionSize:
        """Risk a fixed % of portfolio per trade."""
        risk_amount = portfolio_value * self.config.risk_per_trade_pct

        # Stop-loss distance
        if atr:
            stop_distance = atr * self.config.atr_stop_multiplier
        else:
            stop_distance = price * self.config.default_stop_pct

        stop_loss = price - stop_distance
        take_profit = price + stop_distance * self.config.default_tp_multiplier
        risk_reward = (take_profit - price) / stop_distance if stop_distance else 0

        # qty = risk_amount / stop_distance
        quantity = risk_amount / stop_distance if stop_distance > 0 else 0
        quote_value = quantity * price

        # Cap at max_position_pct
        max_value = portfolio_value * self.config.max_position_pct
        if quote_value > max_value:
            quantity = max_value / price
            quote_value = max_value

        return PositionSize(
            quantity=round(quantity, 8),
            quote_value=round(quote_value, 2),
            risk_amount=round(risk_amount, 2),
            stop_loss=round(stop_loss, 8),
            take_profit=round(take_profit, 8),
            risk_reward=round(risk_reward, 2),
            method="fixed_fractional",
        )

    def _kelly_size(
        self,
        price: float,
        portfolio_value: float,
        win_rate: float,
        avg_win_loss_ratio: float,
    ) -> PositionSize:
        """
        Kelly Criterion: f* = (bp - q) / b
        where b = win/loss ratio, p = win rate, q = 1 - p.
        Applies half-Kelly for safety.
        """
        b = avg_win_loss_ratio
        p = win_rate
        q = 1 - p

        kelly_f = (b * p - q) / b if b > 0 else 0
        kelly_f = max(0, kelly_f)
        half_kelly = kelly_f * 0.5  # half-Kelly

        # Cap at max_position_pct
        fraction = min(half_kelly, self.config.max_position_pct)
        quote_value = portfolio_value * fraction
        quantity = quote_value / price

        stop_distance = price * self.config.default_stop_pct
        stop_loss = price - stop_distance
        take_profit = price + stop_distance * self.config.default_tp_multiplier
        risk_reward = (take_profit - price) / stop_distance

        return PositionSize(
            quantity=round(quantity, 8),
            quote_value=round(quote_value, 2),
            risk_amount=round(quote_value * self.config.default_stop_pct, 2),
            stop_loss=round(stop_loss, 8),
            take_profit=round(take_profit, 8),
            risk_reward=round(risk_reward, 2),
            method=f"kelly(f={fraction:.3f})",
        )

    def _atr_size(
        self,
        price: float,
        portfolio_value: float,
        atr: float,
    ) -> PositionSize:
        """ATR-based position sizing: stop is N*ATR from entry."""
        stop_distance = atr * self.config.atr_stop_multiplier
        stop_loss = price - stop_distance
        take_profit = price + stop_distance * self.config.default_tp_multiplier
        risk_reward = (take_profit - price) / stop_distance if stop_distance else 0

        risk_amount = portfolio_value * self.config.risk_per_trade_pct
        quantity = risk_amount / stop_distance if stop_distance > 0 else 0
        quote_value = quantity * price

        max_value = portfolio_value * self.config.max_position_pct
        if quote_value > max_value:
            quantity = max_value / price
            quote_value = max_value

        return PositionSize(
            quantity=round(quantity, 8),
            quote_value=round(quote_value, 2),
            risk_amount=round(risk_amount, 2),
            stop_loss=round(stop_loss, 8),
            take_profit=round(take_profit, 8),
            risk_reward=round(risk_reward, 2),
            method=f"atr(atr={atr:.2f}, mult={self.config.atr_stop_multiplier})",
        )

    # ── Pre-Trade Check ───────────────────────────────────────────────────────

    def pre_trade_check(
        self,
        symbol: str,
        side: str,
        size: PositionSize,
        portfolio_value: float,
    ) -> RiskCheck:
        """
        Validate a trade before execution.
        Returns RiskCheck(approved=True) if trade is safe to execute.
        """
        warnings: List[str] = []
        today = self._today()

        # 1. Daily loss circuit-breaker
        daily_pnl = self._state["daily_pnl"].get(today, 0.0)
        daily_start = self._state["daily_start"].get(today, portfolio_value)
        if daily_start > 0:
            daily_loss_pct = -daily_pnl / daily_start
            if daily_loss_pct >= self.config.max_daily_loss_pct:
                return RiskCheck(False,
                    f"Daily loss limit hit: {daily_loss_pct:.1%} >= {self.config.max_daily_loss_pct:.1%}")

        # 2. Drawdown circuit-breaker
        peak = self._state.get("peak_portfolio", portfolio_value)
        if peak > 0 and portfolio_value < peak:
            drawdown_pct = (peak - portfolio_value) / peak
            if drawdown_pct >= self.config.max_drawdown_pct:
                return RiskCheck(False,
                    f"Max drawdown hit: {drawdown_pct:.1%} >= {self.config.max_drawdown_pct:.1%}")

        # 3. Trade cooldown
        last_ts = self._state["last_trade_ts"].get(symbol, 0)
        elapsed = time.time() - last_ts
        if elapsed < self.config.trade_cooldown_seconds:
            remaining = self.config.trade_cooldown_seconds - elapsed
            return RiskCheck(False,
                f"Cooldown active for {symbol}: {remaining:.0f}s remaining")

        # 4. Max open positions
        open_pos = self._state.get("open_positions", [])
        if symbol not in open_pos and len(open_pos) >= self.config.max_open_positions:
            return RiskCheck(False,
                f"Max open positions reached: {len(open_pos)}/{self.config.max_open_positions}")

        # 5. Minimum R:R ratio
        if size.risk_reward < self.config.min_risk_reward:
            return RiskCheck(False,
                f"R:R too low: {size.risk_reward:.2f} < {self.config.min_risk_reward}")

        # 6. Sanity: position size vs portfolio
        position_pct = size.quote_value / portfolio_value if portfolio_value else 1
        if position_pct > self.config.max_position_pct:
            return RiskCheck(False,
                f"Position too large: {position_pct:.1%} > {self.config.max_position_pct:.1%}")

        # 7. Minimum position value (avoid dust)
        if size.quote_value < 10:
            return RiskCheck(False, f"Position too small: ${size.quote_value:.2f} < $10")

        # Warnings (non-blocking)
        if position_pct > self.config.max_position_pct * 0.8:
            warnings.append(f"Position near max size ({position_pct:.1%})")
        if daily_pnl < 0:
            warnings.append(f"In daily drawdown: ${daily_pnl:.2f}")

        return RiskCheck(True, "OK", warnings)

    # ── Trade Recording ───────────────────────────────────────────────────────

    def record_trade(
        self,
        symbol: str,
        side: str,
        price: float,
        quantity: float,
        portfolio_value: float,
    ):
        """Call after a trade is executed to update risk state."""
        today = self._today()
        now = time.time()

        # Update cooldown
        self._state["last_trade_ts"][symbol] = now

        # Track open positions
        open_pos = self._state.setdefault("open_positions", [])
        if side.upper() == "BUY" and symbol not in open_pos:
            open_pos.append(symbol)
        elif side.upper() == "SELL" and symbol in open_pos:
            open_pos.remove(symbol)

        # Initialize daily start
        if today not in self._state["daily_start"]:
            self._state["daily_start"][today] = portfolio_value

        # Track trade count
        count_map = self._state.setdefault("trade_count_today", {})
        count_map[today] = count_map.get(today, 0) + 1

        # Update peak portfolio
        if portfolio_value > self._state.get("peak_portfolio", 0):
            self._state["peak_portfolio"] = portfolio_value

        self._save_state()

    def record_pnl(self, pnl_delta: float, portfolio_value: float):
        """Record realized P&L (called when trade closes)."""
        today = self._today()
        pnl_map = self._state.setdefault("daily_pnl", {})
        pnl_map[today] = pnl_map.get(today, 0.0) + pnl_delta

        if portfolio_value > self._state.get("peak_portfolio", 0):
            self._state["peak_portfolio"] = portfolio_value

        self._save_state()

    def reset_daily(self):
        """Call at start of each trading day."""
        today = self._today()
        self._state["daily_pnl"][today] = 0.0
        self._save_state()

    # ── Utility ───────────────────────────────────────────────────────────────

    def trailing_stop(
        self,
        entry_price: float,
        current_price: float,
        current_stop: float,
        trail_pct: float = 0.02,
    ) -> float:
        """
        Calculate updated trailing stop.
        Only moves stop UP (for long positions).
        """
        new_stop = current_price * (1 - trail_pct)
        return max(current_stop, new_stop)

    def adjust_position_on_profit(
        self,
        entry_price: float,
        current_price: float,
        quantity: float,
        take_profit_levels: Optional[List[Tuple[float, float]]] = None,
    ) -> List[Dict]:
        """
        Determine partial exits at profit levels.

        take_profit_levels: [(price_multiplier, exit_fraction), ...]
        Default: [(1.5x risk, 50%), (2.0x risk, 50%)]
        Returns list of {price, qty, action} sell orders.
        """
        if take_profit_levels is None:
            risk = entry_price * self.config.default_stop_pct
            take_profit_levels = [
                (entry_price + risk, 0.5),    # 50% at 1R
                (entry_price + risk * 2, 0.5), # 50% at 2R
            ]

        orders = []
        remaining_qty = quantity
        for tp_price, fraction in take_profit_levels:
            if current_price >= tp_price and remaining_qty > 0:
                sell_qty = remaining_qty * fraction
                orders.append({
                    "action": "PARTIAL_SELL",
                    "price": tp_price,
                    "qty": round(sell_qty, 8),
                    "reason": f"TP at {tp_price:.4f}",
                })
                remaining_qty -= sell_qty

        return orders

    def status(self, portfolio_value: float) -> Dict:
        """Current risk state summary."""
        today = self._today()
        daily_pnl = self._state["daily_pnl"].get(today, 0.0)
        daily_start = self._state["daily_start"].get(today, portfolio_value)
        peak = self._state.get("peak_portfolio", portfolio_value)
        drawdown_pct = (peak - portfolio_value) / peak if peak > 0 else 0.0
        daily_loss_pct = -daily_pnl / daily_start if daily_start > 0 else 0.0

        return {
            "portfolio_value": portfolio_value,
            "peak_portfolio": peak,
            "drawdown_pct": round(drawdown_pct, 4),
            "daily_pnl": round(daily_pnl, 2),
            "daily_loss_pct": round(daily_loss_pct, 4),
            "open_positions": self._state.get("open_positions", []),
            "open_count": len(self._state.get("open_positions", [])),
            "max_open": self.config.max_open_positions,
            "daily_trades": self._state.get("trade_count_today", {}).get(today, 0),
            "circuit_breaker": (
                daily_loss_pct >= self.config.max_daily_loss_pct
                or drawdown_pct >= self.config.max_drawdown_pct
            ),
        }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        prog="risk",
        description="frost-trader: risk management tool",
    )
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("size", help="Calculate position size")
    p.add_argument("symbol")
    p.add_argument("price", type=float, help="Entry price")
    p.add_argument("portfolio", type=float, help="Portfolio value in USDT")
    p.add_argument("--atr", type=float, help="ATR value")
    p.add_argument("--method", default="fixed_fractional",
                   choices=["fixed_fractional", "kelly", "atr_based"])

    p = sub.add_parser("status", help="Show risk state")
    p.add_argument("portfolio", type=float, help="Current portfolio value")

    p = sub.add_parser("check", help="Pre-trade check")
    p.add_argument("symbol")
    p.add_argument("side", choices=["BUY", "SELL"])
    p.add_argument("price", type=float)
    p.add_argument("portfolio", type=float)

    p = sub.add_parser("trailing", help="Update trailing stop")
    p.add_argument("entry", type=float)
    p.add_argument("current", type=float)
    p.add_argument("stop", type=float)
    p.add_argument("--trail", type=float, default=0.02)

    args = parser.parse_args()
    rm = RiskManager()

    if args.cmd == "size":
        cfg = RiskConfig(sizing_method=args.method)
        rm = RiskManager(cfg)
        size = rm.calculate_position(args.symbol, args.price, args.portfolio, atr=args.atr)
        print(f"\nPosition Size for {args.symbol}")
        print(f"  Method:      {size.method}")
        print(f"  Quantity:    {size.quantity}")
        print(f"  Value:       ${size.quote_value:.2f}")
        print(f"  Risk:        ${size.risk_amount:.2f} ({size.risk_amount/args.portfolio:.2%})")
        print(f"  Stop-Loss:   {size.stop_loss:.4f}")
        print(f"  Take-Profit: {size.take_profit:.4f}")
        print(f"  R:R:         {size.risk_reward:.2f}")

    elif args.cmd == "status":
        s = rm.status(args.portfolio)
        print(f"\nRisk Status")
        for k, v in s.items():
            print(f"  {k:20s}: {v}")

    elif args.cmd == "check":
        size = rm.calculate_position(args.symbol, args.price, args.portfolio)
        check = rm.pre_trade_check(args.symbol, args.side, size, args.portfolio)
        status = "APPROVED" if check else "REJECTED"
        print(f"\nPre-Trade Check: [{status}]")
        print(f"  Reason: {check.reason}")
        for w in check.warnings:
            print(f"  Warning: {w}")

    elif args.cmd == "trailing":
        new_stop = rm.trailing_stop(args.entry, args.current, args.stop, args.trail)
        print(f"Trailing stop: {args.stop:.4f} → {new_stop:.4f}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
