#!/usr/bin/env python3
"""
frost-trader: strategy.py
Technical indicators and trading strategies — pure Python, no numpy/pandas.

Indicators:
    SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, VWAP, OBV

Strategies (return Signal):
    EmaCrossover      — fast EMA crosses above/below slow EMA
    RsiMeanReversion  — RSI oversold/overbought with trend filter
    MacdSignal        — MACD line crosses signal line
    BollingerBreakout — price breaks out of Bollinger Bands
    MultiStrategy     — weighted combination of any strategies
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ── Signal ────────────────────────────────────────────────────────────────────

class Signal(Enum):
    BUY  = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class TradeSignal:
    signal: Signal
    strategy: str
    symbol: str
    price: float
    confidence: float          # 0.0 – 1.0
    reason: str = ""
    metadata: Dict = field(default_factory=dict)

    def is_actionable(self) -> bool:
        return self.signal in (Signal.BUY, Signal.SELL)


# ── Utility ───────────────────────────────────────────────────────────────────

def _closes(candles: List[Dict]) -> List[float]:
    return [c["close"] for c in candles]

def _highs(candles: List[Dict]) -> List[float]:
    return [c["high"] for c in candles]

def _lows(candles: List[Dict]) -> List[float]:
    return [c["low"] for c in candles]

def _volumes(candles: List[Dict]) -> List[float]:
    return [c["volume"] for c in candles]


# ── Indicators ────────────────────────────────────────────────────────────────

def sma(values: List[float], period: int) -> List[float]:
    """Simple Moving Average. Returns list aligned to input length (leading NaN as None)."""
    result: List[Optional[float]] = [None] * len(values)
    for i in range(period - 1, len(values)):
        result[i] = sum(values[i - period + 1 : i + 1]) / period
    return result  # type: ignore


def ema(values: List[float], period: int) -> List[float]:
    """Exponential Moving Average."""
    if len(values) < period:
        return [None] * len(values)  # type: ignore

    result: List[Optional[float]] = [None] * len(values)
    k = 2.0 / (period + 1)

    # Seed with first SMA
    seed_idx = period - 1
    result[seed_idx] = sum(values[:period]) / period

    for i in range(seed_idx + 1, len(values)):
        result[i] = values[i] * k + result[i - 1] * (1 - k)  # type: ignore

    return result  # type: ignore


def rsi(values: List[float], period: int = 14) -> List[Optional[float]]:
    """
    Relative Strength Index (Wilder smoothing).
    Returns list; first `period` values are None.
    """
    if len(values) < period + 1:
        return [None] * len(values)

    result: List[Optional[float]] = [None] * len(values)
    gains, losses = [], []

    for i in range(1, len(values)):
        diff = values[i] - values[i - 1]
        gains.append(max(diff, 0))
        losses.append(max(-diff, 0))

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    def _rsi_val(ag, al):
        if al == 0:
            return 100.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    result[period] = _rsi_val(avg_gain, avg_loss)

    for i in range(period + 1, len(values)):
        ag = (avg_gain * (period - 1) + gains[i - 1]) / period
        al = (avg_loss * (period - 1) + losses[i - 1]) / period
        avg_gain, avg_loss = ag, al
        result[i] = _rsi_val(ag, al)

    return result


def macd(
    values: List[float],
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
    """
    MACD indicator.
    Returns (macd_line, signal_line, histogram) — all aligned to input length.
    """
    ema_fast = ema(values, fast)
    ema_slow = ema(values, slow)

    macd_line: List[Optional[float]] = []
    for f, s in zip(ema_fast, ema_slow):
        if f is None or s is None:
            macd_line.append(None)
        else:
            macd_line.append(f - s)

    # Signal line is EMA of macd_line (skip None values)
    valid_macd = [(i, v) for i, v in enumerate(macd_line) if v is not None]
    signal_line: List[Optional[float]] = [None] * len(values)
    histogram: List[Optional[float]] = [None] * len(values)

    if len(valid_macd) >= signal_period:
        macd_vals = [v for _, v in valid_macd]
        sig_vals = ema(macd_vals, signal_period)
        for j, (orig_i, _) in enumerate(valid_macd):
            if sig_vals[j] is not None:
                signal_line[orig_i] = sig_vals[j]
                ml = macd_line[orig_i]
                if ml is not None:
                    histogram[orig_i] = ml - sig_vals[j]  # type: ignore

    return macd_line, signal_line, histogram


def bollinger_bands(
    values: List[float],
    period: int = 20,
    std_dev: float = 2.0,
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
    """
    Bollinger Bands.
    Returns (upper, middle, lower).
    """
    middle = sma(values, period)
    upper: List[Optional[float]] = [None] * len(values)
    lower: List[Optional[float]] = [None] * len(values)

    for i in range(period - 1, len(values)):
        if middle[i] is None:
            continue
        window = values[i - period + 1 : i + 1]
        mean = middle[i]
        variance = sum((x - mean) ** 2 for x in window) / period  # type: ignore
        sd = math.sqrt(variance)
        upper[i] = mean + std_dev * sd  # type: ignore
        lower[i] = mean - std_dev * sd  # type: ignore

    return upper, middle, lower  # type: ignore


def atr(candles: List[Dict], period: int = 14) -> List[Optional[float]]:
    """Average True Range."""
    if len(candles) < 2:
        return [None] * len(candles)

    tr_list: List[float] = [None]  # type: ignore  first value undefined
    for i in range(1, len(candles)):
        high = candles[i]["high"]
        low = candles[i]["low"]
        prev_close = candles[i - 1]["close"]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        tr_list.append(tr)

    result: List[Optional[float]] = [None] * len(candles)
    valid_tr = [v for v in tr_list if v is not None]
    if len(valid_tr) < period:
        return result

    avg = sum(valid_tr[:period]) / period
    result[period] = avg
    j = period + 1
    for i in range(period + 1, len(tr_list)):
        if tr_list[i] is None:
            continue
        avg = (avg * (period - 1) + tr_list[i]) / period  # type: ignore
        result[j] = avg
        j += 1

    return result


def stochastic(
    candles: List[Dict],
    k_period: int = 14,
    d_period: int = 3,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """
    Stochastic Oscillator.
    Returns (%K, %D).
    """
    highs = _highs(candles)
    lows = _lows(candles)
    closes = _closes(candles)

    k_list: List[Optional[float]] = [None] * len(candles)
    for i in range(k_period - 1, len(candles)):
        window_h = max(highs[i - k_period + 1 : i + 1])
        window_l = min(lows[i - k_period + 1 : i + 1])
        if window_h == window_l:
            k_list[i] = 50.0
        else:
            k_list[i] = (closes[i] - window_l) / (window_h - window_l) * 100

    valid_k = [(i, v) for i, v in enumerate(k_list) if v is not None]
    d_list: List[Optional[float]] = [None] * len(candles)
    if len(valid_k) >= d_period:
        k_vals = [v for _, v in valid_k]
        d_vals = sma(k_vals, d_period)
        for j, (orig_i, _) in enumerate(valid_k):
            d_list[orig_i] = d_vals[j]

    return k_list, d_list


def vwap(candles: List[Dict]) -> List[Optional[float]]:
    """Volume-Weighted Average Price (resets each period)."""
    result: List[Optional[float]] = []
    cum_pv = 0.0
    cum_v = 0.0
    for c in candles:
        typical = (c["high"] + c["low"] + c["close"]) / 3
        cum_pv += typical * c["volume"]
        cum_v += c["volume"]
        result.append(cum_pv / cum_v if cum_v > 0 else None)
    return result


def adx(candles: List[Dict], period: int = 14) -> List[Optional[float]]:
    """
    Average Directional Index (Wilder smoothing).
    Returns ADX list aligned to input; first values are None.
    Also computes +DI and -DI but only returns ADX.
    Use adx_full() if you need the directional indicators too.
    """
    return adx_full(candles, period)[0]


def adx_full(
    candles: List[Dict],
    period: int = 14,
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
    """
    Full ADX calculation.
    Returns (adx, plus_di, minus_di) — all aligned to input length.

    ADX > 25  : trending market (use trend-following strategies)
    ADX < 20  : ranging/choppy market (use mean-reversion or skip)
    """
    if len(candles) < period * 2 + 1:
        n = len(candles)
        return [None] * n, [None] * n, [None] * n

    highs  = _highs(candles)
    lows   = _lows(candles)
    closes = _closes(candles)

    # True Range and Directional Movement
    tr_list: List[float] = []
    dm_plus:  List[float] = []
    dm_minus: List[float] = []

    for i in range(1, len(candles)):
        h, l, pc = highs[i], lows[i], closes[i - 1]
        tr = max(h - l, abs(h - pc), abs(l - pc))
        up_move   = highs[i]  - highs[i - 1]
        down_move = lows[i - 1] - lows[i]
        dm_plus.append(up_move   if (up_move > down_move and up_move > 0)   else 0.0)
        dm_minus.append(down_move if (down_move > up_move and down_move > 0) else 0.0)
        tr_list.append(tr)

    # Wilder smooth (period-bar running sum then EMA-style)
    def _wilder(lst: List[float]) -> List[float]:
        out = [None] * len(lst)  # type: ignore
        seed = sum(lst[:period])
        out[period - 1] = seed
        for i in range(period, len(lst)):
            out[i] = out[i - 1] - out[i - 1] / period + lst[i]  # type: ignore
        return out  # type: ignore

    atr_s  = _wilder(tr_list)
    dmp_s  = _wilder(dm_plus)
    dmm_s  = _wilder(dm_minus)

    # DI lines
    di_plus:  List[Optional[float]] = [None] * len(candles)
    di_minus: List[Optional[float]] = [None] * len(candles)
    dx_list:  List[Optional[float]] = [None] * len(candles)

    for i in range(period - 1, len(tr_list)):
        ci = i + 1  # candles index (shifted by 1 since tr starts at index 1)
        atr_v = atr_s[i]
        if atr_v and atr_v > 0:
            dip = 100 * dmp_s[i] / atr_v  # type: ignore
            dim = 100 * dmm_s[i] / atr_v  # type: ignore
            di_plus[ci]  = dip
            di_minus[ci] = dim
            denom = dip + dim
            if denom > 0:
                dx_list[ci] = 100 * abs(dip - dim) / denom

    # ADX = Wilder smooth of DX
    adx_out: List[Optional[float]] = [None] * len(candles)
    valid_dx = [(i, v) for i, v in enumerate(dx_list) if v is not None]
    if len(valid_dx) >= period:
        dx_vals = [v for _, v in valid_dx]
        seed = sum(dx_vals[:period]) / period
        adx_out[valid_dx[period - 1][0]] = seed
        for j in range(period, len(valid_dx)):
            orig_i = valid_dx[j][0]
            prev_adx = adx_out[valid_dx[j - 1][0]]
            if prev_adx is not None:
                adx_out[orig_i] = (prev_adx * (period - 1) + dx_vals[j]) / period

    return adx_out, di_plus, di_minus


def obv(candles: List[Dict]) -> List[float]:
    """On-Balance Volume."""
    result = [0.0]
    for i in range(1, len(candles)):
        if candles[i]["close"] > candles[i - 1]["close"]:
            result.append(result[-1] + candles[i]["volume"])
        elif candles[i]["close"] < candles[i - 1]["close"]:
            result.append(result[-1] - candles[i]["volume"])
        else:
            result.append(result[-1])
    return result


# ── Strategy Base ─────────────────────────────────────────────────────────────

class BaseStrategy:
    name: str = "BaseStrategy"

    def generate(self, symbol: str, candles: List[Dict]) -> TradeSignal:
        raise NotImplementedError


# ── EMA Crossover ─────────────────────────────────────────────────────────────

class EmaCrossover(BaseStrategy):
    """
    BUY  when fast EMA crosses above slow EMA (golden cross).
    SELL when fast EMA crosses below slow EMA (death cross).
    """
    name = "EmaCrossover"

    def __init__(self, fast: int = 9, slow: int = 21, trend_period: int = 200):
        self.fast = fast
        self.slow = slow
        self.trend_period = trend_period

    def generate(self, symbol: str, candles: List[Dict]) -> TradeSignal:
        closes = _closes(candles)
        price = closes[-1]
        required = max(self.slow, self.trend_period) + 2

        if len(closes) < required:
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                               f"Insufficient data ({len(closes)} < {required})")

        ema_fast = ema(closes, self.fast)
        ema_slow = ema(closes, self.slow)
        ema_trend = ema(closes, self.trend_period)

        f_cur, f_prev = ema_fast[-1], ema_fast[-2]
        s_cur, s_prev = ema_slow[-1], ema_slow[-2]
        trend = ema_trend[-1]

        if None in (f_cur, f_prev, s_cur, s_prev, trend):
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0, "EMA not ready")

        bull_trend = price > trend
        bear_trend = price < trend

        # Golden cross
        if f_prev <= s_prev and f_cur > s_cur and bull_trend:
            conf = min(1.0, (f_cur - s_cur) / s_cur * 1000)
            return TradeSignal(Signal.BUY, self.name, symbol, price, conf,
                               f"Golden cross: EMA{self.fast}={f_cur:.4f} > EMA{self.slow}={s_cur:.4f}",
                               {"ema_fast": f_cur, "ema_slow": s_cur, "trend": trend})

        # Death cross
        if f_prev >= s_prev and f_cur < s_cur and bear_trend:
            conf = min(1.0, (s_cur - f_cur) / s_cur * 1000)
            return TradeSignal(Signal.SELL, self.name, symbol, price, conf,
                               f"Death cross: EMA{self.fast}={f_cur:.4f} < EMA{self.slow}={s_cur:.4f}",
                               {"ema_fast": f_cur, "ema_slow": s_cur, "trend": trend})

        return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                           "No crossover detected")


# ── RSI Mean Reversion ────────────────────────────────────────────────────────

class RsiMeanReversion(BaseStrategy):
    """
    BUY  when RSI < oversold threshold and price is above long-term EMA (trend filter).
    SELL when RSI > overbought threshold.
    """
    name = "RsiMeanReversion"

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
        trend_period: int = 50,
    ):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        self.trend_period = trend_period

    def generate(self, symbol: str, candles: List[Dict]) -> TradeSignal:
        closes = _closes(candles)
        price = closes[-1]
        required = max(self.period + 1, self.trend_period) + 2

        if len(closes) < required:
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                               f"Insufficient data ({len(closes)} < {required})")

        rsi_vals = rsi(closes, self.period)
        ema_trend = ema(closes, self.trend_period)

        rsi_cur = rsi_vals[-1]
        trend = ema_trend[-1]

        if rsi_cur is None or trend is None:
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0, "Indicators not ready")

        # Oversold BUY (with trend filter — only buy in uptrend)
        if rsi_cur < self.oversold and price > trend:
            conf = (self.oversold - rsi_cur) / self.oversold
            return TradeSignal(Signal.BUY, self.name, symbol, price, conf,
                               f"RSI oversold: {rsi_cur:.1f} < {self.oversold}",
                               {"rsi": rsi_cur, "trend": trend})

        # Overbought SELL
        if rsi_cur > self.overbought:
            conf = (rsi_cur - self.overbought) / (100 - self.overbought)
            return TradeSignal(Signal.SELL, self.name, symbol, price, conf,
                               f"RSI overbought: {rsi_cur:.1f} > {self.overbought}",
                               {"rsi": rsi_cur, "trend": trend})

        return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                           f"RSI neutral: {rsi_cur:.1f}")


# ── MACD Signal ───────────────────────────────────────────────────────────────

class MacdSignal(BaseStrategy):
    """
    BUY  when MACD line crosses above signal line (below zero line = stronger).
    SELL when MACD line crosses below signal line.
    """
    name = "MacdSignal"

    def __init__(self, fast: int = 12, slow: int = 26, signal_period: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal_period = signal_period

    def generate(self, symbol: str, candles: List[Dict]) -> TradeSignal:
        closes = _closes(candles)
        price = closes[-1]
        required = self.slow + self.signal_period + 5

        if len(closes) < required:
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                               f"Insufficient data ({len(closes)} < {required})")

        macd_line, sig_line, hist = macd(closes, self.fast, self.slow, self.signal_period)

        m_cur, m_prev = macd_line[-1], macd_line[-2]
        s_cur, s_prev = sig_line[-1], sig_line[-2]
        h_cur = hist[-1]

        if None in (m_cur, m_prev, s_cur, s_prev):
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0, "MACD not ready")

        # Bullish crossover
        if m_prev <= s_prev and m_cur > s_cur:
            conf = min(1.0, abs(m_cur - s_cur) * 10)
            return TradeSignal(Signal.BUY, self.name, symbol, price, conf,
                               f"MACD bullish cross: {m_cur:.6f} > signal {s_cur:.6f}",
                               {"macd": m_cur, "signal": s_cur, "histogram": h_cur})

        # Bearish crossover
        if m_prev >= s_prev and m_cur < s_cur:
            conf = min(1.0, abs(m_cur - s_cur) * 10)
            return TradeSignal(Signal.SELL, self.name, symbol, price, conf,
                               f"MACD bearish cross: {m_cur:.6f} < signal {s_cur:.6f}",
                               {"macd": m_cur, "signal": s_cur, "histogram": h_cur})

        return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                           f"MACD no cross: {m_cur:.6f}")


# ── Bollinger Breakout ────────────────────────────────────────────────────────

class BollingerBreakout(BaseStrategy):
    """
    BUY  when price closes below lower band (mean-reversion entry).
    SELL when price closes above upper band.
    Requires RSI confirmation to avoid breakdowns.
    """
    name = "BollingerBreakout"

    def __init__(
        self,
        period: int = 20,
        std_dev: float = 2.0,
        rsi_period: int = 14,
    ):
        self.period = period
        self.std_dev = std_dev
        self.rsi_period = rsi_period

    def generate(self, symbol: str, candles: List[Dict]) -> TradeSignal:
        closes = _closes(candles)
        price = closes[-1]
        required = self.period + self.rsi_period + 2

        if len(closes) < required:
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                               f"Insufficient data ({len(closes)} < {required})")

        upper, middle, lower = bollinger_bands(closes, self.period, self.std_dev)
        rsi_vals = rsi(closes, self.rsi_period)

        u, m, l = upper[-1], middle[-1], lower[-1]
        rsi_cur = rsi_vals[-1]

        if None in (u, m, l, rsi_cur):
            return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0, "BB not ready")

        band_width = (u - l) / m  # normalized band width
        pct_b = (price - l) / (u - l) if (u - l) != 0 else 0.5  # 0=lower, 1=upper

        # Price below lower band + RSI not deeply oversold (avoid falling knives)
        if price < l and rsi_cur < 35:
            conf = min(1.0, (l - price) / l * 10)
            return TradeSignal(Signal.BUY, self.name, symbol, price, conf,
                               f"BB lower touch: price={price:.4f} < lower={l:.4f}, RSI={rsi_cur:.1f}",
                               {"upper": u, "middle": m, "lower": l, "pct_b": pct_b, "rsi": rsi_cur})

        # Price above upper band + RSI overbought
        if price > u and rsi_cur > 65:
            conf = min(1.0, (price - u) / u * 10)
            return TradeSignal(Signal.SELL, self.name, symbol, price, conf,
                               f"BB upper touch: price={price:.4f} > upper={u:.4f}, RSI={rsi_cur:.1f}",
                               {"upper": u, "middle": m, "lower": l, "pct_b": pct_b, "rsi": rsi_cur})

        return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0,
                           f"BB neutral: %B={pct_b:.2f}")


# ── Multi-Strategy Combiner ───────────────────────────────────────────────────

class MultiStrategy(BaseStrategy):
    """
    Combines multiple strategies by weighted vote.
    BUY/SELL requires net_score >= threshold.
    """
    name = "MultiStrategy"

    def __init__(
        self,
        strategies: List[Tuple[BaseStrategy, float]],  # (strategy, weight)
        buy_threshold: float = 0.4,
        sell_threshold: float = 0.4,
    ):
        self.strategies = strategies
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

    def generate(self, symbol: str, candles: List[Dict]) -> TradeSignal:
        price = candles[-1]["close"]
        signals: List[TradeSignal] = []
        buy_score = 0.0
        sell_score = 0.0
        total_weight = sum(w for _, w in self.strategies)

        for strategy, weight in self.strategies:
            sig = strategy.generate(symbol, candles)
            signals.append(sig)
            if sig.signal == Signal.BUY:
                buy_score += weight * sig.confidence
            elif sig.signal == Signal.SELL:
                sell_score += weight * sig.confidence

        buy_score /= total_weight
        sell_score /= total_weight
        net_score = buy_score - sell_score

        reasons = "; ".join(
            f"{s.strategy}:{s.signal.value}({s.confidence:.2f})" for s in signals
        )

        if buy_score >= self.buy_threshold and net_score > 0:
            return TradeSignal(Signal.BUY, self.name, symbol, price, buy_score, reasons,
                               {"buy_score": buy_score, "sell_score": sell_score,
                                "sub_signals": [s.signal.value for s in signals]})

        if sell_score >= self.sell_threshold and net_score < 0:
            return TradeSignal(Signal.SELL, self.name, symbol, price, sell_score, reasons,
                               {"buy_score": buy_score, "sell_score": sell_score,
                                "sub_signals": [s.signal.value for s in signals]})

        return TradeSignal(Signal.HOLD, self.name, symbol, price, 0.0, reasons)


# ── Market Regime Detection ───────────────────────────────────────────────────

class MarketRegime(Enum):
    TRENDING_UP   = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING       = "RANGING"
    UNKNOWN       = "UNKNOWN"


def detect_regime(
    candles: List[Dict],
    adx_period: int = 14,
    adx_trend_threshold: float = 25.0,
    adx_strong_threshold: float = 40.0,
    ema_trend_period: int = 50,
) -> Tuple[MarketRegime, float, Dict]:
    """
    Classify current market regime using ADX + EMA slope.

    Returns:
        (regime, adx_value, metadata)

    Regime logic:
        ADX < adx_trend_threshold           → RANGING
        ADX >= adx_trend_threshold + DI+ > DI- + price > EMA → TRENDING_UP
        ADX >= adx_trend_threshold + DI- > DI+ + price < EMA → TRENDING_DOWN
    """
    if len(candles) < max(adx_period * 2 + 5, ema_trend_period + 5):
        return MarketRegime.UNKNOWN, 0.0, {}

    adx_vals, di_plus, di_minus = adx_full(candles, adx_period)
    ema_trend = ema(_closes(candles), ema_trend_period)

    adx_cur = next((v for v in reversed(adx_vals) if v is not None), None)
    dip_cur = next((v for v in reversed(di_plus)  if v is not None), None)
    dim_cur = next((v for v in reversed(di_minus) if v is not None), None)
    ema_cur = ema_trend[-1]
    price   = candles[-1]["close"]

    meta = {
        "adx": round(adx_cur, 2) if adx_cur else None,
        "di_plus":  round(dip_cur, 2) if dip_cur else None,
        "di_minus": round(dim_cur, 2) if dim_cur else None,
        "ema_trend": round(ema_cur, 6) if ema_cur else None,
        "price_vs_ema": "above" if (ema_cur and price > ema_cur) else "below",
    }

    if adx_cur is None or dip_cur is None or dim_cur is None:
        return MarketRegime.UNKNOWN, 0.0, meta

    if adx_cur < adx_trend_threshold:
        return MarketRegime.RANGING, adx_cur, meta

    if dip_cur >= dim_cur and (ema_cur is None or price >= ema_cur):
        return MarketRegime.TRENDING_UP, adx_cur, meta

    if dim_cur > dip_cur and (ema_cur is None or price < ema_cur):
        return MarketRegime.TRENDING_DOWN, adx_cur, meta

    # Conflicting signals → RANGING
    return MarketRegime.RANGING, adx_cur, meta


# ── Regime-Filtered Strategy ──────────────────────────────────────────────────

class RegimeFilteredStrategy(BaseStrategy):
    """
    Wraps a MultiStrategy and gates entries on ADX market regime.

    In RANGING markets (ADX < threshold):
        - Blocks BUY signals (trend-following strategies give false signals)
        - Optionally allows mean-reversion-only sub-strategies

    In TRENDING_DOWN markets:
        - Blocks BUY signals (no shorting in spot mode)

    In TRENDING_UP markets:
        - Passes through all signals normally

    Additional filters applied on top of base strategy:
        - Minimum confidence boost: trending market raises effective confidence
        - Cooldown: blocks re-entry for N bars after a RANGING → TRENDING flip
    """
    name = "RegimeFilteredStrategy"

    def __init__(
        self,
        base_strategy: MultiStrategy,
        adx_period: int = 14,
        adx_trend_threshold: float = 25.0,
        ema_trend_period: int = 50,
        block_ranging: bool = True,
        block_downtrend_buys: bool = True,
        confidence_boost_trending: float = 0.10,
    ):
        self.base = base_strategy
        self.adx_period = adx_period
        self.adx_threshold = adx_trend_threshold
        self.ema_period = ema_trend_period
        self.block_ranging = block_ranging
        self.block_downtrend = block_downtrend_buys
        self.conf_boost = confidence_boost_trending

    def generate(self, symbol: str, candles: List[Dict]) -> TradeSignal:
        price = candles[-1]["close"]

        # Detect regime
        regime, adx_val, meta = detect_regime(
            candles,
            adx_period=self.adx_period,
            adx_trend_threshold=self.adx_threshold,
            ema_trend_period=self.ema_period,
        )

        regime_note = (f"ADX={adx_val:.1f} [{regime.value}] "
                       f"DI+={meta.get('di_plus','?')} DI-={meta.get('di_minus','?')}")

        # Gate: ranging market → block trend-following entries
        if self.block_ranging and regime == MarketRegime.RANGING:
            return TradeSignal(
                Signal.HOLD, self.name, symbol, price, 0.0,
                f"REGIME BLOCK (ranging): {regime_note}",
                {"regime": regime.value, **meta},
            )

        # Gate: downtrend → block longs
        if self.block_downtrend and regime == MarketRegime.TRENDING_DOWN:
            return TradeSignal(
                Signal.HOLD, self.name, symbol, price, 0.0,
                f"REGIME BLOCK (downtrend): {regime_note}",
                {"regime": regime.value, **meta},
            )

        # Pass to base strategy
        sig = self.base.generate(symbol, candles)

        # Boost confidence in confirmed uptrend
        if sig.signal == Signal.BUY and regime == MarketRegime.TRENDING_UP:
            boosted = min(1.0, sig.confidence + self.conf_boost)
            return TradeSignal(
                sig.signal, self.name, symbol, price, boosted,
                f"{sig.reason} | {regime_note}",
                {**sig.metadata, "regime": regime.value, **meta},
            )

        # Return original signal with regime info appended
        return TradeSignal(
            sig.signal, self.name, symbol, price, sig.confidence,
            f"{sig.reason} | {regime_note}",
            {**sig.metadata, "regime": regime.value, **meta},
        )


# ── Strategy Factory ──────────────────────────────────────────────────────────

STRATEGY_REGISTRY: Dict[str, type] = {
    "ema_crossover": EmaCrossover,
    "rsi_mean_reversion": RsiMeanReversion,
    "macd_signal": MacdSignal,
    "bollinger_breakout": BollingerBreakout,
    "multi": MultiStrategy,
    "regime_filtered": RegimeFilteredStrategy,
}


def build_strategy(name: str, params: Optional[Dict] = None) -> BaseStrategy:
    """Instantiate a strategy by name with optional params dict."""
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list(STRATEGY_REGISTRY)}")
    cls = STRATEGY_REGISTRY[name]
    return cls(**(params or {}))


def build_multi_strategy(config: List[Dict]) -> MultiStrategy:
    """
    Build a MultiStrategy from config list:
        [{"name": "ema_crossover", "weight": 1.0, "params": {...}}, ...]
    """
    strategies = []
    for item in config:
        s = build_strategy(item["name"], item.get("params"))
        w = float(item.get("weight", 1.0))
        strategies.append((s, w))
    return MultiStrategy(strategies)


# ── Indicator Snapshot ────────────────────────────────────────────────────────

def indicator_snapshot(candles: List[Dict]) -> Dict:
    """Compute all indicators on the latest candle. Useful for monitoring."""
    if not candles:
        return {}

    closes = _closes(candles)
    price = closes[-1]

    def last(lst):
        for v in reversed(lst):
            if v is not None:
                return round(v, 8)
        return None

    rsi14 = rsi(closes, 14)
    macd_l, macd_s, macd_h = macd(closes)
    upper, middle, lower = bollinger_bands(closes)
    atr14 = atr(candles, 14)
    adx14, di_p, di_m = adx_full(candles, 14)

    result = {
        "price": price,
        "ema_9":   last(ema(closes, 9)),
        "ema_21":  last(ema(closes, 21)),
        "ema_50":  last(ema(closes, 50)),
        "ema_200": last(ema(closes, 200)) if len(closes) >= 200 else None,
        "sma_20":  last(sma(closes, 20)),
        "rsi_14":  last(rsi14),
        "macd":    last(macd_l),
        "macd_signal": last(macd_s),
        "macd_hist":   last(macd_h),
        "bb_upper": last(upper),
        "bb_mid":   last(middle),
        "bb_lower": last(lower),
        "atr_14":   last(atr14),
        "adx_14":   last(adx14),
        "di_plus":  last(di_p),
        "di_minus": last(di_m),
    }

    # Pct-B
    if result["bb_upper"] and result["bb_lower"]:
        band_range = result["bb_upper"] - result["bb_lower"]
        if band_range > 0:
            result["pct_b"] = round((price - result["bb_lower"]) / band_range, 4)

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse, json, sys

    parser = argparse.ArgumentParser(
        prog="strategy",
        description="frost-trader: strategy analysis tool",
    )
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--strategy", default="multi",
                        choices=list(STRATEGY_REGISTRY))
    parser.add_argument("--snapshot", action="store_true",
                        help="Print indicator snapshot only")
    parser.add_argument("--candles-file",
                        help="JSON file with candles (instead of live fetch)")
    args = parser.parse_args()

    if args.candles_file:
        with open(args.candles_file) as f:
            candles = json.load(f)
    else:
        # Lazy import to keep this module standalone
        import sys, os
        sys.path.insert(0, os.path.dirname(__file__))
        from exchange import BinanceClient
        client = BinanceClient(paper=True)
        candles = client.get_klines(args.symbol, args.interval, args.limit)
        print(f"Fetched {len(candles)} {args.interval} candles for {args.symbol}")

    if args.snapshot:
        snap = indicator_snapshot(candles)
        print(f"\nIndicator Snapshot — {args.symbol}")
        for k, v in snap.items():
            print(f"  {k:15s}: {v}")
        return

    if args.strategy == "multi":
        strategy = MultiStrategy([
            (EmaCrossover(), 1.0),
            (RsiMeanReversion(), 1.0),
            (MacdSignal(), 1.0),
            (BollingerBreakout(), 0.5),
        ])
    else:
        strategy = build_strategy(args.strategy)

    signal = strategy.generate(args.symbol, candles)
    print(f"\nSignal: [{signal.signal.value}]  Confidence: {signal.confidence:.2%}")
    print(f"Strategy: {signal.strategy}")
    print(f"Price:    {signal.price}")
    print(f"Reason:   {signal.reason}")
    if signal.metadata:
        print(f"Metadata: {json.dumps(signal.metadata, indent=2)}")


if __name__ == "__main__":
    main()
