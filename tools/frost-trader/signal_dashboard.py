#!/usr/bin/env python3
"""
frost-trader: signal_dashboard.py
Multi-layer real-time signal dashboard.

  🐋  WHALE FLOW     — large-wallet accumulation / distribution
  🗣️   SENTIMENT      — Trump / US admin crypto policy model (2025-2026)
  📊  BOLLINGER BB   — squeeze, %B, breakout, bandwidth
  📈  MACD           — crossover, histogram momentum, divergence
  ⚡  COMBINED SCORE — weighted multi-factor composite

Data: TradingView WebSocket → GBM-synthetic fallback (network blocked)

Usage:
    python3 signal_dashboard.py
    python3 signal_dashboard.py --symbols BTC ETH SOL --interval 4h
    python3 signal_dashboard.py --live --refresh 30
    python3 signal_dashboard.py --seed 42 --bars 500
    python3 signal_dashboard.py --no-whale --no-sentiment
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import re
import socket
import ssl
import struct
import sys
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from strategy import (
    macd as calc_macd,
    bollinger_bands,
    obv as calc_obv,
    adx_full,
    detect_regime,
    indicator_snapshot,
    Signal,
    MarketRegime,
)
from market_analysis import generate_candles, MARKET_PARAMS, INTERVAL_HOURS


# ── ANSI color helpers ────────────────────────────────────────────────────────

def _c(t, code): return f"\033[{code}m{t}\033[0m"
GREEN   = lambda t: _c(t, "32")
RED     = lambda t: _c(t, "31")
YELLOW  = lambda t: _c(t, "33")
CYAN    = lambda t: _c(t, "36")
MAGENTA = lambda t: _c(t, "35")
BOLD    = lambda t: _c(t, "1")
DIM     = lambda t: _c(t, "2")
WHITE   = lambda t: _c(t, "97")


# ── TradingView WebSocket Feed ────────────────────────────────────────────────

_TV_HOST    = "data.tradingview.com"
_TV_PATH    = "/socket.io/websocket?from=chart%2F&date=2026_04_04-00_00&type=chart"
_TV_ORIGIN  = "https://www.tradingview.com"
_TV_UA      = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
_TV_IVALS   = {"1m":"1","5m":"5","15m":"15","30m":"30","1h":"60","4h":"240","1d":"D"}
_TV_SYMS    = {
    "BTC": "BINANCE:BTCUSDT", "ETH": "BINANCE:ETHUSDT",
    "SOL": "BINANCE:SOLUSDT", "BNB": "BINANCE:BNBUSDT", "XRP": "BINANCE:XRPUSDT",
}


class TradingViewFeed:
    """
    TradingView WebSocket client (stdlib only).
    Implements the TV chart protocol to fetch live OHLCV candles.
    Gracefully falls back to GBM-synthetic data when the connection fails.
    """

    def __init__(self, timeout: int = 3):
        self.timeout = timeout
        self.source  = "unknown"
        self._sock: Optional[ssl.SSLSocket] = None
        self._connected = False
        self._tv_available: Optional[bool] = None   # cached after first check

    # ── WebSocket plumbing ────────────────────────────────────────────────────

    def connect(self) -> bool:
        try:
            raw = socket.create_connection((_TV_HOST, 443), timeout=self.timeout)
            ctx = ssl.create_default_context()
            self._sock = ctx.wrap_socket(raw, server_hostname=_TV_HOST)
            self._ws_handshake()
            self._connected = True
            return True
        except Exception:
            self._sock = None
            self._connected = False
            return False

    def _ws_handshake(self):
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {_TV_PATH} HTTP/1.1\r\n"
            f"Host: {_TV_HOST}\r\n"
            f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
            f"Origin: {_TV_ORIGIN}\r\nUser-Agent: {_TV_UA}\r\n\r\n"
        )
        self._sock.send(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(1)
            if not chunk:
                raise ConnectionError("Server closed during handshake")
            buf += chunk
        if b"101" not in buf:
            raise ConnectionError(f"WS upgrade failed: {buf[:100]}")

    def _ws_send(self, text: str):
        data = text.encode("utf-8")
        n = len(data)
        mask = os.urandom(4)
        if n < 126:
            hdr = bytes([0x81, 0x80 | n]) + mask
        elif n < 65536:
            hdr = bytes([0x81, 0xFE]) + struct.pack("!H", n) + mask
        else:
            hdr = bytes([0x81, 0xFF]) + struct.pack("!Q", n) + mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self._sock.send(hdr + masked)

    def _ws_recv(self) -> Optional[str]:
        try:
            self._sock.settimeout(self.timeout)
            b0 = self._sock.recv(1)
            if not b0:
                return None
            b1 = self._sock.recv(1)
            if not b1:
                return None
            opcode = b0[0] & 0x0F
            if opcode == 0x8:  # close
                return None
            plen = b1[0] & 0x7F
            if plen == 126:
                plen = struct.unpack("!H", self._sock.recv(2))[0]
            elif plen == 127:
                plen = struct.unpack("!Q", self._sock.recv(8))[0]
            if b1[0] & 0x80:  # masked (server should not mask, but handle it)
                mask_key = self._sock.recv(4)
            payload = b""
            while len(payload) < plen:
                chunk = self._sock.recv(plen - len(payload))
                if not chunk:
                    break
                payload += chunk
            return payload.decode("utf-8", errors="replace")
        except Exception:
            return None

    @staticmethod
    def _parse_tv_frames(raw: str) -> List[dict]:
        """Parse TV multi-message format: ~m~N~m~{json}"""
        parts = re.split(r"~m~\d+~m~", raw)
        out = []
        for p in parts:
            p = p.strip()
            if not p or p.startswith("~h~"):
                continue
            try:
                out.append(json.loads(p))
            except Exception:
                pass
        return out

    @staticmethod
    def _tv_msg(method: str, params: list) -> str:
        body = json.dumps({"m": method, "p": params})
        return f"~m~{len(body)}~m~{body}"

    @staticmethod
    def _rand_session(prefix: str = "cs") -> str:
        import hashlib
        return prefix + "_" + hashlib.md5(os.urandom(8)).hexdigest()[:12]

    # ── Main fetch ────────────────────────────────────────────────────────────

    def _check_tv(self) -> bool:
        """Test TV connectivity once and cache result. Uses threading for hard timeout."""
        if self._tv_available is not None:
            return self._tv_available
        import threading
        result = [False]
        def _try():
            try:
                s = socket.create_connection((_TV_HOST, 443), timeout=2)
                s.close()
                result[0] = True
            except Exception:
                pass
        t = threading.Thread(target=_try, daemon=True)
        t.start()
        t.join(timeout=2.5)   # hard wall-clock limit
        self._tv_available = result[0]
        return self._tv_available

    def get_candles(
        self,
        symbol: str,
        interval: str = "1h",
        n: int = 300,
        seed: Optional[int] = None,
    ) -> Tuple[List[Dict], str]:
        """
        Returns (candles, source) where source is "tradingview" or "synthetic".
        """
        sym_short = symbol.upper().replace("USDT", "")
        tv_sym    = _TV_SYMS.get(sym_short, f"BINANCE:{sym_short}USDT")
        tv_ival   = _TV_IVALS.get(interval, "60")

        if self._check_tv() and self.connect():
            try:
                candles = self._fetch_tv_candles(tv_sym, tv_ival, n)
                if candles:
                    self.source = "tradingview"
                    return candles, "tradingview"
            except Exception:
                pass
            finally:
                self.close()

        # Fallback
        self.source = "synthetic"
        return generate_candles(sym_short, interval, n, seed=seed), "synthetic"

    def _fetch_tv_candles(self, tv_sym: str, tv_ival: str, n: int) -> List[Dict]:
        cs = self._rand_session("cs")
        msgs = [
            self._tv_msg("set_auth_token",      ["unauthorized_user_token"]),
            self._tv_msg("chart_create_session", [cs, ""]),
            self._tv_msg("resolve_symbol",       [cs, "sds_sym_0",
                json.dumps({"symbol": tv_sym, "adjustment": "splits"})]),
            self._tv_msg("create_series",        [cs, "sds_1", "s1", "sds_sym_0", tv_ival, n, ""]),
        ]
        for m in msgs:
            self._ws_send(m)

        candles: List[Dict] = []
        deadline = time.time() + self.timeout * 3
        buf = ""

        while time.time() < deadline:
            chunk = self._ws_recv()
            if chunk is None:
                break
            # Echo heartbeats
            for hb in re.findall(r"~h~\d+", chunk):
                hb_msg = f"~m~{len(hb)}~m~{hb}"
                self._ws_send(hb_msg)
            buf += chunk
            for obj in self._parse_tv_frames(buf):
                buf = ""
                if obj.get("m") == "timescale_update":
                    bars = (obj.get("p", [{}] * 2)[1]
                               .get("sds_1", {})
                               .get("s", []))
                    for bar in bars:
                        v = bar.get("v", [])
                        if len(v) >= 6:
                            ts, o, h, l, c, vol = float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]), float(v[5])
                            candles.append({
                                "open_time":        int(ts * 1000),
                                "open":             o, "high": h, "low": l, "close": c,
                                "volume":           vol,
                                "close_time":       int(ts * 1000) + 3599999,
                                "quote_volume":     vol * c,
                                "trades":           0,
                                "taker_buy_volume": vol * 0.5,
                            })
                    if candles:
                        return candles
        return candles

    def close(self):
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
            self._connected = False



# ── Whale Flow Analyzer ───────────────────────────────────────────────────────

def _slope(values: List[float]) -> float:
    """Linear regression slope."""
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return num / den if den else 0.0


class WhaleFlowAnalyzer:
    """
    Detects large-wallet accumulation / distribution from OHLCV candles.

    Proxy metrics (no on-chain data needed):
    • OBV slope  — rising OBV while price flat/falling = accumulation
    • Taker Buy Ratio (TBR) — taker_buy_volume / volume
    • Absorption ratio — high volume + small candle body = hidden accumulation
    • OBV/price divergence — price ≠ OBV trend direction
    """

    def __init__(self, lookback: int = 30, vol_z_thresh: float = 1.5):
        self.lookback = lookback
        self.vol_z_thresh = vol_z_thresh  # σ above mean = "whale bar"

    def analyze(self, candles: List[Dict]) -> Dict:
        n = min(self.lookback, len(candles))
        recent = candles[-n:]

        # ── OBV ──────────────────────────────────────────────────────────────
        obv_vals = calc_obv(candles)
        obv_recent  = obv_vals[-n:]
        obv_slope   = _slope(obv_recent)
        obv_norm    = abs(obv_recent[-1] - obv_recent[0]) / (max(abs(v) for v in obv_recent) + 1e-9)
        obv_trend   = "UP" if obv_slope > 0 else ("DOWN" if obv_slope < 0 else "FLAT")

        # ── Price slope ───────────────────────────────────────────────────────
        closes      = [c["close"] for c in candles[-n:]]
        price_slope = _slope(closes)

        # ── OBV / price divergence ────────────────────────────────────────────
        if obv_slope > 0 and price_slope < 0:
            divergence = "BULLISH_DIV"   # whales buying the dip
        elif obv_slope < 0 and price_slope > 0:
            divergence = "BEARISH_DIV"   # whales selling the rally
        else:
            divergence = "NONE"

        # ── Taker buy ratio ───────────────────────────────────────────────────
        tbr_vals = []
        for c in recent:
            vol = c.get("volume", 0)
            tbv = c.get("taker_buy_volume", vol * 0.5)
            if vol > 0:
                tbr_vals.append(tbv / vol)
        avg_tbr      = sum(tbr_vals) / len(tbr_vals) if tbr_vals else 0.5
        taker_pressure = avg_tbr - 0.5   # >0 = buyers dominant

        # ── Absorption (high vol + small body) ───────────────────────────────
        vols   = [c["volume"] for c in candles[-n:]]
        v_mean = sum(vols) / len(vols) if vols else 1
        v_std  = math.sqrt(sum((v - v_mean)**2 for v in vols) / max(len(vols)-1, 1))

        absorption_bars = 0
        whale_bars = 0
        for c in recent:
            body = abs(c["close"] - c["open"])
            wick = c["high"] - c["low"]
            vol  = c["volume"]
            z    = (vol - v_mean) / (v_std + 1e-9)
            if z > self.vol_z_thresh:
                whale_bars += 1
                if wick > 0 and body / wick < 0.35:  # small body = absorption
                    absorption_bars += 1

        whale_bars_pct = whale_bars / max(n, 1)

        # ── Composite score [-1, +1] ──────────────────────────────────────────
        # OBV component: normalised direction
        obv_score = max(-1.0, min(1.0, obv_slope / (v_mean + 1e-9) * 5))
        # TBR component
        tbr_score = taker_pressure * 2.0   # maps [+0/-0.5] → [+1/-1]
        # Absorption: positive signal (whales absorbing selling)
        abs_score = (absorption_bars / max(whale_bars, 1)) * 0.5 if whale_bars > 0 else 0.0
        # Divergence component
        div_score = 0.3 if divergence == "BULLISH_DIV" else (-0.3 if divergence == "BEARISH_DIV" else 0.0)

        score = max(-1.0, min(1.0,
            obv_score * 0.40 +
            tbr_score * 0.30 +
            abs_score * 0.15 +
            div_score * 0.15
        ))

        if score > 0.25:
            regime = "ACCUMULATING"
        elif score < -0.25:
            regime = "DISTRIBUTING"
        elif abs(score) < 0.10:
            regime = "NEUTRAL"
        else:
            regime = "MIXED"

        return {
            "score":          round(score, 3),
            "regime":         regime,
            "obv_trend":      obv_trend,
            "divergence":     divergence,
            "taker_pressure": round(taker_pressure, 3),
            "whale_bars_pct": round(whale_bars_pct, 3),
            "avg_tbr":        round(avg_tbr, 3),
        }



# ── Political Sentiment Model ─────────────────────────────────────────────────

TRUMP_EVENTS = [
    # (date_str, impact_score, description)
    ("2025-01-20", +0.25, "Trump就職 + Day-1加密行政令簽署"),
    ("2025-03-06", +0.35, "戰略比特幣儲備行政令（SBR）"),
    ("2025-03-07", +0.15, "白宮加密峰會 — BTC正式納入SBR"),
    ("2025-05-15", +0.10, "親加密SEC主席獲確認"),
    ("2025-07-01", +0.08, "GENIUS穩定幣法案框架通過"),
    ("2025-08-20", +0.07, "財政部Q2 BTC採購執行"),
    ("2025-11-10", +0.05, "DeFi去監管行政備忘錄"),
    ("2026-01-15", +0.04, "財政部Q4 BTC採購執行"),
    ("2026-03-01", +0.06, "SBR擴張授權 — 額外2萬枚BTC"),
    ("2026-04-02", -0.08, "川普關稅公告 → 全球風險資產拋售"),
    ("2026-04-03", -0.03, "市場持續下行 — 宏觀不確定性"),
]

_BASE_SCORE  = 0.52   # net-positive 2026 crypto policy environment
_DECAY_DAYS  = 60.0   # half-life ~60 days for event relevance
_NOISE_AMP   = 0.08   # ±8% synthetic news-cycle oscillation


class PoliticalSentimentModel:
    """
    Models the Trump / US administration crypto policy sentiment.
    Uses time-decayed historical events + synthetic news-cycle noise.
    """

    def __init__(self, as_of: Optional[datetime] = None):
        self.as_of = as_of or datetime.now(tz=timezone.utc)

    def get_score(self) -> float:
        """Composite sentiment score in [-1, +1]."""
        total_w = 0.0
        total_s = 0.0
        for date_str, impact, _ in TRUMP_EVENTS:
            event_dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            days_ago = (self.as_of - event_dt).total_seconds() / 86400
            if days_ago < 0:
                continue   # future events
            w = math.exp(-days_ago / _DECAY_DAYS)
            total_w += w
            total_s += impact * w

        if total_w == 0:
            base_delta = 0.0
        else:
            base_delta = total_s / total_w

        # Synthetic news-cycle noise: sinusoidal with 7-day period
        days_epoch = (self.as_of - datetime(2026, 1, 1, tzinfo=timezone.utc)).days
        noise = _NOISE_AMP * math.sin(2 * math.pi * days_epoch / 7.0)

        score = _BASE_SCORE + base_delta * 0.5 + noise
        return max(-1.0, min(1.0, score))

    def get_stance(self, score: float) -> str:
        if score > 0.6:  return "🚀 VERY BULLISH"
        if score > 0.3:  return "🟢 BULLISH"
        if score > 0.0:  return "🟡 MILD BULLISH"
        if score > -0.3: return "🟠 MILD BEARISH"
        if score > -0.6: return "🔴 BEARISH"
        return "💀 VERY BEARISH"

    def get_trend(self) -> str:
        """Compare current score vs 7 days ago."""
        past = PoliticalSentimentModel(self.as_of - timedelta(days=7))
        diff = self.get_score() - past.get_score()
        if diff > 0.02:  return "RISING  ↑"
        if diff < -0.02: return "FALLING ↓"
        return "STABLE  →"

    def get_events_display(self, n: int = 5) -> List[Tuple[str, float, str]]:
        """Return n most recent/impactful events for display."""
        visible = []
        for date_str, impact, desc in TRUMP_EVENTS:
            event_dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if event_dt <= self.as_of:
                days_ago = (self.as_of - event_dt).days
                visible.append((date_str, impact, desc, days_ago))
        # Sort by days_ago ascending (most recent first)
        visible.sort(key=lambda x: x[3])
        return [(d, imp, desc) for d, imp, desc, _ in visible[:n]]

    def get_forecast(self) -> str:
        score = self.get_score()
        if score > 0.5:
            return "BTC 90天政策順風估計：+8% 至 +20%"
        if score > 0.2:
            return "BTC 90天政策順風估計：+3% 至 +10%"
        if score > 0.0:
            return "BTC 90天政策影響：中性至輕微正面"
        if score > -0.3:
            return "BTC 90天政策阻力：-3% 至 -8%"
        return "BTC 90天政策阻力：-8% 至 -20%"



# ── BB + MACD Analysis ────────────────────────────────────────────────────────

def analyze_bb(candles: List[Dict], period: int = 20) -> Dict:
    closes = [c["close"] for c in candles]
    upper_l, mid_l, lower_l = bollinger_bands(closes, period)

    price  = closes[-1]
    upper  = next((v for v in reversed(upper_l) if v is not None), None)
    mid    = next((v for v in reversed(mid_l)   if v is not None), None)
    lower  = next((v for v in reversed(lower_l) if v is not None), None)

    if upper is None or lower is None or mid is None:
        return {"pct_b": 0.5, "bandwidth": 0.0, "squeeze": False,
                "status": "N/A", "signal": 0.0}

    band_range = upper - lower
    pct_b  = (price - lower) / band_range if band_range > 0 else 0.5
    bw     = band_range / mid if mid > 0 else 0.0

    # 20-bar average bandwidth for squeeze detection
    bws = []
    for i in range(max(0, len(closes)-20), len(closes)):
        if upper_l[i] and mid_l[i] and lower_l[i] and mid_l[i] > 0:
            bws.append((upper_l[i] - lower_l[i]) / mid_l[i])
    avg_bw  = sum(bws) / len(bws) if bws else bw
    squeeze = bw < avg_bw * 0.7

    if pct_b > 1.0:   status = "⚡突破上軌"
    elif pct_b > 0.8:  status = "上軌區 ▲"
    elif pct_b < 0.0:  status = "⚡跌破下軌"
    elif pct_b < 0.2:  status = "下軌區 ▼"
    else:              status = "中軌"

    if squeeze:        status = "🔵SQUEEZE " + status

    # Signal score: BB in upper zone = bullish (+), lower = bearish (-)
    bb_signal = (pct_b - 0.5) * 2.0   # maps [0,1] → [-1,+1]
    bb_signal = max(-1.0, min(1.0, bb_signal))

    return {
        "pct_b":     round(pct_b, 3),
        "bandwidth": round(bw, 4),
        "squeeze":   squeeze,
        "status":    status,
        "signal":    round(bb_signal, 3),
        "upper":     upper,
        "mid":       mid,
        "lower":     lower,
    }


def analyze_macd(candles: List[Dict]) -> Dict:
    closes = [c["close"] for c in candles]
    ml, sl, hl = calc_macd(closes)

    # Get last 5 histogram values
    hist_vals = [v for v in hl if v is not None][-5:]
    hist      = hist_vals[-1] if hist_vals else None
    hist_prev = hist_vals[-2] if len(hist_vals) >= 2 else None

    if hist is None:
        return {"hist": None, "signal_str": "N/A", "signal": 0.0,
                "crossover": False, "momentum": "─", "macd_line": None}

    # Crossover: histogram changed sign in last 3 bars
    crossover = False
    if len(hist_vals) >= 2:
        signs = [1 if v >= 0 else -1 for v in hist_vals[-3:]]
        if len(set(signs)) > 1:
            crossover = True

    # Momentum: histogram growing or shrinking
    if hist_prev is not None:
        if abs(hist) > abs(hist_prev):
            momentum = "▲ 增強"
        else:
            momentum = "▼ 減弱"
    else:
        momentum = "─"

    # Zero-line position
    above_zero = hist > 0

    if crossover and above_zero:
        signal_str = "看漲交叉 ✓"
    elif crossover and not above_zero:
        signal_str = "看跌交叉 ✗"
    elif above_zero and "增強" in momentum:
        signal_str = "看漲 ↑"
    elif not above_zero and "增強" in momentum:
        signal_str = "看跌 ↓"
    elif above_zero:
        signal_str = "看漲 ─"
    else:
        signal_str = "看跌 ─"

    # Signal score: positive hist = +, negative = -
    macd_line = next((v for v in reversed(ml) if v is not None), None)
    norm_factor = abs(closes[-1]) * 0.001 + 1e-9
    macd_score = max(-1.0, min(1.0, hist / norm_factor))
    if crossover:
        macd_score *= 1.3
    macd_score = max(-1.0, min(1.0, macd_score))

    return {
        "hist":       round(hist, 6),
        "signal_str": signal_str,
        "signal":     round(macd_score, 3),
        "crossover":  crossover,
        "momentum":   momentum,
        "macd_line":  macd_line,
    }



# ── Signal Dashboard ──────────────────────────────────────────────────────────

def _score_bar(score: float, width: int = 12) -> str:
    """ASCII bar from -1 to +1, center = 0."""
    mid  = width // 2
    pos  = int((score + 1.0) / 2.0 * width)
    pos  = max(0, min(width, pos))
    bar  = ["░"] * width
    if pos > mid:
        for i in range(mid, pos):
            bar[i] = "▓"
    elif pos < mid:
        for i in range(pos, mid):
            bar[i] = "▓"
    bar[mid] = "│"
    return "[" + "".join(bar) + "]"


def _signal_label(score: float) -> str:
    if score > 0.5:   return GREEN(BOLD("🚀 STRONG BUY"))
    if score > 0.2:   return GREEN("🟢 BUY")
    if score > -0.2:  return WHITE("⚪ HOLD")
    if score > -0.5:  return RED("🔴 SELL")
    return RED(BOLD("💀 STRONG SELL"))


def _score_str(s: float) -> str:
    sign = "+" if s >= 0 else ""
    txt  = f"{sign}{s:.2f}"
    return GREEN(txt) if s >= 0 else RED(txt)


class SignalDashboard:
    """
    Orchestrates all signal layers and prints a rich terminal dashboard.
    """

    W = 72  # display width

    def __init__(self, tv_timeout: int = 5):
        self.feed    = TradingViewFeed(timeout=tv_timeout)
        self.whale   = WhaleFlowAnalyzer(lookback=30)
        self.pol     = PoliticalSentimentModel()

    def run(
        self,
        symbols: List[str],
        interval: str = "1h",
        bars: int = 400,
        seed: Optional[int] = None,
        show_whale: bool = True,
        show_sentiment: bool = True,
    ):
        now = datetime.now(tz=timezone.utc)
        self.pol = PoliticalSentimentModel(as_of=now)

        # ── Fetch candles and compute all signals ─────────────────────────────
        all_data = []
        data_source = "synthetic"
        for sym in symbols:
            sym_short = sym.upper().replace("USDT", "")
            candles, src = self.feed.get_candles(sym_short, interval, bars, seed=seed)
            if src == "tradingview":
                data_source = "tradingview"

            # Scale entire candle series so the last close equals the real market price.
            # Preserves all relative price movements (ratios intact) while anchoring
            # the current price to the WebSearch-sourced real market price.
            if src == "synthetic" and candles:
                real_price = MARKET_PARAMS.get(sym_short, {}).get("price")
                if real_price and candles[-1]["close"]:
                    ratio = real_price / candles[-1]["close"]
                    for c in candles:
                        c["open"]   = round(c["open"]   * ratio, 8)
                        c["high"]   = round(c["high"]   * ratio, 8)
                        c["low"]    = round(c["low"]    * ratio, 8)
                        c["close"]  = round(c["close"]  * ratio, 8)

            snap      = indicator_snapshot(candles)
            regime, adx_val, _ = detect_regime(candles, adx_trend_threshold=18.0)
            whale_r   = self.whale.analyze(candles) if show_whale else {}
            bb_r      = analyze_bb(candles)
            macd_r    = analyze_macd(candles)

            # Technical signal score from RSI + EMAs
            rsi = snap.get("rsi_14") or 50.0
            ema9  = snap.get("ema_9")  or snap["price"]
            ema21 = snap.get("ema_21") or snap["price"]
            ema50 = snap.get("ema_50") or snap["price"]

            # EMA trend score
            if ema9 > ema21 > ema50:    ema_score =  0.6
            elif ema9 < ema21 < ema50:  ema_score = -0.6
            else:                        ema_score = (ema9 - ema21) / (snap["price"] * 0.01 + 1e-9)
            ema_score = max(-1.0, min(1.0, ema_score))

            # RSI score
            rsi_score = (50 - rsi) / 50.0   # oversold → positive, overbought → negative
            rsi_score = max(-1.0, min(1.0, rsi_score))

            tech_score = max(-1.0, min(1.0, ema_score * 0.6 + rsi_score * 0.4))

            # Sentiment score (same for all symbols)
            sent_score = self.pol.get_score()

            # Combined weighted score
            whale_score = whale_r.get("score", 0.0) if show_whale else 0.0
            bb_score    = bb_r["signal"]
            m_score     = macd_r["signal"]

            if show_whale and show_sentiment:
                combined = (
                    tech_score  * 0.35 +
                    whale_score * 0.25 +
                    sent_score  * 0.15 +
                    bb_score    * 0.15 +
                    m_score     * 0.10
                )
            elif show_whale:
                combined = tech_score*0.40 + whale_score*0.30 + bb_score*0.17 + m_score*0.13
            elif show_sentiment:
                combined = tech_score*0.45 + sent_score*0.20 + bb_score*0.20 + m_score*0.15
            else:
                combined = tech_score*0.50 + bb_score*0.30 + m_score*0.20

            combined = max(-1.0, min(1.0, combined))

            all_data.append({
                "symbol":   sym.upper() if sym.upper().endswith("USDT") else sym.upper()+"USDT",
                "candles":  candles,
                "snap":     snap,
                "regime":   regime,
                "adx":      adx_val,
                "whale":    whale_r,
                "bb":       bb_r,
                "macd":     macd_r,
                "tech":     round(tech_score, 3),
                "sent":     round(sent_score, 3),
                "combined": round(combined, 3),
            })

        # ── Print header ──────────────────────────────────────────────────────
        src_tag = CYAN("[TRADINGVIEW LIVE]") if data_source == "tradingview" else DIM("[SYNTHETIC]")
        now_str = now.strftime("%Y-%m-%d %H:%M UTC")
        print()
        print(BOLD("═" * self.W))
        print(BOLD(f"  🧊 frost-trader  │  SIGNAL DASHBOARD  │  {now_str}  {src_tag}"))
        ivl_hrs = INTERVAL_HOURS.get(interval, 1.0) * bars
        print(f"  Symbols: {', '.join(d['symbol'] for d in all_data)}  │  {interval}  │  {bars}根  ({ivl_hrs:.0f}h / {ivl_hrs/24:.1f}d)")
        print(BOLD("═" * self.W))

        # ── Whale Flow Panel ──────────────────────────────────────────────────
        if show_whale:
            print()
            print(BOLD(f"  🐋  WHALE FLOW ANALYSIS"))
            print("─" * self.W)
            for d in all_data:
                w = d["whale"]
                score  = w.get("score", 0.0)
                regime = w.get("regime", "N/A")
                bar    = _score_bar(score, 10)
                obv_t  = w.get("obv_trend", "─")
                tbr    = w.get("avg_tbr", 0.5)
                wp     = w.get("whale_bars_pct", 0.0)
                div    = w.get("divergence", "NONE")

                obv_arrow  = GREEN("↑") if obv_t == "UP" else (RED("↓") if obv_t == "DOWN" else "─")
                score_col  = GREEN(f"{score:+.3f}") if score >= 0 else RED(f"{score:+.3f}")
                regime_col = (GREEN(regime) if regime == "ACCUMULATING" else
                              RED(regime) if regime == "DISTRIBUTING" else
                              YELLOW(regime))

                print(f"  {BOLD(d['symbol']):<14}  score={score_col}  {bar}  {regime_col}")
                print(f"   OBV{obv_arrow}  TBR={tbr:.0%}  whale-bars={wp:.0%}  ", end="")
                if div == "BULLISH_DIV":
                    print(GREEN("✓ 看漲背離：OBV↑ 價格落後"))
                elif div == "BEARISH_DIV":
                    print(RED("⚠ 看跌背離：OBV↓ 價格虛高"))
                else:
                    print("背離：無")

        # ── Political Sentiment Panel ─────────────────────────────────────────
        if show_sentiment:
            print()
            print(BOLD(f"  🗣️  POLITICAL SENTIMENT（川普 / 美政府加密政策）"))
            print("─" * self.W)
            s = self.pol.get_score()
            stance = self.pol.get_stance(s)
            trend  = self.pol.get_trend()
            s_col  = GREEN(f"{s:+.3f}") if s >= 0 else RED(f"{s:+.3f}")
            print(f"  整體立場  : {stance}  (score: {s_col})")
            print(f"  趨勢      : {trend}")
            print(f"  預測      : {self.pol.get_forecast()}")
            print(f"  ─{'─'*60}")
            print(f"  重大事件（最近5筆）:")
            for date_str, impact, desc in self.pol.get_events_display(5):
                icon = "★" if impact > 0 else "⚠"
                imp_str = GREEN(f"{impact:+.2f}") if impact >= 0 else RED(f"{impact:+.2f}")
                print(f"    {icon} [{date_str}]  {desc:<36}  impact={imp_str}")
            print(f"  ─{'─'*60}")
            print(f"  ⚠  注：模型基於已知政策時間軸。X/新聞即時饋送不可用（代理封鎖）。")

        # ── BB + MACD Panel ───────────────────────────────────────────────────
        print()
        print(BOLD(f"  📊  BOLLINGER BANDS + MACD（{interval}）"))
        print("─" * self.W)
        print(f"  {'Symbol':<12}  {'Price':>12}  {'BB %B':>6}  {'BB狀態':<18}  {'MACD直方':>10}  {'MACD訊號':<16}")
        print(f"  {'─'*12}  {'─'*12}  {'─'*6}  {'─'*18}  {'─'*10}  {'─'*16}")

        for d in all_data:
            price  = d["snap"]["price"]
            bb     = d["bb"]
            mc     = d["macd"]
            pct_b  = bb["pct_b"]
            hist   = mc["hist"]

            pct_b_col = (GREEN if pct_b > 0.8 else (RED if pct_b < 0.2 else WHITE))(f"{pct_b:.3f}")
            hist_col  = (GREEN(f"{hist:+.5f}") if hist and hist >= 0 else RED(f"{hist:+.5f}")) if hist else DIM("N/A")
            macd_sig  = mc["signal_str"]
            macd_col  = GREEN(macd_sig) if "看漲" in macd_sig else (RED(macd_sig) if "看跌" in macd_sig else macd_sig)

            print(f"  {BOLD(d['symbol']):<14}  ${price:>10,.2f}  {pct_b_col}  {bb['status']:<18}  {hist_col}  {macd_col}")

        # ── Combined Score Table ──────────────────────────────────────────────
        print()
        print(BOLD(f"  ⚡  COMBINED SIGNAL SCORE"))
        print("─" * self.W)

        cols = "技術" if not show_whale and not show_sentiment else (
            "技術   巨鯨   情緒   BB    MACD" if show_whale and show_sentiment else
            ("技術   巨鯨   BB    MACD" if show_whale else "技術   情緒   BB    MACD")
        )
        print(f"  {'Symbol':<12}  {cols}   SCORE    訊號")
        print(f"  {'─'*12}  {'─'*5}  {'─'*5}  {'─'*5}  {'─'*5}  {'─'*5}  {'─'*7}  {'─'*18}")

        for d in all_data:
            parts = [_score_str(d["tech"])]
            if show_whale:    parts.append(_score_str(d["whale"].get("score", 0.0)))
            if show_sentiment: parts.append(_score_str(d["sent"]))
            parts.append(_score_str(d["bb"]["signal"]))
            parts.append(_score_str(d["macd"]["signal"]))
            score_col = _score_str(d["combined"])
            label     = _signal_label(d["combined"])
            row = "  ".join(parts)
            print(f"  {BOLD(d['symbol']):<14}  {row}   {score_col}  {label}")

        print()
        print(BOLD("  " + "─"*60))
        print(f"  ● STRONG BUY > +0.50   ● BUY +0.20 – +0.50   ● HOLD ±0.20")
        print(f"  ● SELL -0.20 – -0.50   ● STRONG SELL < -0.50")
        print(BOLD("═" * self.W))
        print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="signal_dashboard",
        description="frost-trader multi-layer signal dashboard",
    )
    parser.add_argument("--symbols", nargs="+",
                        default=["BTC","ETH","SOL","BNB","XRP"])
    parser.add_argument("--interval", default="1h",
                        choices=list(INTERVAL_HOURS.keys()))
    parser.add_argument("--bars",    type=int,   default=400)
    parser.add_argument("--seed",    type=int,   default=None)
    parser.add_argument("--live",    action="store_true",
                        help="Continuous live-refresh mode")
    parser.add_argument("--refresh", type=int,   default=30,
                        help="Seconds between refreshes in --live mode")
    parser.add_argument("--no-whale",     action="store_true")
    parser.add_argument("--no-sentiment", action="store_true")
    args = parser.parse_args()

    dashboard = SignalDashboard(tv_timeout=5)
    run_kwargs = dict(
        symbols       = args.symbols,
        interval      = args.interval,
        bars          = args.bars,
        seed          = args.seed,
        show_whale    = not args.no_whale,
        show_sentiment= not args.no_sentiment,
    )

    if args.live:
        try:
            while True:
                os.system("clear")
                dashboard.run(**run_kwargs)
                for remaining in range(args.refresh, 0, -1):
                    print(f"\r  ⏱  下次更新：{remaining:3d}s 後  │  Ctrl+C 退出", end="", flush=True)
                    time.sleep(1)
                print()
        except KeyboardInterrupt:
            print("\n\n  已退出即時模式。")
    else:
        dashboard.run(**run_kwargs)


if __name__ == "__main__":
    main()
