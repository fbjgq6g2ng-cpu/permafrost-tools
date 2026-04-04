#!/usr/bin/env python3
"""
frost-trader: exchange.py
Binance REST API client — pure Python stdlib, no external dependencies.

Supports:
  - Spot trading (BUY/SELL market & limit orders)
  - Account balance queries
  - OHLCV candlestick data
  - Order book, ticker, recent trades
  - Open/cancel orders, order history
  - Paper trading mode (no real orders sent)
"""

import hashlib
import hmac
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ── Constants ────────────────────────────────────────────────────────────────

BINANCE_BASE = "https://api.binance.com"
BINANCE_TESTNET = "https://testnet.binance.vision"

KLINE_INTERVALS = {
    "1m", "3m", "5m", "15m", "30m",
    "1h", "2h", "4h", "6h", "8h", "12h",
    "1d", "3d", "1w", "1M",
}

ORDER_SIDE_BUY = "BUY"
ORDER_SIDE_SELL = "SELL"
ORDER_TYPE_MARKET = "MARKET"
ORDER_TYPE_LIMIT = "LIMIT"
ORDER_TYPE_STOP_LOSS_LIMIT = "STOP_LOSS_LIMIT"
ORDER_TYPE_TAKE_PROFIT_LIMIT = "TAKE_PROFIT_LIMIT"


# ── Exceptions ───────────────────────────────────────────────────────────────

class ExchangeError(Exception):
    """Base exception for exchange errors."""
    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code


class RateLimitError(ExchangeError):
    """HTTP 429 — slow down."""


class AuthError(ExchangeError):
    """API key / signature issues."""


class InsufficientFundsError(ExchangeError):
    """Not enough balance to place order."""


class OrderNotFoundError(ExchangeError):
    """Order ID doesn't exist."""


# ── Helpers ──────────────────────────────────────────────────────────────────

def _ts_ms() -> int:
    return int(time.time() * 1000)


def _sign(secret: str, query_string: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        query_string.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _parse_error(body: bytes, status: int) -> ExchangeError:
    try:
        data = json.loads(body)
        msg = data.get("msg", body.decode())
        code = int(data.get("code", status))
    except Exception:
        msg = body.decode(errors="replace")
        code = status

    if status == 429 or code == -1003:
        return RateLimitError(msg, code)
    if code in (-2014, -2015, -1022):
        return AuthError(msg, code)
    if code == -2010:
        return InsufficientFundsError(msg, code)
    if code == -2011:
        return OrderNotFoundError(msg, code)
    return ExchangeError(msg, code)


# ── Client ───────────────────────────────────────────────────────────────────

class BinanceClient:
    """
    Thin Binance REST client.

    Usage:
        client = BinanceClient(api_key="...", api_secret="...", paper=False)
        price  = client.get_price("BTCUSDT")
        candles = client.get_klines("BTCUSDT", "1h", limit=200)
        order  = client.market_buy("BTCUSDT", quote_qty=100)
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        paper: bool = True,
        testnet: bool = False,
        recv_window: int = 5000,
        timeout: int = 10,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.paper = paper
        self.base_url = BINANCE_TESTNET if testnet else BINANCE_BASE
        self.recv_window = recv_window
        self.timeout = timeout
        self._request_count = 0
        self._last_weight_reset = time.time()
        self._used_weight = 0

    # ── Low-level HTTP ────────────────────────────────────────────────────────

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        signed: bool = False,
        weight: int = 1,
    ) -> Any:
        params = params or {}

        if signed:
            params["timestamp"] = _ts_ms()
            params["recvWindow"] = self.recv_window
            qs = urllib.parse.urlencode(params)
            params["signature"] = _sign(self.api_secret, qs)

        qs = urllib.parse.urlencode(params) if params else ""
        url = f"{self.base_url}{endpoint}"
        if method == "GET" and qs:
            url = f"{url}?{qs}"

        data = qs.encode() if method != "GET" and qs else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("X-MBX-APIKEY", self.api_key)
        if data:
            req.add_header("Content-Type", "application/x-www-form-urlencoded")

        self._request_count += 1
        self._used_weight += weight

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read()
            raise _parse_error(body, e.code) from None
        except urllib.error.URLError as e:
            raise ExchangeError(f"Network error: {e.reason}") from None

    def _get(self, endpoint: str, params=None, signed=False, weight=1):
        return self._request("GET", endpoint, params, signed, weight)

    def _post(self, endpoint: str, params=None, signed=True, weight=1):
        return self._request("POST", endpoint, params, signed, weight)

    def _delete(self, endpoint: str, params=None, signed=True, weight=1):
        return self._request("DELETE", endpoint, params, signed, weight)

    # ── Market Data ───────────────────────────────────────────────────────────

    def ping(self) -> bool:
        """Check connectivity."""
        self._get("/api/v3/ping")
        return True

    def get_server_time(self) -> int:
        """Server time in milliseconds."""
        return self._get("/api/v3/time")["serverTime"]

    def get_exchange_info(self, symbol: Optional[str] = None) -> Dict:
        """Symbol trading rules and filters."""
        params = {"symbol": symbol} if symbol else {}
        return self._get("/api/v3/exchangeInfo", params, weight=10)

    def get_price(self, symbol: str) -> float:
        """Latest price for a symbol."""
        data = self._get("/api/v3/ticker/price", {"symbol": symbol})
        return float(data["price"])

    def get_ticker_24h(self, symbol: str) -> Dict:
        """24-hour rolling window stats."""
        return self._get("/api/v3/ticker/24hr", {"symbol": symbol}, weight=1)

    def get_orderbook(self, symbol: str, limit: int = 20) -> Dict:
        """Order book depth. Returns {bids: [[price, qty], ...], asks: [...]}."""
        raw = self._get("/api/v3/depth", {"symbol": symbol, "limit": limit})
        return {
            "bids": [[float(p), float(q)] for p, q in raw["bids"]],
            "asks": [[float(p), float(q)] for p, q in raw["asks"]],
            "last_update_id": raw["lastUpdateId"],
        }

    def get_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> List[Dict]:
        """
        OHLCV candlestick data.

        Returns list of dicts:
            {open_time, open, high, low, close, volume,
             close_time, quote_volume, trades, taker_buy_volume}
        """
        if interval not in KLINE_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Valid: {KLINE_INTERVALS}")
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be 1–1000")

        params: Dict[str, Any] = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
        }
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time

        raw = self._get("/api/v3/klines", params, weight=1)
        return [
            {
                "open_time": int(k[0]),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "close_time": int(k[6]),
                "quote_volume": float(k[7]),
                "trades": int(k[8]),
                "taker_buy_volume": float(k[9]),
            }
            for k in raw
        ]

    def get_klines_bulk(
        self,
        symbol: str,
        interval: str,
        total: int = 1000,
    ) -> List[Dict]:
        """Fetch more than 1000 candles by paginating."""
        all_candles: List[Dict] = []
        end_time = None

        while len(all_candles) < total:
            batch = min(1000, total - len(all_candles))
            candles = self.get_klines(symbol, interval, limit=batch, end_time=end_time)
            if not candles:
                break
            all_candles = candles + all_candles
            end_time = candles[0]["open_time"] - 1
            if len(candles) < batch:
                break
            time.sleep(0.1)  # rate-limit courtesy

        return all_candles

    def get_recent_trades(self, symbol: str, limit: int = 50) -> List[Dict]:
        """Most recent trades."""
        raw = self._get("/api/v3/trades", {"symbol": symbol, "limit": limit})
        return [
            {
                "id": t["id"],
                "price": float(t["price"]),
                "qty": float(t["qty"]),
                "time": t["time"],
                "is_buyer_maker": t["isBuyerMaker"],
            }
            for t in raw
        ]

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account(self) -> Dict:
        """Full account info including balances."""
        return self._get("/api/v3/account", signed=True, weight=10)

    def get_balances(self) -> Dict[str, Dict[str, float]]:
        """
        Non-zero balances only.
        Returns {asset: {free: float, locked: float, total: float}}
        """
        account = self.get_account()
        result = {}
        for b in account["balances"]:
            free = float(b["free"])
            locked = float(b["locked"])
            if free + locked > 0:
                result[b["asset"]] = {
                    "free": free,
                    "locked": locked,
                    "total": free + locked,
                }
        return result

    def get_asset_balance(self, asset: str) -> Dict[str, float]:
        """Balance for a single asset."""
        balances = self.get_balances()
        return balances.get(asset, {"free": 0.0, "locked": 0.0, "total": 0.0})

    # ── Orders ────────────────────────────────────────────────────────────────

    def _place_order(self, params: Dict) -> Dict:
        """Internal order placement with paper trading bypass."""
        if self.paper:
            return self._simulate_order(params)
        return self._post("/api/v3/order", params)

    def _simulate_order(self, params: Dict) -> Dict:
        """Generate a fake order response for paper trading."""
        symbol = params.get("symbol", "UNKNOWN")
        try:
            price = self.get_price(symbol)
        except Exception:
            price = 0.0

        qty = float(params.get("quantity", 0))
        quote_qty = float(params.get("quoteOrderQty", 0))
        if quote_qty and not qty:
            qty = round(quote_qty / price, 8) if price else 0

        fills_price = float(params.get("price", price)) or price
        order_id = int(time.time() * 1000)

        return {
            "symbol": symbol,
            "orderId": order_id,
            "clientOrderId": f"paper_{order_id}",
            "transactTime": _ts_ms(),
            "price": str(fills_price),
            "origQty": str(qty),
            "executedQty": str(qty),
            "status": "FILLED",
            "type": params.get("type", ORDER_TYPE_MARKET),
            "side": params.get("side", ORDER_SIDE_BUY),
            "fills": [
                {
                    "price": str(fills_price),
                    "qty": str(qty),
                    "commission": str(round(qty * 0.001, 8)),
                    "commissionAsset": symbol[-4:] if len(symbol) > 4 else "USDT",
                    "tradeId": order_id,
                }
            ],
            "_paper": True,
        }

    def market_buy(
        self,
        symbol: str,
        quantity: Optional[float] = None,
        quote_qty: Optional[float] = None,
    ) -> Dict:
        """
        Market BUY order.
        Specify either `quantity` (base asset) or `quote_qty` (e.g. USDT to spend).
        """
        if quantity is None and quote_qty is None:
            raise ValueError("Specify either quantity or quote_qty")
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": ORDER_SIDE_BUY,
            "type": ORDER_TYPE_MARKET,
        }
        if quantity is not None:
            params["quantity"] = quantity
        else:
            params["quoteOrderQty"] = quote_qty
        return self._place_order(params)

    def market_sell(
        self,
        symbol: str,
        quantity: float,
    ) -> Dict:
        """Market SELL order."""
        params = {
            "symbol": symbol,
            "side": ORDER_SIDE_SELL,
            "type": ORDER_TYPE_MARKET,
            "quantity": quantity,
        }
        return self._place_order(params)

    def limit_buy(
        self,
        symbol: str,
        quantity: float,
        price: float,
        time_in_force: str = "GTC",
    ) -> Dict:
        """Limit BUY order."""
        params = {
            "symbol": symbol,
            "side": ORDER_SIDE_BUY,
            "type": ORDER_TYPE_LIMIT,
            "timeInForce": time_in_force,
            "quantity": quantity,
            "price": price,
        }
        return self._place_order(params)

    def limit_sell(
        self,
        symbol: str,
        quantity: float,
        price: float,
        time_in_force: str = "GTC",
    ) -> Dict:
        """Limit SELL order."""
        params = {
            "symbol": symbol,
            "side": ORDER_SIDE_SELL,
            "type": ORDER_TYPE_LIMIT,
            "timeInForce": time_in_force,
            "quantity": quantity,
            "price": price,
        }
        return self._place_order(params)

    def stop_loss_limit(
        self,
        symbol: str,
        quantity: float,
        stop_price: float,
        price: float,
        time_in_force: str = "GTC",
    ) -> Dict:
        """Stop-loss limit SELL order."""
        params = {
            "symbol": symbol,
            "side": ORDER_SIDE_SELL,
            "type": ORDER_TYPE_STOP_LOSS_LIMIT,
            "timeInForce": time_in_force,
            "quantity": quantity,
            "stopPrice": stop_price,
            "price": price,
        }
        return self._place_order(params)

    def cancel_order(self, symbol: str, order_id: int) -> Dict:
        """Cancel an open order."""
        if self.paper:
            return {"orderId": order_id, "status": "CANCELED", "_paper": True}
        return self._delete(
            "/api/v3/order",
            {"symbol": symbol, "orderId": order_id},
        )

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict]:
        """All open orders, optionally filtered by symbol."""
        params = {}
        if symbol:
            params["symbol"] = symbol
        if self.paper:
            return []
        return self._get("/api/v3/openOrders", params, signed=True, weight=3)

    def get_order(self, symbol: str, order_id: int) -> Dict:
        """Query a specific order by ID."""
        if self.paper:
            return {"orderId": order_id, "status": "FILLED", "_paper": True}
        return self._get(
            "/api/v3/order",
            {"symbol": symbol, "orderId": order_id},
            signed=True,
        )

    def get_order_history(
        self,
        symbol: str,
        limit: int = 50,
    ) -> List[Dict]:
        """All orders (open + closed) for a symbol."""
        if self.paper:
            return []
        return self._get(
            "/api/v3/allOrders",
            {"symbol": symbol, "limit": limit},
            signed=True,
            weight=10,
        )

    # ── Symbol Info Helpers ───────────────────────────────────────────────────

    def get_symbol_filters(self, symbol: str) -> Dict:
        """
        Returns parsed trading rules for a symbol:
            min_qty, max_qty, step_size, min_notional, tick_size, price_precision
        """
        info = self.get_exchange_info(symbol)
        sym_info = info["symbols"][0]
        result: Dict[str, Any] = {
            "base_asset": sym_info["baseAsset"],
            "quote_asset": sym_info["quoteAsset"],
            "base_precision": sym_info["baseAssetPrecision"],
            "quote_precision": sym_info["quoteAssetPrecision"],
        }
        for f in sym_info["filters"]:
            ft = f["filterType"]
            if ft == "LOT_SIZE":
                result["min_qty"] = float(f["minQty"])
                result["max_qty"] = float(f["maxQty"])
                result["step_size"] = float(f["stepSize"])
            elif ft == "MIN_NOTIONAL":
                result["min_notional"] = float(f.get("minNotional", 0))
            elif ft == "PRICE_FILTER":
                result["min_price"] = float(f["minPrice"])
                result["max_price"] = float(f["maxPrice"])
                result["tick_size"] = float(f["tickSize"])
        return result

    def round_qty(self, symbol: str, qty: float) -> float:
        """Round qty to the symbol's LOT_SIZE step_size."""
        filters = self.get_symbol_filters(symbol)
        step = filters.get("step_size", 1e-8)
        if step <= 0:
            return qty
        precision = max(0, round(-1 * (len(str(step).rstrip("0")) - 2)))
        return round(round(qty / step) * step, precision)

    def round_price(self, symbol: str, price: float) -> float:
        """Round price to the symbol's tick_size."""
        filters = self.get_symbol_filters(symbol)
        tick = filters.get("tick_size", 1e-8)
        if tick <= 0:
            return price
        precision = max(0, round(-1 * (len(str(tick).rstrip("0")) - 2)))
        return round(round(price / tick) * tick, precision)

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def stats(self) -> Dict:
        return {
            "total_requests": self._request_count,
            "used_weight": self._used_weight,
            "paper_mode": self.paper,
            "base_url": self.base_url,
        }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import sys, os, argparse

    parser = argparse.ArgumentParser(
        prog="exchange",
        description="frost-trader: Binance exchange client",
    )
    parser.add_argument("--api-key", default=os.getenv("BINANCE_API_KEY", ""))
    parser.add_argument("--api-secret", default=os.getenv("BINANCE_API_SECRET", ""))
    parser.add_argument("--testnet", action="store_true")
    parser.add_argument("--paper", action="store_true", default=True)
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("ping", help="Test connectivity")

    p = sub.add_parser("price", help="Get current price")
    p.add_argument("symbol")

    p = sub.add_parser("klines", help="Get OHLCV candles")
    p.add_argument("symbol")
    p.add_argument("interval")
    p.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("balance", help="Account balances")

    p = sub.add_parser("buy", help="Market buy")
    p.add_argument("symbol")
    p.add_argument("--qty", type=float)
    p.add_argument("--usdt", type=float)

    p = sub.add_parser("sell", help="Market sell")
    p.add_argument("symbol")
    p.add_argument("qty", type=float)

    args = parser.parse_args()

    client = BinanceClient(
        api_key=args.api_key,
        api_secret=args.api_secret,
        paper=args.paper,
        testnet=args.testnet,
    )

    if args.cmd == "ping":
        print("OK" if client.ping() else "FAIL")

    elif args.cmd == "price":
        print(f"{args.symbol}: {client.get_price(args.symbol)}")

    elif args.cmd == "klines":
        candles = client.get_klines(args.symbol, args.interval, args.limit)
        for c in candles[-5:]:
            dt = datetime.fromtimestamp(c["open_time"] / 1000, tz=timezone.utc)
            print(f"  {dt.strftime('%Y-%m-%d %H:%M')}  O:{c['open']:.4f}  H:{c['high']:.4f}  L:{c['low']:.4f}  C:{c['close']:.4f}  V:{c['volume']:.2f}")

    elif args.cmd == "balance":
        balances = client.get_balances()
        for asset, bal in sorted(balances.items()):
            print(f"  {asset:10s} free:{bal['free']:.8f}  locked:{bal['locked']:.8f}")

    elif args.cmd == "buy":
        order = client.market_buy(args.symbol, quantity=args.qty, quote_qty=args.usdt)
        print(json.dumps(order, indent=2))

    elif args.cmd == "sell":
        order = client.market_sell(args.symbol, args.qty)
        print(json.dumps(order, indent=2))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
