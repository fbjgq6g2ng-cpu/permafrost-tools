# frost-trader

Automated cryptocurrency trading system — pure Python stdlib, no external dependencies.

## Architecture

```
frost-trader/
├── exchange.py          # Binance REST API client (market data + order execution)
├── strategy.py          # Technical indicators + trading strategies
├── risk.py              # Position sizing + risk management + circuit-breakers
├── portfolio.py         # Position tracking, P&L, performance metrics
├── backtest.py          # Event-driven backtesting engine + Monte Carlo
├── frost-trader.py      # Main CLI and trading daemon
├── market_analysis.py   # Offline analysis / live scan demo
└── config.example.json  # Configuration template
```

## Quickstart

```bash
# 1. Copy config
cp config.example.json ~/.frost-trader/config.json

# 2. Add API keys (paper mode works without keys)
export BINANCE_API_KEY=your_key
export BINANCE_API_SECRET=your_secret

# 3. Market analysis (live scan, needs API keys)
python3 frost-trader.py analyze --symbols BTCUSDT ETHUSDT SOLUSDT

# 4. Offline analysis (synthetic data, no keys needed)
python3 market_analysis.py --symbols BTC ETH SOL --backtest

# 5. Backtest on historical data
python3 frost-trader.py backtest --symbols BTCUSDT --interval 4h --limit 1000

# 6. Paper trading (no real orders)
python3 frost-trader.py run --paper

# 7. Portfolio report
python3 frost-trader.py report
```

## Strategies

| Strategy | Signal logic |
|---|---|
| `EmaCrossover` | Fast EMA crosses above/below slow EMA with trend filter |
| `RsiMeanReversion` | RSI oversold/overbought with long-term EMA trend filter |
| `MacdSignal` | MACD line crosses signal line (bullish/bearish) |
| `BollingerBreakout` | Price touches BB lower/upper with RSI confirmation |
| `MultiStrategy` | Weighted vote from all of the above |

The default `MultiStrategy` requires a weighted score ≥ 0.4 to fire a signal.
Individual weights and thresholds are tunable in `config.json`.

## Risk Management

All trades pass through `RiskManager` before execution:

- **Position sizing** — fixed fractional (default), Kelly criterion, or ATR-based
- **Stop-loss** — ATR × 1.5 from entry (falls back to 2% if no ATR)
- **Take-profit** — 2× risk distance (R:R = 2.0 minimum)
- **Daily loss circuit-breaker** — halts trading if daily loss > 5%
- **Drawdown circuit-breaker** — halts if peak-to-trough > 15%
- **Cooldown** — 5-minute minimum between trades on the same symbol
- **Max open positions** — 3 concurrent positions by default

## Backtesting

```bash
# Basic backtest
python3 backtest.py --symbol BTCUSDT --interval 1h --limit 1000

# With Monte Carlo simulation (1000 shuffled trade sequences)
python3 backtest.py --symbol BTCUSDT --monte-carlo

# Walk-forward validation (5 folds)
python3 backtest.py --symbol ETHUSDT --walk-forward

# Save results
python3 backtest.py --symbol SOLUSDT --output results.json
```

## Paper vs Live Trading

Set `"paper": true` in config (default) to simulate orders without real funds.  
Paper mode uses real market prices from Binance but generates synthetic fills.

```json
{
  "paper": true,       // ← change to false for live trading
  "api_key": "...",
  "api_secret": "..."
}
```

## Integration with permafrost-tools

- **frost-scheduler** — Schedule periodic `analyze` or `report` runs
- **memory-gc** — Store trade insights and recurring patterns
- **pitfall-tracker** — Log losing strategy configurations for systematic improvement
- **frost-collab** — Multi-agent portfolio management (each agent handles a symbol subset)

## Configuration Reference

See `config.example.json` for all options with comments.

Key fields:

| Field | Default | Description |
|---|---|---|
| `symbols` | `["BTCUSDT","ETHUSDT"]` | Symbols to trade |
| `interval` | `"1h"` | Candle interval |
| `candles_lookback` | `300` | Bars for indicator calculation |
| `poll_interval_seconds` | `60` | Trading loop frequency |
| `risk.risk_per_trade_pct` | `0.01` | % of portfolio risked per trade |
| `risk.max_open_positions` | `3` | Max concurrent positions |
| `risk.max_daily_loss_pct` | `0.05` | Daily loss circuit-breaker |
| `portfolio.initial_balance` | `10000` | Starting balance (paper mode) |

## Indicators Available

`strategy.py` exports standalone functions for all indicators:

```python
from strategy import ema, sma, rsi, macd, bollinger_bands, atr, stochastic, vwap, obv
```

All return lists aligned to the input length; leading values where insufficient
history exists are `None`.
