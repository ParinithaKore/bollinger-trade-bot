"""
USA market configuration — NYSE/NASDAQ intraday trading parameters.

All symbols, time controls, and transaction costs for the US market.
"""

# ── Symbols ───────────────────────────────────────────────
SYMBOLS = [
    "META",
    "AMZN",
    "GOOGL",
    "MSFT",
    "AAPL",
]
REGIME_SYMBOL = "SPY"

# ── Market Identity ───────────────────────────────────────
TIMEZONE = "America/New_York"
CURRENCY = "USD"
CURRENCY_SYMBOL = "$"
EXCHANGE = "NASDAQ"
INITIAL_CAPITAL = 10000              # $10,000

# ── Intraday Time Controls ────────────────────────────────
MARKET_OPEN = "09:30"
MARKET_CLOSE = "16:00"
NO_TRADE_OPEN_MIN = 15               # No entries before 09:45
NO_TRADE_AFTER = "15:30"             # No new entries after this
FORCE_EXIT_AT = "15:45"              # Close ALL positions here

# ── Short Selling ─────────────────────────────────────────
ALLOW_SHORT = True                    # Alpaca (Phase 2)

# ── Volatility Filter Thresholds ──────────────────────────
ATR_VOLATILITY_LOW_PCT = 0.3         # NYSE/NASDAQ — below this = too quiet
ATR_VOLATILITY_HIGH_PCT = 5.0        # US stocks naturally more volatile
                                      # US stocks naturally more volatile than NSE

# ── Transaction Costs ─────────────────────────────────────
TRANSACTION_COST_PCT = 0.0010        # 0.10% round trip
SLIPPAGE_PCT = 0.0005                # 0.05% slippage
