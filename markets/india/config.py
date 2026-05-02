"""
India market configuration — NSE intraday trading parameters.

All symbols, time controls, and transaction costs for the Indian market.
"""

# ── Symbols ───────────────────────────────────────────────
SYMBOLS = [
    "RELIANCE.NS",
    "INFY.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "SBIN.NS",
    "TCS.NS",
    "MARUTI.NS",
    "ULTRACEMCO.NS",
    "HCLTECH.NS",
]
REGIME_SYMBOL = "^NSEI"              # Nifty 50

# ── Market Identity ───────────────────────────────────────
TIMEZONE = "Asia/Kolkata"
CURRENCY = "INR"
CURRENCY_SYMBOL = "₹"
EXCHANGE = "NSE"
INITIAL_CAPITAL = 100000             # Rs. 1,00,000

# ── Intraday Time Controls ────────────────────────────────
MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"
NO_TRADE_OPEN_MIN = 15               # No entries before 09:30
NO_TRADE_AFTER = "15:00"             # No new entries after this
FORCE_EXIT_AT = "15:15"              # Close ALL positions here

# ── Short Selling ─────────────────────────────────────────
ALLOW_SHORT = True                    # MIS product on Upstox (Phase 2)

# ── Volatility Filter Thresholds ──────────────────────────
ATR_VOLATILITY_LOW_PCT = 0.3         # NSE stocks — below this = too quiet
ATR_VOLATILITY_HIGH_PCT = 2.0        # NSE stocks — above this = too dangerous

# ── Transaction Costs ─────────────────────────────────────
TRANSACTION_COST_PCT = 0.0017        # 0.17% round trip
SLIPPAGE_PCT = 0.0005                # 0.05% slippage
