"""
Core settings module — all shared parameters for TradingBot v1.0.

ZERO hardcoded numbers in strategy or logic files.
Every configurable value lives here.
"""

# ── Per-Strategy Candle Timeframes ────────────────────────
# Each strategy owns its resolution — never use a global candle
STRATEGY_TIMEFRAMES = {
    "divergence_rev": "15m",      # Phase 1 — failed audit, deprecated
    "orb": "5m",                  # Opening Range Breakout — Phase 2
    "vwap_reversion": "15m",      # VWAP Reversion — Phase 2
    "bollinger_reversion": "15m", # Bollinger Mean Reversion — Phase 2
    "momentum_daily": "1d",       # EMA Crossover Momentum — Phase 2
    "gap_and_go": "5m",           # Phase 3 stub
    "breakout": "15m",            # Phase 3 stub
    "sigma_alpha": "15m",         # Phase 4 stub
}

# ── Data Mode ─────────────────────────────────────────────
# "backtest" = daily bars (1d), full history via yfinance
# "paper"    = intraday bars, last 60 days via yfinance
# "live"     = intraday bars, real-time via broker API
DATA_MODE = "backtest"

# ── Timeframe by Mode ────────────────────────────────────
BACKTEST_TIMEFRAME = "1d"            # Used for backtesting only
LIVE_TIMEFRAME = "15m"               # Used for paper/live only

# ── Data Validation ───────────────────────────────────────
MIN_REQUIRED_ROWS = 2000             # Minimum rows for valid 15m backtest
                                      # India 15m: 23 bars/day × 120 days = ~2,760
                                      # USA   15m: 23 bars/day × 126 days = ~2,898
MAX_GAP_DAYS = 5                     # Alert if gap larger than this found in data

# ── Backtest Period ───────────────────────────────────────
BACKTEST_START = "2023-01-01"
BACKTEST_END = "2026-01-01"

# ── Risk Management ───────────────────────────────────────
MAX_RISK_PER_TRADE_PCT = 0.01       # Risk 1% of capital per trade
MAX_OPEN_POSITIONS = 3              # Max simultaneous open trades
MAX_DAILY_LOSS_PCT = 0.03           # Stop trading if -3% on the day

# ── ATR-Based Dynamic SL / TP — NO hardcoded percentages ──
# These MUST match the approved research config (PF 1.82 India, 1.73 USA).
# Run verify_config_integrity() at startup to catch drift.
ATR_PERIOD = 14
ATR_STOP_MULTIPLIER = 1.5           # SL = entry ± (ATR × 1.5)
ATR_TARGET_MULTIPLIER = 4.0         # TP = entry ± (ATR × 4.0)
ATR_TRAIL_MULTIPLIER = 2.5          # Trailing stop = peak/trough ± (ATR × 2.5)
BREAKEVEN_TRIGGER_MULT = 0          # DISABLED — kills daily trades (PF 0.86→0.53)

# ── Trend Confirmation EMAs ───────────────────────────────
TREND_EMA_FAST = 9                   # Short-term trend
TREND_EMA_SLOW = 21                  # Medium-term trend
TREND_EMA_MACRO = 200                # Macro trend filter

# ── Regime Filter ─────────────────────────────────────────
REGIME_EMA_PERIOD = 200              # Index above this = bullish regime

# ── Volatility Filter Thresholds ──────────────────────────
# Moved to each market's config.py — different markets need
# different thresholds (e.g. US stocks are naturally more volatile)

# ── Strategy: divergence_rev ──────────────────────────────
DIV_RSI_PERIOD = 14
DIV_RSI_LONG_MIN = 35               # RSI above this for long (momentum building)
DIV_RSI_LONG_MAX = 50               # RSI below this for long (not overbought)
DIV_RSI_SHORT_MIN = 50              # RSI above this for short entry
DIV_RSI_SHORT_MAX = 65              # RSI below this for short (not oversold)
DIV_RSI_EXIT_LONG = 65              # Exit long when RSI crosses above this
DIV_RSI_EXIT_SHORT = 35             # Exit short when RSI crosses below this
REQUIRE_GREEN_CANDLE = False          # Off — daily bar concept, too strict for 15m
REQUIRE_EMA_RISING = False            # Off — divergence fires at turns, EMA rising contradicts
DIV_VOLUME_MULTIPLIER = 1.2         # Signal candle volume > 1.2x average (above avg)
DIV_VOLUME_LOOKBACK = 20            # Periods for average volume calculation
DIV_TIME_STOP_CANDLES = 8           # Exit after N candles if unresolved
DIV_LOOKBACK_CANDLES = 5            # Candles back to detect divergence
DIV_SIGNAL_WINDOW = 5               # Divergence valid for N candles after detection

# ── Entry Timing ─────────────────────────────────────────────
# True  = fill at bar[i] close (signal bar) — end-of-day execution
# False = fill at bar[i+1] open (next bar) — classic no-lookahead
ENTRY_ON_SIGNAL_CLOSE = False

# ── ADX Filter ───────────────────────────────────────────
ADX_PERIOD = 14                      # ADX calculation period
ADX_MUST_BE_FALLING = False           # Off — too strict for 15m intraday
ADX_FALLING_LOOKBACK = 3             # Compare ADX now vs N bars ago

# ── EMA200 Distance Filter ──────────────────────────────
MIN_EMA200_DISTANCE_PCT = 0.0        # Disabled — was filtering too many 15m signals

# ── MACD Defaults ─────────────────────────────────────────
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# ── Minimum Backtest Pass Thresholds ─────────────────────
MIN_WIN_RATE = 0.45                  # Must exceed 45%
MIN_PROFIT_FACTOR = 1.3             # Must exceed 1.3
MAX_ALLOWED_DRAWDOWN = 0.20         # Must stay below 20%
MIN_SHARPE_RATIO = 1.0              # Must exceed 1.0
MIN_TOTAL_TRADES = 30               # Need at least 30 trades for validity
MIN_GREEN_STOCKS_PCT = 0.50         # At least 50% of stocks must be profitable

# ── Intraday Gap Integrity ──────────────────────────────────
MAX_FORWARD_FILL_BARS = 2             # Max synthetic bars to forward-fill
DROP_SESSION_IF_MISSING = 3           # Drop session if more bars missing than this

# US early close days (market closes ~13:00 ET)
EARLY_CLOSE_DAYS_USA = [
    "2023-11-24", "2023-12-22",
    "2024-11-29", "2024-12-24",
    "2025-11-28", "2025-12-24",
]

# India special/short sessions (Muhurat Trading etc.)
SPECIAL_SESSION_DAYS_INDIA = [
    "2023-11-12",   # Muhurat Trading (Diwali)
    "2024-11-01",   # Muhurat Trading (Diwali)
    "2025-10-21",   # Muhurat Trading (Diwali)
]

# ── Strategy: ORB (Opening Range Breakout) ──────────────────
ORB_OPENING_BARS = 3                  # First 3 bars define opening range (5m × 3 = 15 min)
ORB_BREAKOUT_BUFFER = 0.001           # 0.1% above/below range for confirmation
ORB_VOLUME_MULT = 1.2                 # Breakout bar volume > 1.2x average
ORB_ENTRY_CUTOFF_INDIA = "13:00"      # No new ORB entries after this (IST)
ORB_ENTRY_CUTOFF_USA = "13:30"        # No new ORB entries after this (ET)
ORB_MAX_RANGE_ATR_MULT = 3.0          # Skip if opening range > 3× ATR (too wide)
ORB_MIN_RANGE_ATR_MULT = 0.3          # Skip if opening range < 0.3× ATR (too narrow)

# ── Strategy: VWAP Reversion ────────────────────────────────
VWAP_BAND_MULT = 1.5                  # Std dev multiplier for VWAP bands
VWAP_RSI_OVERSOLD = 40                # RSI threshold for long entry (relaxed)
VWAP_RSI_OVERBOUGHT = 60              # RSI threshold for short entry (relaxed)
VWAP_VOLUME_MULT = 1.0                # Volume confirmation disabled
VWAP_MIN_DEVIATION_PCT = 0.003        # Min 0.3% distance from VWAP
VWAP_ENTRY_CUTOFF_INDIA = "14:30"     # No new VWAP entries after this (IST)
VWAP_ENTRY_CUTOFF_USA = "15:00"       # No new VWAP entries after this (ET)

# ── Strategy: Bollinger Mean Reversion ──────────────────────
BOLL_PERIOD = 20                      # SMA / std-dev lookback for bands
BOLL_STD = 2.0                        # Std-dev multiplier (classic = 2.0)
BOLL_RSI_OVERSOLD = 30                # RSI threshold for long entry
BOLL_RSI_OVERBOUGHT = 70              # RSI threshold for short entry
BOLL_VOLUME_MULT = 1.0                # Volume confirmation (1.0 = disabled)
BOLL_MIN_BANDWIDTH_PCT = 0.005        # Skip if (upper-lower)/middle < 0.5% (squeeze)
BOLL_ENTRY_CUTOFF_INDIA = "14:30"     # No new Bollinger entries after this (IST)
BOLL_ENTRY_CUTOFF_USA = "15:00"       # No new Bollinger entries after this (ET)
BOLL_TIME_STOP_BARS = 20              # Exit after N bars if unresolved

# ── Strategy: EMA Crossover Momentum ────────────────────────
MOM_EMA_FAST = 9                      # Fast EMA period
MOM_EMA_SLOW = 21                     # Slow EMA period
MOM_EMA_MACRO = 200                   # Macro trend filter
MOM_ADX_MIN = 0                       # ADX filter disabled
MOM_ADX_PERIOD = 14                   # ADX calculation period
MOM_VOLUME_MULT = 1.2                 # Volume > 1.2x 20-period average
MOM_RSI_LONG_MAX = 70                 # Not overbought for long entry
MOM_RSI_SHORT_MIN = 30                # Not oversold for short entry
MOM_HOLD_MIN_BARS = 2                 # Hold at least 2 bars before any exit

# ── Metrics Calculation ─────────────────────────────────────
ANNUALIZATION_FACTOR = 252            # Trading days per year (for Sharpe etc.)
RISK_FREE_RATE = 0.0                  # Risk-free rate for Sharpe/Sortino
