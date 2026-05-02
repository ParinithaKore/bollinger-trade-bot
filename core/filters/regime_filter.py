"""
Regime filter — determines bull/bear market state using index EMA.

Fetches daily OHLCV for the regime index (^NSEI or SPY) and calculates
EMA(REGIME_EMA_PERIOD) on daily close. All parameters from core.settings.

During EMA warmup period (first REGIME_EMA_PERIOD - 1 rows where EMA = NaN):
  - Defaults to "bull" (conservative — only allow longs)
  - Never crashes or returns None
  - Logs a warning for visibility
"""

import logging
from pathlib import Path

import sys
import types

if "numba" not in sys.modules:
    _numba_mock = types.ModuleType("numba")
    _numba_mock.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = _numba_mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from core import settings
from core.indicators.technical import calculate_ema

logger = logging.getLogger(__name__)

# Module-level cache — fetched once per session, not per candle
_regime_cache: dict = {}


def _get_fetcher(market_config):
    """
    Dynamically import the correct fetcher based on market config.

    Args:
        market_config: Market configuration module.

    Returns:
        The fetch_regime_data function for the appropriate market.
    """
    if market_config.EXCHANGE == "NSE":
        from markets.india.data.fetcher import fetch_regime_data
    else:
        from markets.usa.data.fetcher import fetch_regime_data
    return fetch_regime_data


def get_regime_series(market_config) -> pd.Series:
    """
    Calculate the full regime series for the backtest period.

    Returns a pd.Series indexed by date with values "bull" or "bear"
    for every trading day. Cached per market — computed once.

    During EMA warmup (first REGIME_EMA_PERIOD - 1 rows):
      - Defaults to "bull" and logs a warning.

    Args:
        market_config: Market configuration module with REGIME_SYMBOL.

    Returns:
        pd.Series with "bull"/"bear" string values, indexed by date.
    """
    cache_key = market_config.REGIME_SYMBOL
    if cache_key in _regime_cache:
        return _regime_cache[cache_key]

    fetch_regime_data = _get_fetcher(market_config)
    df = fetch_regime_data(market_config.REGIME_SYMBOL, market_config)

    if df.empty:
        logger.error(
            "No regime data for %s — defaulting entire period to bull",
            market_config.REGIME_SYMBOL,
        )
        _regime_cache[cache_key] = pd.Series(dtype=str)
        return _regime_cache[cache_key]

    ema = calculate_ema(df, settings.REGIME_EMA_PERIOD)

    regime = pd.Series("bull", index=df.index)

    # Warmup period — EMA is NaN
    warmup_mask = ema.isna()
    warmup_count = warmup_mask.sum()
    if warmup_count > 0:
        logger.warning(
            "Regime unknown for first %d rows (EMA warmup) — defaulting to bull",
            warmup_count,
        )

    # Shift by 1 to avoid lookahead bias — today's regime is based
    # on yesterday's close vs yesterday's EMA.  Monday uses Friday's
    # completed bar, never same-day close which isn't known yet.
    prev_close = df["close"].shift(1)
    prev_ema = ema.shift(1)
    valid_mask = prev_ema.notna()
    regime.loc[valid_mask & (prev_close >= prev_ema)] = "bull"
    regime.loc[valid_mask & (prev_close < prev_ema)] = "bear"

    _regime_cache[cache_key] = regime

    bull_count = (regime == "bull").sum()
    bear_count = (regime == "bear").sum()
    logger.info(
        "Regime %s: %d bull days (%.1f%%), %d bear days (%.1f%%)",
        market_config.REGIME_SYMBOL,
        bull_count, bull_count / len(regime) * 100,
        bear_count, bear_count / len(regime) * 100,
    )

    return regime


def get_regime(market_config, date=None) -> str:
    """
    Get regime for a specific date, or the most recent date if not specified.

    Args:
        market_config: Market configuration module.
        date: Optional date to check. If None, uses the latest available.

    Returns:
        "bull" or "bear". Never returns None.
    """
    regime_series = get_regime_series(market_config)

    if regime_series.empty:
        logger.warning("Empty regime series — defaulting to bull")
        return "bull"

    if date is not None:
        # Find the closest date on or before the requested date
        normalized = pd.Timestamp(date).normalize()
        regime_tz = getattr(regime_series.index, "tz", None)
        if regime_tz is not None:
            if normalized.tz is None:
                normalized = normalized.tz_localize(regime_tz)
            else:
                normalized = normalized.tz_convert(regime_tz).normalize()
        mask = regime_series.index.normalize() <= normalized
        if mask.any():
            return regime_series.loc[mask].iloc[-1]
        logger.warning(
            "No regime data on or before %s — defaulting to bull", date,
        )
        return "bull"

    return regime_series.iloc[-1]


def is_bullish(market_config, date=None) -> bool:
    """
    Check if the market regime is bullish.

    Args:
        market_config: Market configuration module.
        date: Optional date to check.

    Returns:
        True if regime is "bull".
    """
    return get_regime(market_config, date) == "bull"


def is_bearish(market_config, date=None) -> bool:
    """
    Check if the market regime is bearish.

    Args:
        market_config: Market configuration module.
        date: Optional date to check.

    Returns:
        True if regime is "bear".
    """
    return get_regime(market_config, date) == "bear"


def clear_cache() -> None:
    """Clear the regime cache. Useful between test runs."""
    _regime_cache.clear()
    logger.debug("Regime cache cleared")
