"""
Volatility filter — checks ATR as percentage of price.

Determines if market conditions are suitable for trading.
Thresholds are per-market (in each market's config.py) since
different markets have different natural volatility levels.

States:
  "low"    — ATR% below market_config.ATR_VOLATILITY_LOW_PCT — too quiet
  "normal" — ATR% between low and high thresholds — good conditions
  "high"   — ATR% above market_config.ATR_VOLATILITY_HIGH_PCT — too dangerous
"""

import logging

logger = logging.getLogger(__name__)


def get_volatility_state(atr: float, close: float, market_config) -> str:
    """
    Classify current volatility based on ATR as percentage of price.

    atr_pct = (atr / close) * 100

    Args:
        atr: Current ATR value (must be positive).
        close: Current close price (must be positive).
        market_config: Market configuration module with
                       ATR_VOLATILITY_LOW_PCT and ATR_VOLATILITY_HIGH_PCT.

    Returns:
        "low" if atr_pct < market_config.ATR_VOLATILITY_LOW_PCT
        "normal" if between low and high thresholds
        "high" if atr_pct > market_config.ATR_VOLATILITY_HIGH_PCT
    """
    if close <= 0 or atr <= 0:
        logger.warning(
            "Invalid ATR=%.4f or close=%.4f — returning 'low' (skip trade)",
            atr, close,
        )
        return "low"

    atr_pct = (atr / close) * 100

    if atr_pct < market_config.ATR_VOLATILITY_LOW_PCT:
        logger.debug(
            "Volatility LOW: ATR%%=%.3f%% < %.1f%%",
            atr_pct, market_config.ATR_VOLATILITY_LOW_PCT,
        )
        return "low"
    elif atr_pct > market_config.ATR_VOLATILITY_HIGH_PCT:
        logger.debug(
            "Volatility HIGH: ATR%%=%.3f%% > %.1f%%",
            atr_pct, market_config.ATR_VOLATILITY_HIGH_PCT,
        )
        return "high"
    else:
        logger.debug("Volatility NORMAL: ATR%%=%.3f%%", atr_pct)
        return "normal"


def is_tradeable(atr: float, close: float, market_config) -> bool:
    """
    Check if current volatility allows trading.

    Args:
        atr: Current ATR value.
        close: Current close price.
        market_config: Market configuration module with volatility thresholds.

    Returns:
        True only when volatility state is "normal".
    """
    return get_volatility_state(atr, close, market_config) == "normal"
