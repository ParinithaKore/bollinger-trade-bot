"""
Risk manager — position sizing, SL/TP calculation, daily loss limits.

All values from core.settings and market config only.
ZERO hardcoded numbers in this file.
"""

import logging
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import settings

logger = logging.getLogger(__name__)


def calculate_stop_loss(
    entry_price: float,
    atr: float,
    direction: str,
) -> float:
    """
    Calculate ATR-based hard stop loss.

    Args:
        entry_price: Trade entry price.
        atr: Current ATR value.
        direction: "long" or "short".

    Returns:
        Stop loss price.
        long  -> entry - (atr * ATR_STOP_MULTIPLIER)
        short -> entry + (atr * ATR_STOP_MULTIPLIER)
    """
    if direction == "long":
        sl = entry_price - (atr * settings.ATR_STOP_MULTIPLIER)
    else:
        sl = entry_price + (atr * settings.ATR_STOP_MULTIPLIER)

    logger.debug(
        "SL calculated: entry=%.2f atr=%.4f dir=%s sl=%.2f",
        entry_price, atr, direction, sl,
    )
    return sl


def calculate_take_profit(
    entry_price: float,
    atr: float,
    direction: str,
) -> float:
    """
    Calculate ATR-based take profit target.

    Args:
        entry_price: Trade entry price.
        atr: Current ATR value.
        direction: "long" or "short".

    Returns:
        Take profit price.
        long  -> entry + (atr * ATR_TARGET_MULTIPLIER)
        short -> entry - (atr * ATR_TARGET_MULTIPLIER)
    """
    if direction == "long":
        tp = entry_price + (atr * settings.ATR_TARGET_MULTIPLIER)
    else:
        tp = entry_price - (atr * settings.ATR_TARGET_MULTIPLIER)

    logger.debug(
        "TP calculated: entry=%.2f atr=%.4f dir=%s tp=%.2f",
        entry_price, atr, direction, tp,
    )
    return tp


def calculate_trailing_stop(
    current_stop: float,
    peak_or_trough: float,
    atr: float,
    direction: str,
) -> float:
    """
    Calculate trailing stop — only moves in the profitable direction.

    Args:
        current_stop: Current stop loss level.
        peak_or_trough: Highest price since entry (long) or lowest (short).
        atr: Current ATR value.
        direction: "long" or "short".

    Returns:
        Updated stop loss — never moves in the losing direction.
        long  -> max(current_stop, peak_price - atr * ATR_TRAIL_MULTIPLIER)
        short -> min(current_stop, trough_price + atr * ATR_TRAIL_MULTIPLIER)
    """
    if direction == "long":
        new_stop = peak_or_trough - (atr * settings.ATR_TRAIL_MULTIPLIER)
        trailing = max(current_stop, new_stop)
    else:
        new_stop = peak_or_trough + (atr * settings.ATR_TRAIL_MULTIPLIER)
        trailing = min(current_stop, new_stop)

    logger.debug(
        "Trailing stop: current=%.2f peak/trough=%.2f new=%.2f result=%.2f",
        current_stop, peak_or_trough, new_stop, trailing,
    )
    return trailing


def should_move_to_breakeven(
    entry_price: float,
    current_price: float,
    atr: float,
    direction: str,
) -> bool:
    """
    Check if trade has moved enough in profit to move SL to breakeven.

    Returns True when unrealised profit >= atr * BREAKEVEN_TRIGGER_MULT.
    Once triggered, hard SL should be moved to entry_price (zero-loss).

    Args:
        entry_price: Trade entry price.
        current_price: Current market price.
        atr: Current ATR value.
        direction: "long" or "short".

    Returns:
        True if breakeven move is warranted.
    """
    # BREAKEVEN_TRIGGER_MULT=0 means breakeven is disabled
    if settings.BREAKEVEN_TRIGGER_MULT <= 0:
        return False

    trigger_distance = atr * settings.BREAKEVEN_TRIGGER_MULT

    if direction == "long":
        profit = current_price - entry_price
    else:
        profit = entry_price - current_price

    triggered = profit >= trigger_distance

    if triggered:
        logger.debug(
            "Breakeven triggered: entry=%.2f current=%.2f profit=%.2f trigger=%.2f",
            entry_price, current_price, profit, trigger_distance,
        )

    return triggered


def calculate_position_size(
    capital: float,
    entry_price: float,
    stop_loss_price: float,
) -> int:
    """
    Calculate position size based on fixed-risk model.

    risk_amount    = capital * MAX_RISK_PER_TRADE_PCT
    risk_per_share = abs(entry_price - stop_loss_price)
    shares         = int(risk_amount / risk_per_share)

    Caps at: capital / MAX_OPEN_POSITIONS per position.
    Returns 0 if risk_per_share == 0 (invalid trade, skip it).

    Args:
        capital: Current available capital.
        entry_price: Planned entry price.
        stop_loss_price: Calculated stop loss price.

    Returns:
        Number of shares (int). Returns 0 for invalid trades.
    """
    risk_per_share = abs(entry_price - stop_loss_price)

    if risk_per_share == 0:
        logger.warning(
            "Risk per share is 0 (entry=%.2f sl=%.2f) — skipping trade",
            entry_price, stop_loss_price,
        )
        return 0

    risk_amount = capital * settings.MAX_RISK_PER_TRADE_PCT
    shares = int(risk_amount / risk_per_share)

    # Cap per-position allocation
    max_per_position = capital / settings.MAX_OPEN_POSITIONS
    max_shares_by_capital = int(max_per_position / entry_price) if entry_price > 0 else 0
    shares = min(shares, max_shares_by_capital)

    logger.debug(
        "Position size: capital=%.0f entry=%.2f sl=%.2f risk_per_share=%.2f "
        "risk_amount=%.2f shares=%d",
        capital, entry_price, stop_loss_price, risk_per_share,
        risk_amount, shares,
    )

    return max(shares, 0)


def check_daily_loss_limit(
    starting_capital: float,
    current_capital: float,
) -> bool:
    """
    Check if daily loss limit has been breached.

    Returns True (halt trading) if:
    (starting_capital - current_capital) / starting_capital >= MAX_DAILY_LOSS_PCT

    Args:
        starting_capital: Capital at start of trading day.
        current_capital: Current capital after realized + unrealized P&L.

    Returns:
        True if trading should be halted for the day.
    """
    if starting_capital <= 0:
        logger.error("Starting capital is <= 0 — halting")
        return True

    loss_pct = (starting_capital - current_capital) / starting_capital

    if loss_pct >= settings.MAX_DAILY_LOSS_PCT:
        logger.warning(
            "DAILY LOSS LIMIT HIT: loss=%.2f%% >= limit=%.2f%%",
            loss_pct * 100, settings.MAX_DAILY_LOSS_PCT * 100,
        )
        return True

    return False


def is_within_trading_hours(
    current_time,
    market_config,
) -> bool:
    """
    BACKTEST MODE (daily bars):
      Always returns True — daily bars have no intraday time.
      Time filtering handled by preprocessor instead.

    PAPER / LIVE MODE (15-min bars):
      Returns True only if:
      - current_time > market_open + NO_TRADE_OPEN_MIN
      - current_time < NO_TRADE_AFTER
      This logic is ready but inactive until DATA_MODE != "backtest"

    Args:
        current_time: Timezone-aware datetime of the current candle.
        market_config: Market configuration module with time controls.

    Returns:
        True if new entries are allowed at this time.
    """
    if settings.DATA_MODE == "backtest":
        return True

    # Paper/live logic — already built, activates in Phase 2
    open_parts = market_config.MARKET_OPEN.split(":")
    open_hour = int(open_parts[0])
    open_minute = int(open_parts[1])

    earliest_minute = open_minute + market_config.NO_TRADE_OPEN_MIN
    earliest_hour = open_hour + earliest_minute // 60
    earliest_minute = earliest_minute % 60

    after_parts = market_config.NO_TRADE_AFTER.split(":")
    after_hour = int(after_parts[0])
    after_minute = int(after_parts[1])

    ct_hour = current_time.hour
    ct_minute = current_time.minute

    after_open = (
        ct_hour > earliest_hour
        or (ct_hour == earliest_hour and ct_minute >= earliest_minute)
    )
    before_cutoff = (
        ct_hour < after_hour
        or (ct_hour == after_hour and ct_minute < after_minute)
    )

    return after_open and before_cutoff
