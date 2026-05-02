"""
India market data preprocessor — cleans and validates OHLCV data.

Handles both daily bars (backtest mode) and intraday bars (paper/live mode).
Applies all data quality checks before indicator calculation.
"""

import logging
from pathlib import Path

import pandas as pd
import pytz

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from core import settings

logger = logging.getLogger(__name__)


def clean_ohlcv(df: pd.DataFrame, market_config) -> pd.DataFrame:
    """
    Clean and validate OHLCV data for the Indian market.

    Automatically adapts to the data resolution:
      - Daily bars: skips intraday market-hours filtering
      - Intraday bars: applies full time window filtering

    Steps:
        1. Drop rows where volume == 0
        2. Drop rows with any NaN in OHLCV columns
        3. Forward fill small gaps (max 2 consecutive missing candles)
        4. Ensure datetime index is timezone-aware (market local TZ)
        5. Sort by datetime ascending
        6. Remove duplicate timestamps
        7. Filter to market hours (intraday only)
           (market_open + NO_TRADE_OPEN_MIN) to FORCE_EXIT_AT
        8. Verify OHLC integrity: high >= low, high >= open,
           high >= close, low <= open, low <= close

    Args:
        df: Raw OHLCV DataFrame from fetcher.
        market_config: Market configuration module with time controls.

    Returns:
        Cleaned DataFrame ready for indicator calculation.
        Returns empty DataFrame if input is empty.
    """
    if df.empty:
        logger.warning("Empty DataFrame passed to preprocessor")
        return df

    initial_rows = len(df)
    ohlcv_cols = ["open", "high", "low", "close", "volume"]

    # Detect if bars are actually intraday by checking median gap between rows.
    # Daily bars have gaps >= 1 day; intraday bars have gaps < 4 hours.
    # This is more reliable than checking DATA_MODE, because paper mode
    # can run daily strategies (momentum_daily) with 1d bars.
    if len(df) >= 2:
        median_gap = pd.Series(df.index[1:]) - pd.Series(df.index[:-1])
        median_seconds = median_gap.median().total_seconds()
        is_intraday = median_seconds < 14400  # < 4 hours = intraday
    else:
        is_intraday = False

    # Step 1: Drop zero-volume rows
    df = df[df["volume"] > 0].copy()
    logger.debug("After zero-volume drop: %d rows", len(df))

    # Step 2: Drop NaN rows in OHLCV
    df = df.dropna(subset=ohlcv_cols)
    logger.debug("After NaN drop: %d rows", len(df))

    # Step 3: Forward fill small gaps (max 2 consecutive)
    df = df.ffill(limit=2)
    logger.debug("After forward fill: %d rows", len(df))

    # Step 4: Ensure timezone-aware index
    tz = pytz.timezone(market_config.TIMEZONE)
    if df.index.tz is None:
        df.index = df.index.tz_localize(tz)
    else:
        df.index = df.index.tz_convert(tz)

    # Step 5: Sort by datetime
    df = df.sort_index()

    # Step 6: Remove duplicate timestamps
    df = df[~df.index.duplicated(keep="first")]
    logger.debug("After dedup: %d rows", len(df))

    # Step 7: Filter to market hours (intraday only)
    # Keep ALL bars from MARKET_OPEN to MARKET_CLOSE.
    # Entry timing restrictions (NO_TRADE_OPEN_MIN, NO_TRADE_AFTER)
    # are enforced by the strategy/engine, not the preprocessor.
    # Strategies like ORB need early-session bars for range calculation.
    if is_intraday:
        market_open_parts = market_config.MARKET_OPEN.split(":")
        open_hour = int(market_open_parts[0])
        open_minute = int(market_open_parts[1])

        market_close_parts = market_config.MARKET_CLOSE.split(":")
        close_hour = int(market_close_parts[0])
        close_minute = int(market_close_parts[1])

        mask = (
            (df.index.hour > open_hour)
            | (
                (df.index.hour == open_hour)
                & (df.index.minute >= open_minute)
            )
        ) & (
            (df.index.hour < close_hour)
            | (
                (df.index.hour == close_hour)
                & (df.index.minute <= close_minute)
            )
        )
        df = df[mask]
        logger.debug("After market hours filter: %d rows", len(df))
    else:
        logger.debug("Daily bars — skipping market hours filter")

    # Step 8: OHLC integrity check
    integrity_mask = (
        (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
    )
    bad_rows = (~integrity_mask).sum()
    if bad_rows > 0:
        logger.warning(
            "Removed %d rows with OHLC integrity violations", bad_rows,
        )
        df = df[integrity_mask]

    final_rows = len(df)
    logger.info(
        "Preprocessor: %d → %d rows (dropped %d) | mode=%s",
        initial_rows, final_rows, initial_rows - final_rows,
        settings.DATA_MODE,
    )

    # Step 9: Data validation — catch problems before they poison indicators
    validate_data(df)

    return df


def validate_data(df: pd.DataFrame) -> bool:
    """
    Validate cleaned data against settings.MIN_REQUIRED_ROWS and
    settings.MAX_GAP_DAYS. Logs warnings/errors but does not raise —
    the caller decides whether to proceed.

    Checks:
        1. Minimum row count (settings.MIN_REQUIRED_ROWS)
        2. Gaps exceeding settings.MAX_GAP_DAYS calendar days
        3. Residual NaN in close or volume columns

    Args:
        df: Cleaned OHLCV DataFrame.

    Returns:
        True if all checks pass, False if any fail.
    """
    if df.empty:
        logger.error("VALIDATION FAILED: DataFrame is empty")
        return False

    passed = True

    # Check 1: Minimum rows
    if len(df) < settings.MIN_REQUIRED_ROWS:
        logger.error(
            "VALIDATION FAILED: %d rows < minimum %d required",
            len(df), settings.MIN_REQUIRED_ROWS,
        )
        passed = False
    else:
        logger.info(
            "Row count OK: %d >= %d", len(df), settings.MIN_REQUIRED_ROWS,
        )

    # Check 2: Gap analysis
    dates = df.index.normalize()
    if len(dates) > 1:
        diffs = pd.Series(dates[1:]) - pd.Series(dates[:-1])
        for i, gap in enumerate(diffs):
            if gap.days > settings.MAX_GAP_DAYS:
                logger.warning(
                    "GAP ALERT: %s to %s = %d calendar days (max %d)",
                    dates[i].strftime("%Y-%m-%d"),
                    dates[i + 1].strftime("%Y-%m-%d"),
                    gap.days,
                    settings.MAX_GAP_DAYS,
                )
                passed = False
        if passed:
            logger.info(
                "Gap check OK: no gaps > %d days", settings.MAX_GAP_DAYS,
            )

    # Check 3: Residual NaN in critical columns
    nan_close = df["close"].isna().sum()
    nan_volume = df["volume"].isna().sum()
    if nan_close > 0 or nan_volume > 0:
        logger.error(
            "VALIDATION FAILED: NaN found — close=%d, volume=%d",
            nan_close, nan_volume,
        )
        passed = False
    else:
        logger.info("NaN check OK: close and volume are clean")

    return passed
