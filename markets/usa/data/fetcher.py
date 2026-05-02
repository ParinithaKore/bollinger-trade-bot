"""
USA market data fetcher — fetches OHLCV data from NYSE/NASDAQ.

Supports three modes:
  - backtest: daily bars via yfinance (full history)
  - paper:    15-min bars via Alpaca StockHistoricalDataClient
  - live:     real-time bars via Alpaca (Phase 2 later)

All timeframes and modes are read from core.settings.
Never hardcodes any interval or period values.
"""

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytz
import yfinance as yf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from dotenv import load_dotenv
# Load .env from project root (Stock Market v2.0/) or trading-bot/
_project_root = Path(__file__).resolve().parents[3]
load_dotenv(_project_root / ".env")
load_dotenv(_project_root.parent / ".env")

from core import settings

logger = logging.getLogger(__name__)


def _resolve_timeframe(strategy_name: str) -> str:
    """
    Resolve the actual timeframe based on DATA_MODE.

    Returns:
        Timeframe string — BACKTEST_TIMEFRAME in backtest mode,
        strategy-specific timeframe in paper/live mode.
    """
    if settings.DATA_MODE == "backtest":
        return settings.BACKTEST_TIMEFRAME
    return settings.STRATEGY_TIMEFRAMES[strategy_name]


def _alpaca_timeframe(timeframe: str):
    """Map our timeframe strings to Alpaca TimeFrame objects."""
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    mapping = {
        "1m":  TimeFrame.Minute,
        "5m":  TimeFrame(5, TimeFrameUnit.Minute),
        "15m": TimeFrame(15, TimeFrameUnit.Minute),
        "30m": TimeFrame(30, TimeFrameUnit.Minute),
        "1h":  TimeFrame.Hour,
        "1d":  TimeFrame.Day,
        "1wk": TimeFrame.Week,
        "1mo": TimeFrame.Month,
    }
    return mapping.get(timeframe, TimeFrame(15, TimeFrameUnit.Minute))


def _get_alpaca_client():
    """
    Create an Alpaca StockHistoricalDataClient.

    Uses ALPACA_API_KEY and ALPACA_SECRET_KEY from environment.
    If keys are not set, creates an unauthenticated client
    (limited to IEX data, no SIP).
    """
    from alpaca.data.historical import StockHistoricalDataClient

    api_key = os.environ.get("ALPACA_API_KEY", "")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

    if api_key and secret_key:
        logger.info("Using authenticated Alpaca client")
        return StockHistoricalDataClient(api_key, secret_key)
    else:
        logger.warning("No Alpaca API keys set — will fall back to yfinance")
        return None


def _fetch_alpaca(
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    tz,
) -> pd.DataFrame:
    """
    Fetch OHLCV data via Alpaca StockHistoricalDataClient.

    Uses the alpaca-py SDK (official, replaces deprecated alpaca-trade-api).
    """
    from alpaca.data.requests import StockBarsRequest

    client = _get_alpaca_client()
    if client is None:
        logger.info("Alpaca client unavailable, returning empty")
        return pd.DataFrame()

    tf = _alpaca_timeframe(timeframe)

    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    logger.info(
        "Alpaca: fetching %s | %s | %s -> %s",
        symbol, timeframe, start, end,
    )

    try:
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start_dt,
            end=end_dt,
        )
        bars = client.get_stock_bars(request)
        df = bars.df
    except Exception as e:
        logger.error("Alpaca fetch failed for %s: %s", symbol, e)
        return pd.DataFrame()

    if df.empty:
        logger.warning("No Alpaca data for %s", symbol)
        return pd.DataFrame()

    # alpaca-py returns multi-index (symbol, timestamp) — flatten
    if isinstance(df.index, pd.MultiIndex):
        df = df.droplevel("symbol")

    # Standardize columns
    col_map = {
        "open": "open", "high": "high", "low": "low",
        "close": "close", "volume": "volume",
    }
    df = df.rename(columns=col_map)
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.error("Missing columns %s from Alpaca for %s", missing, symbol)
        return pd.DataFrame()
    df = df[required]

    # Convert to market timezone
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(tz)
    else:
        df.index = df.index.tz_convert(tz)

    df.index.name = "datetime"
    df = df.sort_index()

    # Filter to regular trading hours only (09:30-16:00 ET)
    # Only for INTRADAY bars — Alpaca IEX feed includes extended hours
    # (04:00-20:00) which have thin liquidity and gaps.
    # Daily bars have no pre/post market issue — skip filter.
    if timeframe in ("1m", "5m", "15m", "30m", "1h"):
        from datetime import time as dt_time
        pre_filter = len(df)
        rth_open = dt_time(9, 30)
        rth_close = dt_time(16, 0)
        df = df.between_time(rth_open, rth_close)
        if pre_filter != len(df):
            logger.info(
                "Filtered %s to RTH: %d -> %d rows",
                symbol, pre_filter, len(df),
            )

    logger.info(
        "Fetched %s (Alpaca) -- %d rows | %s -> %s",
        symbol, len(df),
        df.index[0].strftime("%Y-%m-%d %H:%M") if len(df) else "N/A",
        df.index[-1].strftime("%Y-%m-%d %H:%M") if len(df) else "N/A",
    )

    return df


def _fetch_yfinance(
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    tz,
) -> pd.DataFrame:
    """Fetch data via yfinance (used for backtest mode and as fallback)."""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=start,
            end=end,
            interval=timeframe,
            auto_adjust=True,
        )
    except Exception:
        logger.exception("Failed to fetch data for %s", symbol)
        return pd.DataFrame()

    if df.empty:
        logger.warning("No data returned for %s", symbol)
        return pd.DataFrame()

    df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.error("Missing columns %s for %s", missing, symbol)
        return pd.DataFrame()
    df = df[required]

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(tz)
    else:
        df.index = df.index.tz_convert(tz)

    df.index.name = "datetime"

    logger.info(
        "Fetched %s (yfinance) -- %d rows | %s -> %s",
        symbol, len(df),
        df.index[0].strftime("%Y-%m-%d %H:%M") if len(df) else "N/A",
        df.index[-1].strftime("%Y-%m-%d %H:%M") if len(df) else "N/A",
    )

    return df


def fetch_ohlcv(
    symbol: str,
    strategy_name: str,
    start: str,
    end: str,
    market_config,
) -> pd.DataFrame:
    """
    Fetch OHLCV data for a given US symbol.

    - backtest mode: yfinance
    - paper/live mode: Alpaca (alpaca-py), fallback to yfinance

    Args:
        symbol: Ticker symbol (e.g. 'META').
        strategy_name: Key into STRATEGY_TIMEFRAMES for resolution.
        start: Start date string 'YYYY-MM-DD'.
        end: End date string 'YYYY-MM-DD'.
        market_config: Market configuration module with TIMEZONE etc.

    Returns:
        DataFrame with lowercase columns [open, high, low, close, volume]
        and a timezone-aware datetime index in the market's local timezone.
    """
    timeframe = _resolve_timeframe(strategy_name)
    tz = pytz.timezone(market_config.TIMEZONE)

    logger.info(
        "Fetching %s | %s | %s -> %s | tf=%s | mode=%s",
        symbol, market_config.EXCHANGE, start, end,
        timeframe, settings.DATA_MODE,
    )

    # ── Paper/live mode → Alpaca API ───────────────────────
    if settings.DATA_MODE in ("paper", "live"):
        df = _fetch_alpaca(symbol, timeframe, start, end, tz)

        if df.empty:
            logger.warning("Alpaca returned no data for %s, falling back to yfinance", symbol)
            return _fetch_yfinance(symbol, timeframe, start, end, tz)

        return df

    # ── Backtest mode → yfinance ────────────────────────────
    return _fetch_yfinance(symbol, timeframe, start, end, tz)


def fetch_regime_data(
    regime_symbol: str,
    market_config,
) -> pd.DataFrame:
    """
    Fetch DAILY OHLCV for the regime index symbol (SPY).

    Always uses daily bars regardless of strategy timeframe or DATA_MODE.

    Args:
        regime_symbol: Index ticker (e.g. 'SPY').
        market_config: Market configuration module.

    Returns:
        DataFrame with lowercase OHLCV columns and timezone-aware index.
    """
    tz = pytz.timezone(market_config.TIMEZONE)

    # Extend start for EMA(200) warmup
    warmup_days = settings.REGIME_EMA_PERIOD + 100
    extended_start = (
        datetime.strptime(settings.BACKTEST_START, "%Y-%m-%d")
        - timedelta(days=warmup_days)
    ).strftime("%Y-%m-%d")

    logger.info(
        "Fetching regime data for %s (daily) | %s -> %s (extended from %s)",
        regime_symbol, extended_start, settings.BACKTEST_END, settings.BACKTEST_START,
    )

    # Paper/live: try Alpaca for SPY daily
    if settings.DATA_MODE in ("paper", "live"):
        df = _fetch_alpaca(
            regime_symbol, "1d",
            extended_start, settings.BACKTEST_END, tz,
        )
        if not df.empty:
            logger.info("Fetched regime %s (Alpaca) -- %d daily rows", regime_symbol, len(df))
            return df
        logger.warning("Alpaca regime data unavailable, falling back to yfinance")

    return _fetch_yfinance(
        regime_symbol, "1d",
        extended_start, settings.BACKTEST_END, tz,
    )
