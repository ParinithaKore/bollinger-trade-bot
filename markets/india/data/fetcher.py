"""
India market data fetcher — fetches OHLCV data from NSE.

Supports three modes:
  - backtest: daily bars via yfinance (full history)
  - paper:    15-min bars via Upstox v3 Historical Candle API
  - live:     real-time bars via Upstox websocket (Phase 2 later)

All timeframes and modes are read from core.settings.
Never hardcodes any interval or period values.
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import pytz
import requests
import yfinance as yf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from core import settings
from markets.india.data.instrument_resolver import resolve_instrument_key

logger = logging.getLogger(__name__)

UPSTOX_V3_BASE = "https://api.upstox.com/v3/historical-candle"

# V3 intraday date range limits (empirically tested)
_V3_MAX_CHUNK_DAYS = {
    "minutes": 28,    # 15-min, 5-min, 1-min: max 28-day window
    "days": 365,      # daily: 1 year
}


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


def _upstox_v3_interval(timeframe: str) -> tuple:
    """
    Map our timeframe strings to Upstox v3 URL path components.

    V3 format: /v3/historical-candle/{key}/{unit}/{multiplier}/{to}/{from}
    Examples:
        "15m" → ("minutes", "15")
        "5m"  → ("minutes", "5")
        "1d"  → ("days", "1")

    Returns:
        (unit, multiplier) tuple for the URL path.
    """
    mapping = {
        "1m":  ("minutes", "1"),
        "5m":  ("minutes", "5"),
        "15m": ("minutes", "15"),
        "30m": ("minutes", "30"),
        "1h":  ("minutes", "60"),
        "1d":  ("days", "1"),
        "1wk": ("weeks", "1"),
        "1mo": ("months", "1"),
    }
    return mapping.get(timeframe, ("minutes", "15"))


def _fetch_v3_candles(
    instrument_key: str,
    unit: str,
    multiplier: str,
    from_date: str,
    to_date: str,
) -> pd.DataFrame:
    """
    Fetch historical candles from Upstox v3 API (single request).

    The v3 historical candle endpoint is public (no auth required).

    Args:
        instrument_key: Upstox key (resolved via instrument_resolver)
        unit: Time unit ('minutes', 'days', 'weeks', 'months')
        multiplier: Interval multiplier ('15', '1', etc.)
        from_date: Start date 'YYYY-MM-DD'
        to_date: End date 'YYYY-MM-DD'

    Returns:
        DataFrame with [open, high, low, close, volume] and datetime index.
    """
    encoded_key = quote(instrument_key, safe="")
    url = f"{UPSTOX_V3_BASE}/{encoded_key}/{unit}/{multiplier}/{to_date}/{from_date}"

    logger.info("Upstox v3: GET %s", url)

    try:
        resp = requests.get(url, timeout=30, headers={"Accept": "application/json"})
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        logger.error("Upstox v3 request failed: %s", e)
        return pd.DataFrame()

    if data.get("status") != "success":
        logger.error("Upstox v3 error: %s", data.get("errors", data))
        return pd.DataFrame()

    candles = data.get("data", {}).get("candles", [])
    if not candles:
        logger.warning("No candles returned from Upstox v3")
        return pd.DataFrame()

    # Candle format: [timestamp, open, high, low, close, volume, oi]
    df = pd.DataFrame(candles, columns=[
        "datetime", "open", "high", "low", "close", "volume", "oi",
    ])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")
    df = df[["open", "high", "low", "close", "volume"]]

    # Sort chronologically (Upstox returns newest first)
    df = df.sort_index()

    return df


def _fetch_v3_chunked(
    instrument_key: str,
    unit: str,
    multiplier: str,
    from_date: str,
    to_date: str,
) -> pd.DataFrame:
    """
    Fetch candles in date chunks to handle Upstox v3 date range limits.

    Intraday intervals (minutes): max 28-day chunks.
    Daily intervals: max 365-day chunks.
    """
    max_days = _V3_MAX_CHUNK_DAYS.get(unit, 28)

    start_dt = datetime.strptime(from_date, "%Y-%m-%d")
    end_dt = datetime.strptime(to_date, "%Y-%m-%d")

    all_frames = []
    chunk_start = start_dt

    while chunk_start < end_dt:
        chunk_end = min(chunk_start + timedelta(days=max_days), end_dt)
        cs = chunk_start.strftime("%Y-%m-%d")
        ce = chunk_end.strftime("%Y-%m-%d")

        df = _fetch_v3_candles(instrument_key, unit, multiplier, cs, ce)
        if not df.empty:
            all_frames.append(df)

        chunk_start = chunk_end

    if not all_frames:
        return pd.DataFrame()

    combined = pd.concat(all_frames)
    combined = combined[~combined.index.duplicated(keep="first")]
    combined = combined.sort_index()
    return combined


def fetch_ohlcv(
    symbol: str,
    strategy_name: str,
    start: str,
    end: str,
    market_config,
) -> pd.DataFrame:
    """
    Fetch OHLCV data for a given symbol.

    - backtest mode: yfinance (daily or intraday bars)
    - paper/live mode: Upstox v3 API (native 15-min bars)

    Args:
        symbol: Ticker symbol (e.g. 'RELIANCE.NS').
        strategy_name: Key into STRATEGY_TIMEFRAMES for resolution.
        start: Start date string 'YYYY-MM-DD'.
        end: End date string 'YYYY-MM-DD'.
        market_config: Market configuration module with TIMEZONE etc.

    Returns:
        DataFrame with lowercase columns [open, high, low, close, volume]
        and a timezone-aware datetime index in the market's local timezone.
        Returns empty DataFrame on failure.
    """
    timeframe = _resolve_timeframe(strategy_name)
    tz = pytz.timezone(market_config.TIMEZONE)

    logger.info(
        "Fetching %s | %s | %s -> %s | tf=%s | mode=%s",
        symbol, market_config.EXCHANGE, start, end,
        timeframe, settings.DATA_MODE,
    )

    # ── Paper/live mode → Upstox v3 API ────────────────────
    if settings.DATA_MODE in ("paper", "live"):
        instrument_key = resolve_instrument_key(symbol)
        if not instrument_key:
            logger.error("Cannot resolve Upstox key for %s", symbol)
            return pd.DataFrame()

        unit, multiplier = _upstox_v3_interval(timeframe)
        df = _fetch_v3_chunked(instrument_key, unit, multiplier, start, end)

        if df.empty:
            logger.warning("Upstox returned no data for %s, falling back to yfinance", symbol)
            return _fetch_yfinance(symbol, timeframe, start, end, tz)

        # Ensure timezone-aware index
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert(tz)
        else:
            df.index = df.index.tz_convert(tz)

        df.index.name = "datetime"

        logger.info(
            "Fetched %s (Upstox v3) -- %d rows | %s -> %s",
            symbol, len(df),
            df.index[0].strftime("%Y-%m-%d %H:%M") if len(df) else "N/A",
            df.index[-1].strftime("%Y-%m-%d %H:%M") if len(df) else "N/A",
        )
        return df

    # ── Backtest mode → yfinance ────────────────────────────
    return _fetch_yfinance(symbol, timeframe, start, end, tz)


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


def fetch_regime_data(
    regime_symbol: str,
    market_config,
) -> pd.DataFrame:
    """
    Fetch DAILY OHLCV for the regime index symbol.

    Always uses daily bars regardless of strategy timeframe or DATA_MODE.
    In paper/live mode, uses Upstox v3 for Nifty 50 data.

    Args:
        regime_symbol: Index ticker (e.g. '^NSEI').
        market_config: Market configuration module.

    Returns:
        DataFrame with lowercase OHLCV columns and timezone-aware index.
    """
    tz = pytz.timezone(market_config.TIMEZONE)

    # Extend start date to ensure EMA(200) warmup has enough daily bars
    warmup_days = settings.REGIME_EMA_PERIOD + 100  # 300 days buffer
    extended_start = (
        datetime.strptime(settings.BACKTEST_START, "%Y-%m-%d")
        - timedelta(days=warmup_days)
    ).strftime("%Y-%m-%d")

    logger.info(
        "Fetching regime data for %s (daily) | %s -> %s (extended from %s)",
        regime_symbol, extended_start, settings.BACKTEST_END, settings.BACKTEST_START,
    )

    if settings.DATA_MODE in ("paper", "live"):
        regime_key = resolve_instrument_key(regime_symbol)
        if regime_key:
            df = _fetch_v3_chunked(
                regime_key, "days", "1",
                extended_start, settings.BACKTEST_END,
            )
            if not df.empty:
                if df.index.tz is None:
                    df.index = df.index.tz_localize("UTC").tz_convert(tz)
                else:
                    df.index = df.index.tz_convert(tz)
                df.index.name = "datetime"
                logger.info("Fetched regime %s (Upstox v3) -- %d daily rows", regime_symbol, len(df))
                return df
        logger.warning("Upstox regime data unavailable, falling back to yfinance")

    return _fetch_yfinance(
        regime_symbol, "1d",
        extended_start, settings.BACKTEST_END, tz,
    )
