"""
Technical indicators module — pure pandas/numpy implementations.

Every function takes a DataFrame and period parameters.
ZERO hardcoded numbers — all values passed in from core.settings.
Returns pd.Series or pd.DataFrame as documented.

No external indicator dependency: RSI/EMA/ATR/ADX/MACD/SMA/BBands are
all implemented natively against the same conventions used by pandas-ta
(Wilder smoothing for RSI/ATR/ADX) so backtest results match.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing — exponential mean with alpha = 1/period."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def calculate_rsi(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculate RSI (Relative Strength Index) — Wilder's smoothing.

    Args:
        df: OHLCV DataFrame with 'close' column.
        period: RSI lookback period.

    Returns:
        pd.Series of RSI values (0-100 range after warmup).
    """
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = _wilder_ema(gain, period)
    avg_loss = _wilder_ema(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    logger.debug("RSI(%d) calculated — %d valid values", period, rsi.notna().sum())
    return rsi


def calculate_ema(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculate EMA (Exponential Moving Average).

    Uses span=period (alpha = 2/(period+1)), matching pandas-ta default.
    """
    ema = df["close"].ewm(span=period, adjust=False, min_periods=period).mean()
    logger.debug("EMA(%d) calculated — %d valid values", period, ema.notna().sum())
    return ema


def calculate_atr(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculate ATR (Average True Range) — Wilder's smoothing.

    Used for all SL/TP calculations — must always be positive after warmup.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(),
         (high - prev_close).abs(),
         (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = _wilder_ema(tr, period)
    logger.debug("ATR(%d) calculated — %d valid values", period, atr.notna().sum())
    return atr


def calculate_adx(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculate ADX (Average Directional Index) — Wilder's smoothing.

    ADX measures trend strength (not direction).
    Falling ADX = trend exhaustion = reversal more likely.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(),
         (high - prev_close).abs(),
         (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    atr = _wilder_ema(tr, period)
    plus_di = 100.0 * _wilder_ema(plus_dm, period) / atr.replace(0, np.nan)
    minus_di = 100.0 * _wilder_ema(minus_dm, period) / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = _wilder_ema(dx, period)

    logger.debug("ADX(%d) calculated — %d valid values", period, adx.notna().sum())
    return adx


def calculate_macd(
    df: pd.DataFrame,
    fast: int,
    slow: int,
    signal: int,
) -> pd.DataFrame:
    """
    Calculate MACD (Moving Average Convergence Divergence).

    Returns:
        pd.DataFrame with columns: 'macd', 'signal', 'histogram'.
    """
    fast_ema = df["close"].ewm(span=fast, adjust=False, min_periods=fast).mean()
    slow_ema = df["close"].ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd = fast_ema - slow_ema
    signal_line = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd - signal_line

    result = pd.DataFrame(index=df.index)
    result["macd"] = macd
    result["signal"] = signal_line
    result["histogram"] = histogram

    logger.debug(
        "MACD(%d,%d,%d) calculated — %d valid values",
        fast, slow, signal, result["macd"].notna().sum(),
    )
    return result


def calculate_volume_ma(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculate Simple Moving Average of volume.
    """
    vol_ma = df["volume"].rolling(window=period, min_periods=period).mean()
    logger.debug(
        "Volume MA(%d) calculated — %d valid values", period, vol_ma.notna().sum(),
    )
    return vol_ma


def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Calculate intraday VWAP (Volume Weighted Average Price).

    VWAP resets each session. For daily bars, VWAP = typical price.
    For intraday, accumulates (typical_price * volume) / cumulative_volume
    within each trading day.

    Args:
        df: OHLCV DataFrame with 'high', 'low', 'close', 'volume' columns.
            Index must be DatetimeIndex.

    Returns:
        pd.Series of VWAP values.
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    tp_vol = typical_price * df["volume"]

    # Group by date for session-level reset
    dates = df.index.date
    cum_tp_vol = tp_vol.groupby(dates).cumsum()
    cum_vol = df["volume"].groupby(dates).cumsum()

    vwap = cum_tp_vol / cum_vol
    vwap = vwap.replace([float("inf"), float("-inf")], float("nan"))

    logger.debug("VWAP calculated — %d valid values", vwap.notna().sum())
    return vwap


def calculate_vwap_bands(
    df: pd.DataFrame,
    vwap: pd.Series,
    mult: float,
) -> tuple:
    """
    Calculate VWAP standard deviation bands.

    Upper band = VWAP + mult * session_std
    Lower band = VWAP - mult * session_std

    The std dev is calculated as the expanding std of (close - VWAP)
    within each session, providing a dynamic volatility envelope.

    Args:
        df: OHLCV DataFrame.
        vwap: Pre-calculated VWAP Series.
        mult: Standard deviation multiplier for bands.

    Returns:
        Tuple of (upper_band, lower_band) as pd.Series.
    """
    deviation = df["close"] - vwap
    dates = df.index.date

    # Expanding std within each session
    std = deviation.groupby(dates).expanding().std().droplevel(0)
    # Fill early bars (std is NaN for first bar) with a small value
    std = std.fillna(0)

    upper = vwap + mult * std
    lower = vwap - mult * std

    logger.debug(
        "VWAP bands (mult=%.1f) calculated — %d valid values",
        mult, upper.notna().sum(),
    )
    return upper, lower


def calculate_bollinger_bands(
    df: pd.DataFrame,
    period: int,
    std: float,
) -> tuple:
    """
    Calculate Bollinger Bands using pandas-ta.

    Middle band = SMA(close, period)
    Upper band  = middle + std * rolling_std(close, period)
    Lower band  = middle - std * rolling_std(close, period)

    Args:
        df: OHLCV DataFrame with 'close' column.
        period: Lookback window for SMA / std dev.
        std: Standard-deviation multiplier for the bands.

    Returns:
        Tuple of (middle, upper, lower) as pd.Series.
    """
    close = df["close"]
    middle = close.rolling(window=period, min_periods=period).mean()
    rolling_std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + std * rolling_std
    lower = middle - std * rolling_std

    logger.debug(
        "Bollinger(%d, %.1f) calculated — %d valid values",
        period, std, middle.notna().sum(),
    )
    return middle, upper, lower


def detect_bullish_divergence(
    df: pd.DataFrame,
    rsi: pd.Series,
    lookback: int,
) -> pd.Series:
    """
    Detect classic bullish divergence.

    Bullish divergence occurs when:
      - Price made a lower low in the last `lookback` candles
      - RSI made a higher low in the same window
    This signals buyers stepping in — stock going up signal.

    Args:
        df: OHLCV DataFrame with 'low' column.
        rsi: Pre-calculated RSI Series (same index as df).
        lookback: Number of candles to look back for divergence.

    Returns:
        pd.Series of boolean values. True where bullish divergence detected.
    """
    result = pd.Series(False, index=df.index)

    price_low = df["low"]
    price_roll_min = price_low.rolling(window=lookback).min()
    rsi_values = rsi.copy()

    for i in range(lookback, len(df)):
        # Current candle's low is at or near the rolling minimum (lower low)
        current_price_low = price_low.iloc[i]
        prev_price_low = price_low.iloc[i - lookback:i].min()

        # Price made lower low
        if current_price_low > prev_price_low:
            continue

        # RSI at current low vs RSI at the previous low point
        prev_low_idx = price_low.iloc[i - lookback:i].idxmin()
        current_rsi = rsi_values.iloc[i]
        prev_rsi = rsi_values.loc[prev_low_idx] if pd.notna(prev_low_idx) else float("nan")

        if pd.isna(current_rsi) or pd.isna(prev_rsi):
            continue

        # RSI made higher low (divergence)
        if current_rsi > prev_rsi:
            result.iloc[i] = True

    bull_count = result.sum()
    logger.debug(
        "Bullish divergence (lookback=%d): %d signals found", lookback, bull_count,
    )
    return result


def detect_bearish_divergence(
    df: pd.DataFrame,
    rsi: pd.Series,
    lookback: int,
) -> pd.Series:
    """
    Detect classic bearish divergence.

    Bearish divergence occurs when:
      - Price made a higher high in the last `lookback` candles
      - RSI made a lower high in the same window
    This signals sellers stepping in — stock going down signal.

    Args:
        df: OHLCV DataFrame with 'high' column.
        rsi: Pre-calculated RSI Series (same index as df).
        lookback: Number of candles to look back for divergence.

    Returns:
        pd.Series of boolean values. True where bearish divergence detected.
    """
    result = pd.Series(False, index=df.index)

    price_high = df["high"]
    rsi_values = rsi.copy()

    for i in range(lookback, len(df)):
        # Current candle's high
        current_price_high = price_high.iloc[i]
        prev_price_high = price_high.iloc[i - lookback:i].max()

        # Price made higher high
        if current_price_high < prev_price_high:
            continue

        # RSI at current high vs RSI at the previous high point
        prev_high_idx = price_high.iloc[i - lookback:i].idxmax()
        current_rsi = rsi_values.iloc[i]
        prev_rsi = rsi_values.loc[prev_high_idx] if pd.notna(prev_high_idx) else float("nan")

        if pd.isna(current_rsi) or pd.isna(prev_rsi):
            continue

        # RSI made lower high (divergence)
        if current_rsi < prev_rsi:
            result.iloc[i] = True

    bear_count = result.sum()
    logger.debug(
        "Bearish divergence (lookback=%d): %d signals found", lookback, bear_count,
    )
    return result
