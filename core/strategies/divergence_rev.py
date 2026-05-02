"""
Divergence Reversal strategy — PRIMARY strategy for Phase 1.

RSI divergence + trend confirmation + volume filter.
All parameters from core.settings and market config ONLY.
ZERO raw numbers in this file.
"""

import logging
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from core import settings
from core.strategies.base_strategy import BaseStrategy
from core.filters import regime_filter
from core.filters.volatility_filter import is_tradeable
from core.risk.manager import is_within_trading_hours

logger = logging.getLogger(__name__)


class DivergenceRev(BaseStrategy):
    """
    Divergence Reversal strategy.

    Entry logic:
      LONG — bullish divergence + uptrend confirmation + volume
      SHORT — bearish divergence + downtrend confirmation + volume

    Exit priority:
      force_exit > stop_loss > trailing_stop > breakeven >
      take_profit > rsi_exit > time_stop

    All thresholds from core.settings — zero hardcoded numbers.
    """

    @property
    def name(self) -> str:
        """Strategy identifier matching STRATEGY_TIMEFRAMES key."""
        return "divergence_rev"

    def entry_signal(
        self,
        df: pd.DataFrame,
        index: int,
    ) -> str:
        """
        Evaluate entry conditions at a given candle index.

        IMPORTANT — no lookahead contract:
          Signal is generated using bar[i] CLOSE (completed bar only).
          Engine must fill the entry at bar[i+1] OPEN — never same bar.
          This ensures no future data leaks into the signal.

        Requires pre-calculated columns in df:
          rsi, ema_fast, ema_slow, ema_macro, atr,
          volume_ma, bullish_div, bearish_div

        Args:
            df: OHLCV DataFrame with indicators.
            index: Current candle index (integer position).

        Returns:
            "long", "short", or "none".
        """
        # Need at least two previous candles for trend checks
        if index < 2:
            return "none"

        # Current values
        close = df["close"].iloc[index]
        prev_close = df["close"].iloc[index - 1]
        rsi = df["rsi"].iloc[index]
        ema_fast = df["ema_fast"].iloc[index]
        ema_fast_prev = df["ema_fast"].iloc[index - 1]
        ema_slow = df["ema_slow"].iloc[index]
        ema_slow_prev = df["ema_slow"].iloc[index - 1]
        ema_macro = df["ema_macro"].iloc[index]
        atr = df["atr"].iloc[index]
        volume = df["volume"].iloc[index]
        volume_ma = df["volume_ma"].iloc[index]

        # Divergence valid within a window — not just current candle.
        # Divergence fires on the dip, confirmation comes 1-3 candles later.
        window_start = max(0, index - settings.DIV_SIGNAL_WINDOW + 1)
        bullish_div = df["bullish_div"].iloc[window_start:index + 1].any()
        bearish_div = df["bearish_div"].iloc[window_start:index + 1].any()

        # Skip if any indicator is NaN (warmup period)
        if pd.isna(rsi) or pd.isna(ema_macro) or pd.isna(atr) or pd.isna(volume_ma):
            return "none"

        # Get regime for this date
        current_date = df.index[index]
        regime = regime_filter.get_regime(self.market_config, date=current_date)

        # Volatility filter
        if not is_tradeable(atr, close, self.market_config):
            return "none"

        # Time filter
        if not is_within_trading_hours(current_date, self.market_config):
            return "none"

        # ADX falling filter — trend exhaustion = reversal more likely.
        # Only enter when ADX is declining, indicating the current
        # trend is losing momentum and a divergence reversal is
        # more likely to succeed.
        if settings.ADX_MUST_BE_FALLING:
            adx_now = df["adx"].iloc[index] if "adx" in df.columns else None
            lookback_idx = max(0, index - settings.ADX_FALLING_LOOKBACK)
            adx_prev = df["adx"].iloc[lookback_idx] if "adx" in df.columns else None
            if adx_now is not None and adx_prev is not None:
                if pd.notna(adx_now) and pd.notna(adx_prev):
                    if adx_now >= adx_prev:
                        return "none"

        # EMA200 distance filter — price must be stretched enough
        # from the macro EMA to have room for mean reversion.
        # Too close to EMA200 = no stretch = no reversal edge.
        if settings.MIN_EMA200_DISTANCE_PCT > 0:
            if pd.notna(ema_macro) and ema_macro > 0:
                distance = abs(close - ema_macro) / ema_macro
                if distance < settings.MIN_EMA200_DISTANCE_PCT:
                    return "none"

        # ── LONG — Stock Must Be Going UP ───────────────────
        if self._check_long_conditions(
            close, prev_close, rsi, ema_fast, ema_fast_prev,
            ema_slow, ema_slow_prev, ema_macro,
            volume, volume_ma, bullish_div, regime,
        ):
            logger.debug(
                "LONG signal at %s | close=%.2f rsi=%.2f",
                current_date, close, rsi,
            )
            return "long"

        # ── SHORT — Stock Must Be Going DOWN ────────────────
        if self.market_config.ALLOW_SHORT and self._check_short_conditions(
            close, prev_close, rsi, ema_fast, ema_fast_prev,
            ema_slow, ema_slow_prev, ema_macro,
            volume, volume_ma, bearish_div, regime,
        ):
            logger.debug(
                "SHORT signal at %s | close=%.2f rsi=%.2f",
                current_date, close, rsi,
            )
            return "short"

        return "none"

    def _check_long_conditions(
        self,
        close: float,
        prev_close: float,
        rsi: float,
        ema_fast: float,
        ema_fast_prev: float,
        ema_slow: float,
        ema_slow_prev: float,
        ema_macro: float,
        volume: float,
        volume_ma: float,
        bullish_div: bool,
        regime: str,
    ) -> bool:
        """
        Check all long entry conditions. ALL must be True simultaneously.

        1. Trend turning up: EMA_fast rising + green candle
           Divergence catches the turn — EMA_fast may still be below EMA_slow
           but must be accelerating upward.
        2. RSI context: DIV_RSI_LONG_MIN < RSI < DIV_RSI_LONG_MAX
        3. Bullish divergence detected
        4. Volume confirmation: volume > volume_ma * DIV_VOLUME_MULTIPLIER
        5. Regime filter: regime == "bull"
        """
        # 1. Trend confirmation — EMA_fast rising + green candle (if required)
        if settings.REQUIRE_EMA_RISING and ema_fast <= ema_fast_prev:
            return False
        if settings.REQUIRE_GREEN_CANDLE and close <= prev_close:
            return False

        # 2. RSI context
        if rsi <= settings.DIV_RSI_LONG_MIN or rsi >= settings.DIV_RSI_LONG_MAX:
            return False

        # 3. Bullish divergence
        if not bullish_div:
            return False

        # 4. Volume confirmation
        if volume <= volume_ma * settings.DIV_VOLUME_MULTIPLIER:
            return False

        # 5. Regime filter
        if regime != "bull":
            return False

        return True

    def _check_short_conditions(
        self,
        close: float,
        prev_close: float,
        rsi: float,
        ema_fast: float,
        ema_fast_prev: float,
        ema_slow: float,
        ema_slow_prev: float,
        ema_macro: float,
        volume: float,
        volume_ma: float,
        bearish_div: bool,
        regime: str,
    ) -> bool:
        """
        Check all short entry conditions. ALL must be True simultaneously.

        1. Trend turning down: EMA_fast falling + red candle
           Divergence catches the turn — EMA_fast may still be above EMA_slow
           but must be decelerating downward.
        2. RSI context: DIV_RSI_SHORT_MIN < RSI < DIV_RSI_SHORT_MAX
        3. Bearish divergence detected
        4. Volume confirmation: volume > volume_ma * DIV_VOLUME_MULTIPLIER
        5. Regime filter: regime == "bear"
        """
        # 1. Trend confirmation — EMA_fast falling + red candle (if required)
        if settings.REQUIRE_EMA_RISING and ema_fast >= ema_fast_prev:
            return False
        if settings.REQUIRE_GREEN_CANDLE and close >= prev_close:
            return False

        # 2. RSI context
        if rsi <= settings.DIV_RSI_SHORT_MIN or rsi >= settings.DIV_RSI_SHORT_MAX:
            return False

        # 3. Bearish divergence
        if not bearish_div:
            return False

        # 4. Volume confirmation
        if volume <= volume_ma * settings.DIV_VOLUME_MULTIPLIER:
            return False

        # 5. Regime filter
        if regime != "bear":
            return False

        return True

    def exit_signal(
        self,
        df: pd.DataFrame,
        index: int,
        position: dict,
    ) -> tuple:
        """
        Evaluate exit conditions for an open position.

        Exit priority order:
          1. Force exit (end of day / session)
          2. Hard stop loss
          3. Trailing stop
          4. Breakeven stop
          5. Take profit
          6. RSI exit
          7. Time stop (max candles held)

        Args:
            df: OHLCV DataFrame with indicators.
            index: Current candle index.
            position: Dict with trade state.

        Returns:
            (should_exit: bool, reason: str)
        """
        close = df["close"].iloc[index]
        rsi = df["rsi"].iloc[index] if pd.notna(df["rsi"].iloc[index]) else None
        direction = position["direction"]

        # Priority 1: FORCE EXIT (handled by engine for daily bars)
        # In backtest mode with daily bars, force exit is same-day close.
        # Engine handles this — strategy doesn't need to check time.

        # Priority 2: HARD STOP LOSS
        if direction == "long" and close <= position["stop_loss"]:
            return (True, "stop_loss")
        if direction == "short" and close >= position["stop_loss"]:
            return (True, "stop_loss")

        # Priority 3: TRAILING STOP
        if "trailing_stop" in position:
            if direction == "long" and close <= position["trailing_stop"]:
                return (True, "trailing_stop")
            if direction == "short" and close >= position["trailing_stop"]:
                return (True, "trailing_stop")

        # Priority 4: BREAKEVEN STOP
        if position.get("breakeven_active", False):
            if direction == "long" and close <= position["entry_price"]:
                return (True, "breakeven")
            if direction == "short" and close >= position["entry_price"]:
                return (True, "breakeven")

        # Priority 5: TAKE PROFIT
        if direction == "long" and close >= position["take_profit"]:
            return (True, "take_profit")
        if direction == "short" and close <= position["take_profit"]:
            return (True, "take_profit")

        # Priority 6: RSI EXIT
        if rsi is not None:
            if direction == "long" and rsi > settings.DIV_RSI_EXIT_LONG:
                return (True, "rsi_exit")
            if direction == "short" and rsi < settings.DIV_RSI_EXIT_SHORT:
                return (True, "rsi_exit")

        # Priority 7: TIME STOP
        candles_held = position.get("candles_held", 0)
        if candles_held >= settings.DIV_TIME_STOP_CANDLES:
            return (True, "time_stop")

        return (False, "none")
