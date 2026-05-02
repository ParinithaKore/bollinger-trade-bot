"""
EMA Crossover Momentum strategy (daily bars).

Trend-following on daily timeframe where 2-5% moves easily
overcome transaction costs. Uses EMA9/21 crossover with EMA200
macro filter and ADX trend strength confirmation.

Entry logic:
  LONG  — EMA9 crosses above EMA21 + price above EMA200 + ADX > threshold + volume
  SHORT — EMA9 crosses below EMA21 + price below EMA200 + ADX > threshold + volume

All parameters from core.settings — zero hardcoded numbers.
"""

import logging
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from core import settings
from core.strategies.base_strategy import BaseStrategy
from core.filters.volatility_filter import is_tradeable

logger = logging.getLogger(__name__)


class MomentumDaily(BaseStrategy):
    """
    EMA Crossover Momentum strategy for daily bars.

    Enters on EMA fast/slow crossover with macro trend and ADX confirmation.
    Designed for daily timeframe where moves are large enough to overcome costs.
    """

    def __init__(self, market_config):
        super().__init__(market_config)

    @property
    def name(self) -> str:
        return "momentum_daily"

    def entry_signal(self, df, index):
        """
        Evaluate momentum entry conditions at a given candle index.

        Returns "long", "short", or "none".
        """
        # Need enough warmup for EMA200 + crossover detection
        if index < 201:
            return "none"

        # Current and previous bar values
        close = df["close"].iloc[index]
        ema_fast = df["ema_fast"].iloc[index]
        ema_slow = df["ema_slow"].iloc[index]
        ema_macro = df["ema_macro"].iloc[index]
        adx = df["adx"].iloc[index]
        atr = df["atr"].iloc[index]
        volume = df["volume"].iloc[index]
        volume_ma = df["volume_ma"].iloc[index]
        rsi = df["rsi"].iloc[index]

        # Previous bar EMAs for crossover detection
        prev_ema_fast = df["ema_fast"].iloc[index - 1]
        prev_ema_slow = df["ema_slow"].iloc[index - 1]

        # Validate data
        if (pd.isna(ema_fast) or pd.isna(ema_slow) or pd.isna(ema_macro)
                or pd.isna(prev_ema_fast) or pd.isna(prev_ema_slow)
                or pd.isna(atr) or atr <= 0
                or pd.isna(adx) or pd.isna(volume_ma) or volume_ma <= 0
                or pd.isna(rsi)):
            return "none"

        # Volatility filter
        if not is_tradeable(atr, close, self.market_config):
            return "none"

        # ADX trend strength filter (can be disabled with MOM_ADX_MIN=0)
        if settings.MOM_ADX_MIN > 0 and adx < settings.MOM_ADX_MIN:
            return "none"

        # Volume confirmation
        vol_ok = volume > volume_ma * settings.MOM_VOLUME_MULT

        # ── LONG — EMA fast crosses above slow + above macro ──
        cross_up = (prev_ema_fast <= prev_ema_slow) and (ema_fast > ema_slow)
        if (cross_up
                and close > ema_macro
                and rsi < settings.MOM_RSI_LONG_MAX
                and vol_ok):
            logger.debug(
                "MOM LONG at %s | EMA%d=%.2f > EMA%d=%.2f | ADX=%.1f",
                df.index[index], settings.MOM_EMA_FAST, ema_fast,
                settings.MOM_EMA_SLOW, ema_slow, adx,
            )
            return "long"

        # ── SHORT — EMA fast crosses below slow + below macro ──
        cross_down = (prev_ema_fast >= prev_ema_slow) and (ema_fast < ema_slow)
        if (self.market_config.ALLOW_SHORT
                and cross_down
                and close < ema_macro
                and rsi > settings.MOM_RSI_SHORT_MIN
                and vol_ok):
            logger.debug(
                "MOM SHORT at %s | EMA%d=%.2f < EMA%d=%.2f | ADX=%.1f",
                df.index[index], settings.MOM_EMA_FAST, ema_fast,
                settings.MOM_EMA_SLOW, ema_slow, adx,
            )
            return "short"

        return "none"

    def exit_signal(self, df, index, position):
        """
        Evaluate exit conditions for a momentum position.

        Priority order:
          1. Hard stop loss
          2. Trailing stop
          3. Breakeven stop
          4. Take profit
          5. EMA cross-back (trend reversal)
          6. Minimum hold filter
        """
        close = df["close"].iloc[index]
        direction = position["direction"]
        candles_held = position.get("candles_held", 0)

        # Priority 1: HARD STOP LOSS
        if direction == "long" and close <= position["stop_loss"]:
            return (True, "stop_loss")
        if direction == "short" and close >= position["stop_loss"]:
            return (True, "stop_loss")

        # Priority 2: TRAILING STOP
        if "trailing_stop" in position:
            if direction == "long" and close <= position["trailing_stop"]:
                return (True, "trailing_stop")
            if direction == "short" and close >= position["trailing_stop"]:
                return (True, "trailing_stop")

        # Priority 3: BREAKEVEN STOP
        if position.get("breakeven_active", False):
            if direction == "long" and close <= position["entry_price"]:
                return (True, "breakeven")
            if direction == "short" and close >= position["entry_price"]:
                return (True, "breakeven")

        # Priority 4: TAKE PROFIT
        if direction == "long" and close >= position["take_profit"]:
            return (True, "take_profit")
        if direction == "short" and close <= position["take_profit"]:
            return (True, "take_profit")

        # Priority 5: EMA CROSS-BACK — trend reversal
        # Only after minimum hold period to avoid whipsaws
        if candles_held >= settings.MOM_HOLD_MIN_BARS:
            ema_fast = df["ema_fast"].iloc[index]
            ema_slow = df["ema_slow"].iloc[index]
            if pd.notna(ema_fast) and pd.notna(ema_slow):
                if direction == "long" and ema_fast < ema_slow:
                    return (True, "ema_crossback")
                if direction == "short" and ema_fast > ema_slow:
                    return (True, "ema_crossback")

        return (False, "none")
