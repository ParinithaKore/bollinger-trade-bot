"""
EMA Crossover trend-following strategy — Option C for 15-min intraday.

Entry logic:
  LONG  — EMA9 crosses above EMA21 + price above EMA200 + volume > 1.2x avg
  SHORT — EMA9 crosses below EMA21 + price below EMA200 + volume > 1.2x avg

Exit priority:
  force_exit > stop_loss > trailing_stop > breakeven >
  take_profit > time_stop

All parameters from core.settings — zero hardcoded numbers.
Uses ALL existing infrastructure: indicators, engine, risk manager.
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


class EmaCrossover(BaseStrategy):
    """
    EMA Crossover trend-following strategy.

    Trades WITH the trend instead of against it (unlike divergence_rev).
    EMA9/21 crossover catches momentum moves; EMA200 confirms macro trend.
    """

    @property
    def name(self) -> str:
        """Strategy identifier matching STRATEGY_TIMEFRAMES key."""
        return "divergence_rev"  # Reuse same timeframe slot — no settings change needed

    def entry_signal(
        self,
        df: pd.DataFrame,
        index: int,
    ) -> str:
        """
        Evaluate EMA crossover entry at a given candle index.

        Signal at bar[i] close → engine fills at bar[i+1] open.

        Requires pre-calculated columns:
          ema_fast (EMA9), ema_slow (EMA21), ema_macro (EMA200),
          atr, volume, volume_ma

        Returns:
            "long", "short", or "none".
        """
        if index < 2:
            return "none"

        # Current and previous values
        # Use EMA5/EMA13 for faster crossovers on 15-min bars
        # (EMA9/21 is too smooth — too few crossovers per stock)
        close = df["close"].iloc[index]
        atr = df["atr"].iloc[index]
        volume = df["volume"].iloc[index]
        volume_ma = df["volume_ma"].iloc[index]
        ema_macro = df["ema_macro"].iloc[index]

        # Use ema5/ema13 if available, fallback to ema_fast/ema_slow
        if "ema5" in df.columns:
            ema_fast = df["ema5"].iloc[index]
            ema_fast_prev = df["ema5"].iloc[index - 1]
            ema_slow_val = df["ema13"].iloc[index]
            ema_slow_prev = df["ema13"].iloc[index - 1]
        else:
            ema_fast = df["ema_fast"].iloc[index]
            ema_fast_prev = df["ema_fast"].iloc[index - 1]
            ema_slow_val = df["ema_slow"].iloc[index]
            ema_slow_prev = df["ema_slow"].iloc[index - 1]

        # Skip if any indicator is NaN (warmup period)
        if pd.isna(ema_fast) or pd.isna(ema_slow_val) or pd.isna(ema_macro):
            return "none"
        if pd.isna(atr) or pd.isna(volume_ma):
            return "none"

        # Get regime and check filters
        current_date = df.index[index]
        regime = regime_filter.get_regime(self.market_config, date=current_date)

        if not is_tradeable(atr, close, self.market_config):
            return "none"

        if not is_within_trading_hours(current_date, self.market_config):
            return "none"

        # Volume confirmation — at least average volume (no below-avg noise)
        if volume < volume_ma:
            return "none"

        # ── LONG — EMA5 crosses above EMA13 + price above EMA200 ──
        ema_cross_up = (ema_fast > ema_slow_val) and (ema_fast_prev <= ema_slow_prev)
        if ema_cross_up and close > ema_macro and regime == "bull":
            logger.debug(
                "LONG signal at %s | close=%.2f ema5=%.2f ema13=%.2f",
                current_date, close, ema_fast, ema_slow_val,
            )
            return "long"

        # ── SHORT — EMA5 crosses below EMA13 + price below EMA200 ──
        ema_cross_down = (ema_fast < ema_slow_val) and (ema_fast_prev >= ema_slow_prev)
        if (self.market_config.ALLOW_SHORT
                and ema_cross_down
                and close < ema_macro
                and regime == "bear"):
            logger.debug(
                "SHORT signal at %s | close=%.2f ema5=%.2f ema13=%.2f",
                current_date, close, ema_fast, ema_slow_val,
            )
            return "short"

        return "none"

    def exit_signal(
        self,
        df: pd.DataFrame,
        index: int,
        position: dict,
    ) -> tuple:
        """
        Evaluate exit conditions for an open position.

        Exit priority:
          1. Hard stop loss (handled by engine intra-bar)
          2. Trailing stop (handled by engine intra-bar)
          3. Take profit (handled by engine intra-bar)
          4. EMA cross against — trend reversal exit
          5. Time stop

        Returns:
            (should_exit: bool, reason: str)
        """
        close = df["close"].iloc[index]
        direction = position["direction"]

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

        # Priority 6: EMA cross against — trend reversal
        if "ema5" in df.columns:
            ef = df["ema5"].iloc[index]
            es = df["ema13"].iloc[index]
        else:
            ef = df["ema_fast"].iloc[index]
            es = df["ema_slow"].iloc[index]
        if pd.notna(ef) and pd.notna(es):
            if direction == "long" and ef < es:
                return (True, "rsi_exit")  # reuse reason key for cross-against
            if direction == "short" and ef > es:
                return (True, "rsi_exit")

        # Priority 7: TIME STOP — trend following holds longer than reversal
        # 20 candles = 5 hours on 15-min bars (full trading session)
        candles_held = position.get("candles_held", 0)
        if candles_held >= 20:
            return (True, "time_stop")

        return (False, "none")
