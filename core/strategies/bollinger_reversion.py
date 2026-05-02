"""
Bollinger Mean Reversion strategy.

Trades reversion to the Bollinger middle band when price closes
outside the outer band, with RSI confirmation and an optional
volume filter.

Entry logic:
  LONG  — close below lower band + RSI oversold + volume confirmation
  SHORT — close above upper band + RSI overbought + volume confirmation

Target: price returns toward the middle band (SMA mean-reversion).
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
from core.risk.manager import is_within_trading_hours

logger = logging.getLogger(__name__)


class BollingerReversion(BaseStrategy):
    """
    Bollinger Band mean-reversion strategy.

    Enters when price closes outside the outer band with RSI
    confirmation. Targets reversion toward the middle band.
    """

    def __init__(self, market_config):
        super().__init__(market_config)

    @property
    def name(self) -> str:
        return "bollinger_reversion"

    def _get_entry_cutoff(self):
        """Get the entry cutoff time for this market."""
        if self.market_config.EXCHANGE == "NSE":
            return settings.BOLL_ENTRY_CUTOFF_INDIA
        return settings.BOLL_ENTRY_CUTOFF_USA

    def _is_past_cutoff(self, timestamp):
        """Check if current time is past the entry cutoff."""
        cutoff_str = self._get_entry_cutoff()
        cutoff_parts = cutoff_str.split(":")
        cutoff_hour = int(cutoff_parts[0])
        cutoff_min = int(cutoff_parts[1])

        if hasattr(timestamp, "tz_convert") and timestamp.tzinfo is not None:
            local_time = timestamp.tz_convert(self.market_config.TIMEZONE)
        else:
            local_time = timestamp

        return (local_time.hour > cutoff_hour or
                (local_time.hour == cutoff_hour and local_time.minute >= cutoff_min))

    def entry_signal(self, df, index):
        """
        Evaluate Bollinger entry conditions at a given candle index.

        Returns "long", "short", or "none".
        """
        # Need warmup for bands + RSI + volume MA
        warmup = max(settings.BOLL_PERIOD, settings.DIV_RSI_PERIOD,
                     settings.DIV_VOLUME_LOOKBACK)
        if index < warmup:
            return "none"

        current_date = df.index[index]

        close = df["close"].iloc[index]
        bb_mid = df["bb_middle"].iloc[index]
        bb_upper = df["bb_upper"].iloc[index]
        bb_lower = df["bb_lower"].iloc[index]
        rsi = df["rsi"].iloc[index]
        atr = df["atr"].iloc[index]
        volume = df["volume"].iloc[index]
        volume_ma = df["volume_ma"].iloc[index]

        if (pd.isna(bb_mid) or pd.isna(bb_upper) or pd.isna(bb_lower)
                or pd.isna(rsi) or pd.isna(atr) or atr <= 0
                or pd.isna(volume_ma) or volume_ma <= 0
                or bb_mid <= 0):
            return "none"

        if self._is_past_cutoff(current_date):
            return "none"

        if not is_within_trading_hours(current_date, self.market_config):
            return "none"

        if not is_tradeable(atr, close, self.market_config):
            return "none"

        # Skip squeezes — bands too tight means no reversion edge
        bandwidth_pct = (bb_upper - bb_lower) / bb_mid
        if bandwidth_pct < settings.BOLL_MIN_BANDWIDTH_PCT:
            return "none"

        vol_ok = volume > volume_ma * settings.BOLL_VOLUME_MULT

        # ── LONG — close below lower band, RSI oversold ──
        if (close <= bb_lower
                and rsi <= settings.BOLL_RSI_OVERSOLD
                and vol_ok):
            logger.debug(
                "BOLL LONG at %s | close=%.2f < lower=%.2f | RSI=%.1f | bw=%.3f%%",
                current_date, close, bb_lower, rsi, bandwidth_pct * 100,
            )
            return "long"

        # ── SHORT — close above upper band, RSI overbought ──
        if (self.market_config.ALLOW_SHORT
                and close >= bb_upper
                and rsi >= settings.BOLL_RSI_OVERBOUGHT
                and vol_ok):
            logger.debug(
                "BOLL SHORT at %s | close=%.2f > upper=%.2f | RSI=%.1f | bw=%.3f%%",
                current_date, close, bb_upper, rsi, bandwidth_pct * 100,
            )
            return "short"

        return "none"

    def exit_signal(self, df, index, position):
        """
        Evaluate exit conditions for a Bollinger position.

        Priority order:
          1. Hard stop loss
          2. Trailing stop
          3. Breakeven stop
          4. Take profit
          5. Middle-band touch (mean-reversion target)
          6. Time stop
        """
        close = df["close"].iloc[index]
        bb_mid = df["bb_middle"].iloc[index]
        direction = position["direction"]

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

        # Priority 5: MIDDLE-BAND TOUCH — mean-reversion target reached
        if pd.notna(bb_mid):
            if direction == "long" and close >= bb_mid:
                return (True, "bb_middle_touch")
            if direction == "short" and close <= bb_mid:
                return (True, "bb_middle_touch")

        # Priority 6: TIME STOP
        candles_held = position.get("candles_held", 0)
        if candles_held >= settings.BOLL_TIME_STOP_BARS:
            return (True, "time_stop")

        return (False, "none")
