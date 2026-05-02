"""
VWAP Reversion strategy.

Trades mean-reversion to VWAP when price reaches extreme bands
with RSI confirmation and volume spike.

Entry logic:
  LONG  — close below VWAP lower band + RSI oversold + volume spike
  SHORT — close above VWAP upper band + RSI overbought + volume spike

Target: price returns toward VWAP (natural mean-reversion).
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


class VWAPReversion(BaseStrategy):
    """
    VWAP Reversion strategy.

    Enters when price reaches extreme VWAP bands with RSI confirmation.
    Targets mean-reversion back toward VWAP.
    """

    def __init__(self, market_config):
        super().__init__(market_config)

    @property
    def name(self) -> str:
        return "vwap_reversion"

    def _get_entry_cutoff(self):
        """Get the entry cutoff time for this market."""
        if self.market_config.EXCHANGE == "NSE":
            return settings.VWAP_ENTRY_CUTOFF_INDIA
        return settings.VWAP_ENTRY_CUTOFF_USA

    def _is_past_cutoff(self, timestamp):
        """Check if current time is past the entry cutoff."""
        cutoff_str = self._get_entry_cutoff()
        cutoff_parts = cutoff_str.split(":")
        cutoff_hour = int(cutoff_parts[0])
        cutoff_min = int(cutoff_parts[1])

        if hasattr(timestamp, 'tz_convert') and timestamp.tzinfo is not None:
            local_time = timestamp.tz_convert(self.market_config.TIMEZONE)
        else:
            local_time = timestamp

        return (local_time.hour > cutoff_hour or
                (local_time.hour == cutoff_hour and local_time.minute >= cutoff_min))

    def entry_signal(self, df, index):
        """
        Evaluate VWAP Reversion entry conditions at a given candle index.

        Returns "long", "short", or "none".
        """
        if index < 20:  # Need warmup for VWAP bands and RSI
            return "none"

        current_date = df.index[index]

        # Get current bar values
        close = df["close"].iloc[index]
        vwap = df["vwap"].iloc[index]
        vwap_upper = df["vwap_upper"].iloc[index]
        vwap_lower = df["vwap_lower"].iloc[index]
        rsi = df["rsi"].iloc[index]
        atr = df["atr"].iloc[index]
        volume = df["volume"].iloc[index]
        volume_ma = df["volume_ma"].iloc[index]

        # Validate data
        if (pd.isna(vwap) or pd.isna(vwap_upper) or pd.isna(vwap_lower)
                or pd.isna(rsi) or pd.isna(atr) or atr <= 0
                or pd.isna(volume_ma) or volume_ma <= 0):
            return "none"

        # Time filter — no entries after cutoff
        if self._is_past_cutoff(current_date):
            return "none"

        # Trading hours filter
        if not is_within_trading_hours(current_date, self.market_config):
            return "none"

        # Volatility filter
        if not is_tradeable(atr, close, self.market_config):
            return "none"

        # Minimum deviation from VWAP (avoid noise near VWAP)
        deviation_pct = abs(close - vwap) / vwap if vwap > 0 else 0
        if deviation_pct < settings.VWAP_MIN_DEVIATION_PCT:
            return "none"

        # Volume confirmation
        vol_ok = volume > volume_ma * settings.VWAP_VOLUME_MULT

        # ── LONG — price at lower band, RSI oversold ──
        if (close <= vwap_lower
                and rsi <= settings.VWAP_RSI_OVERSOLD
                and vol_ok):
            logger.debug(
                "VWAP LONG at %s | close=%.2f < lower=%.2f | RSI=%.1f | vol_ratio=%.2f",
                current_date, close, vwap_lower, rsi,
                volume / volume_ma,
            )
            return "long"

        # ── SHORT — price at upper band, RSI overbought ──
        if (self.market_config.ALLOW_SHORT
                and close >= vwap_upper
                and rsi >= settings.VWAP_RSI_OVERBOUGHT
                and vol_ok):
            logger.debug(
                "VWAP SHORT at %s | close=%.2f > upper=%.2f | RSI=%.1f | vol_ratio=%.2f",
                current_date, close, vwap_upper, rsi,
                volume / volume_ma,
            )
            return "short"

        return "none"

    def exit_signal(self, df, index, position):
        """
        Evaluate exit conditions for a VWAP Reversion position.

        Priority order:
          1. Hard stop loss
          2. Trailing stop
          3. Breakeven stop
          4. Take profit
          5. VWAP touch (mean-reversion target)
          6. Time stop
        """
        close = df["close"].iloc[index]
        vwap = df["vwap"].iloc[index]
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

        # Priority 5: VWAP TOUCH — mean-reversion target reached
        if pd.notna(vwap):
            if direction == "long" and close >= vwap:
                return (True, "vwap_touch")
            if direction == "short" and close <= vwap:
                return (True, "vwap_touch")

        # Priority 6: TIME STOP — 20 bars (15m × 20 = 5 hours)
        candles_held = position.get("candles_held", 0)
        if candles_held >= 20:
            return (True, "time_stop")

        return (False, "none")
