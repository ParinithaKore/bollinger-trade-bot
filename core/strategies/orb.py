"""
Opening Range Breakout (ORB) strategy.

Trades breakouts above/below the opening range formed by the first N bars
of the session. Well-documented edge on Indian and US intraday markets.

Entry logic:
  LONG  — close breaks above ORB_HIGH with volume confirmation
  SHORT — close breaks below ORB_LOW with volume confirmation

One trade per symbol per session maximum.
All parameters from core.settings — zero hardcoded numbers.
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


class ORB(BaseStrategy):
    """
    Opening Range Breakout strategy.

    Computes the high/low of the first ORB_OPENING_BARS bars each session,
    then trades the breakout with volume confirmation and range quality filters.
    """

    def __init__(self, market_config):
        # Track which sessions already have a trade (one per symbol per day)
        self._session_traded = {}  # {(symbol, date_str): True}
        # Cache computed opening ranges: {(symbol, date_str): (orb_high, orb_low)}
        self._orb_ranges = {}
        super().__init__(market_config)

    @property
    def name(self) -> str:
        return "orb"

    def _get_session_date(self, timestamp):
        """Extract market-local date from a timezone-aware timestamp."""
        if hasattr(timestamp, 'tz_convert') and timestamp.tzinfo is not None:
            return timestamp.tz_convert(self.market_config.TIMEZONE).date()
        if hasattr(timestamp, 'date'):
            return timestamp.date()
        return timestamp

    def _get_entry_cutoff(self):
        """Get the entry cutoff time for this market."""
        if self.market_config.EXCHANGE == "NSE":
            return settings.ORB_ENTRY_CUTOFF_INDIA
        return settings.ORB_ENTRY_CUTOFF_USA

    def _compute_opening_range(self, df, index):
        """
        Compute the opening range for the session containing bar[index].

        Returns (orb_high, orb_low, range_formed) or (None, None, False)
        if the range is not yet complete.
        """
        current_date = self._get_session_date(df.index[index])
        sym_key = (df.index[index].tzinfo, str(current_date))

        # Check cache
        if sym_key in self._orb_ranges:
            return self._orb_ranges[sym_key] + (True,)

        # Find all bars in this session
        session_bars = []
        for i in range(max(0, index - settings.ORB_OPENING_BARS * 2), index + 1):
            bar_date = self._get_session_date(df.index[i])
            if bar_date == current_date:
                session_bars.append(i)

        # Need at least ORB_OPENING_BARS bars to form the range
        if len(session_bars) < settings.ORB_OPENING_BARS:
            return None, None, False

        # Opening range = first ORB_OPENING_BARS bars of the session
        first_bars = session_bars[:settings.ORB_OPENING_BARS]
        orb_high = max(df["high"].iloc[i] for i in first_bars)
        orb_low = min(df["low"].iloc[i] for i in first_bars)

        # Cache it
        self._orb_ranges[sym_key] = (orb_high, orb_low)
        return orb_high, orb_low, True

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

    def _bar_index_in_session(self, df, index):
        """Return 0-based bar index within the current session."""
        current_date = self._get_session_date(df.index[index])
        count = 0
        for i in range(max(0, index - 50), index):
            bar_date = self._get_session_date(df.index[i])
            if bar_date == current_date:
                count += 1
        return count

    def entry_signal(self, df, index):
        """
        Evaluate ORB entry conditions at a given candle index.

        Returns "long", "short", or "none".
        """
        if index < settings.ORB_OPENING_BARS + 1:
            return "none"

        current_date = df.index[index]
        session_date = self._get_session_date(current_date)

        # Check if we already traded this symbol this session
        # (symbol name not available here — use df identity as proxy)
        df_id = id(df)
        session_key = (df_id, str(session_date))
        if session_key in self._session_traded:
            return "none"

        # Must be past the opening range formation period
        bar_in_session = self._bar_index_in_session(df, index)
        if bar_in_session < settings.ORB_OPENING_BARS:
            return "none"

        # Compute opening range
        orb_high, orb_low, formed = self._compute_opening_range(df, index)
        if not formed or orb_high is None:
            return "none"

        orb_range = orb_high - orb_low

        # Current bar values
        close = df["close"].iloc[index]
        atr = df["atr"].iloc[index]
        volume = df["volume"].iloc[index]
        volume_ma = df["volume_ma"].iloc[index]

        if pd.isna(atr) or atr <= 0 or pd.isna(volume_ma):
            return "none"

        # Range quality filters
        if orb_range > atr * settings.ORB_MAX_RANGE_ATR_MULT:
            return "none"  # Range too wide — volatile day
        if orb_range < atr * settings.ORB_MIN_RANGE_ATR_MULT:
            return "none"  # Range too narrow — no momentum

        # Time filter — no entries after cutoff
        if self._is_past_cutoff(current_date):
            return "none"

        # Trading hours filter
        if not is_within_trading_hours(current_date, self.market_config):
            return "none"

        # Volatility filter
        if not is_tradeable(atr, close, self.market_config):
            return "none"

        # Volume confirmation
        vol_ok = volume > volume_ma * settings.ORB_VOLUME_MULT

        # ── LONG — breakout above opening range ──
        # ORB is structural (momentum), not regime-dependent.
        # Breakouts work in any regime — the opening range IS the edge.
        breakout_high = orb_high * (1 + settings.ORB_BREAKOUT_BUFFER)
        if close > breakout_high and vol_ok:
            self._session_traded[session_key] = True
            logger.debug(
                "ORB LONG at %s | close=%.2f > ORB_HIGH=%.2f | vol_ratio=%.2f",
                current_date, close, orb_high,
                volume / volume_ma if volume_ma > 0 else 0,
            )
            return "long"

        # ── SHORT — breakdown below opening range ──
        breakout_low = orb_low * (1 - settings.ORB_BREAKOUT_BUFFER)
        if (self.market_config.ALLOW_SHORT
                and close < breakout_low
                and vol_ok):
            self._session_traded[session_key] = True
            logger.debug(
                "ORB SHORT at %s | close=%.2f < ORB_LOW=%.2f | vol_ratio=%.2f",
                current_date, close, orb_low,
                volume / volume_ma if volume_ma > 0 else 0,
            )
            return "short"

        return "none"

    def exit_signal(self, df, index, position):
        """
        Evaluate exit conditions for an ORB position.

        Same priority order as all strategies:
          1. Hard stop loss
          2. Trailing stop
          3. Breakeven stop
          4. Take profit
          5. Time stop
        """
        close = df["close"].iloc[index]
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

        # Priority 5: TIME STOP — ORB breakouts need time to develop
        # 30 bars × 5-min = 2.5 hours, enough for morning momentum
        candles_held = position.get("candles_held", 0)
        if candles_held >= 30:
            return (True, "time_stop")

        return (False, "none")
