"""
Signal bot — scans all symbols for entry/exit signals using the active strategy.

Runs on a timer loop (configurable interval). For daily strategy (momentum_daily),
runs once after daily close. For intraday strategies, runs every candle interval.

Flow:
  1. Fetch latest OHLCV data for each symbol
  2. Add indicators (EMA, ATR, RSI, etc.)
  3. Check entry_signal() on last bar for symbols without open positions
  4. Check exit_signal() on last bar for symbols with open positions
  5. Push signals to shared_state for execution_bot to pick up
"""

import logging
import time
from datetime import datetime, date
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytz

from core import settings
from core.shared_state import state
from core.strategies.momentum_daily import MomentumDaily
from core.risk.manager import calculate_stop_loss, calculate_take_profit
from core.filters import regime_filter
from core.indicators.technical import (
    calculate_rsi, calculate_macd, calculate_atr,
    calculate_adx, calculate_ema,
)

logger = logging.getLogger(__name__)


class SignalBot:
    """
    Scans symbols for trading signals and pushes them to shared_state.

    Active strategy: momentum_daily
    Loaded (inactive): orb, vwap_reversion, divergence_rev
    """

    def __init__(self, market_name: str):
        self.market_name = market_name
        self.bot_name = f"signal_{market_name}"

        if market_name == "india":
            from markets.india import config as market_config
            from markets.india.data.fetcher import fetch_ohlcv
            from markets.india.data.preprocessor import clean_ohlcv
        else:
            from markets.usa import config as market_config
            from markets.usa.data.fetcher import fetch_ohlcv
            from markets.usa.data.preprocessor import clean_ohlcv

        self.market_config = market_config
        self.fetch_ohlcv = fetch_ohlcv
        self.clean_ohlcv = clean_ohlcv

        # Active strategy
        self.strategy = MomentumDaily(market_config)
        self.symbols = market_config.SYMBOLS

        # CHECK 1 — track signals queued today to block duplicates
        self._signals_queued_today: set = set()
        self._last_session_date: date | None = None

        logger.info(
            "SignalBot(%s) initialized — strategy=%s, symbols=%d",
            market_name, self.strategy.name, len(self.symbols),
        )

    def _reset_session_if_new_day(self):
        """CHECK 1 — Reset signals_queued_today at each session boundary."""
        today = date.today()
        if self._last_session_date != today:
            if self._last_session_date is not None:
                logger.info(
                    "Session boundary: %s → %s — resetting daily signal tracker",
                    self._last_session_date, today,
                )
            self._signals_queued_today = set()
            self._last_session_date = today

    def _get_completed_bar_index(self, df: pd.DataFrame) -> int:
        """
        CHECK 2 — Only use completed bars for signal generation.

        For daily bars: if market has not closed yet today, use
        the second-to-last bar (yesterday's completed bar).
        """
        if settings.DATA_MODE == "backtest" or len(df) < 2:
            return len(df) - 1

        # Determine market close time for this market
        tz_str = self.market_config.TIMEZONE
        tz = pytz.timezone(tz_str)
        now_local = datetime.now(tz)

        close_parts = self.market_config.MARKET_CLOSE.split(":")
        close_hour = int(close_parts[0])
        close_minute = int(close_parts[1])
        market_close = now_local.replace(
            hour=close_hour, minute=close_minute, second=0, microsecond=0,
        )

        if now_local < market_close:
            # Market still open — today's bar is incomplete, use yesterday's
            logger.debug("Market open — using completed bar (iloc[-2])")
            return len(df) - 2
        else:
            # Market closed — today's bar is complete
            return len(df) - 1

    def scan_once(self):
        """
        Run one full scan across all symbols.

        Checks entry signals for symbols without positions and
        exit signals for symbols with open positions.
        """
        if state.is_halted():
            logger.warning("Trading halted — skipping scan")
            return

        # CHECK 1 — reset daily duplicate tracker at session boundary
        self._reset_session_if_new_day()

        state.heartbeat(self.bot_name, "scanning")

        # Determine date range for data fetch
        end_date = datetime.now().strftime("%Y-%m-%d")
        # Need ~300 bars of history for EMA200 warmup
        start_date = pd.Timestamp(end_date) - pd.Timedelta(days=450)
        start_str = start_date.strftime("%Y-%m-%d")

        for symbol in self.symbols:
            try:
                self._scan_symbol(symbol, start_str, end_date)
            except Exception:
                logger.exception("Error scanning %s", symbol)

        state.heartbeat(self.bot_name, f"scan complete — {len(self.symbols)} symbols")

    def _scan_symbol(self, symbol: str, start: str, end: str):
        """Scan a single symbol for entry/exit signals."""
        # Fetch data
        df = self.fetch_ohlcv(symbol, self.strategy.name, start, end, self.market_config)
        if df.empty or len(df) < settings.MIN_REQUIRED_ROWS:
            logger.debug("Insufficient data for %s (%d rows)", symbol, len(df))
            return

        df = self.clean_ohlcv(df, self.market_config)
        if df.empty:
            return

        # Add indicators
        df = self._add_indicators(df)

        # CHECK 2 — only use completed bars
        last_idx = self._get_completed_bar_index(df)
        if last_idx < 201:
            logger.debug("Not enough completed bars for %s (idx=%d)", symbol, last_idx)
            return

        # Update latest price in shared state
        last_close = df["close"].iloc[last_idx]
        state.update_price(symbol, float(last_close))

        # Check if we have an open position
        position = state.get_position(self.market_name, symbol)

        if position:
            # Check exit signal (exits are always allowed — no duplicate blocking)
            pos_for_strategy = {
                "direction": position["direction"],
                "entry_price": position["entry_price"],
                "stop_loss": position["stop_loss"],
                "take_profit": position["take_profit"],
                "trailing_stop": position.get("trailing_stop", position["stop_loss"]),
                "breakeven_active": position.get("breakeven_active", False),
                "candles_held": position.get("bars_held", 0),
            }
            should_exit, reason = self.strategy.exit_signal(df, last_idx, pos_for_strategy)
            if should_exit:
                state.add_alert(
                    "trade",
                    f"EXIT {position['direction'].upper()} {symbol} @ {last_close:.2f} — {reason}",
                    self.bot_name,
                )
                # Signal execution_bot to close
                state.add_signal(
                    market=self.market_name,
                    symbol=symbol,
                    direction="close",
                    price=float(last_close),
                    stop_loss=0,
                    take_profit=0,
                    atr=0,
                    strategy=self.strategy.name,
                )
                logger.info("EXIT signal: %s %s reason=%s", symbol, position["direction"], reason)
        else:
            # CHECK 1 — block duplicate entry signals for same symbol same day
            if symbol in self._signals_queued_today:
                logger.warning("Duplicate signal blocked: %s (already signalled today)", symbol)
                return

            # Check entry signal (only if under position limit)
            open_count = state.get_open_position_count(self.market_name)
            if open_count >= settings.MAX_OPEN_POSITIONS:
                return

            signal = self.strategy.entry_signal(df, last_idx)
            if signal != "none":
                atr = float(df["atr"].iloc[last_idx])
                sl = calculate_stop_loss(float(last_close), atr, signal)
                tp = calculate_take_profit(float(last_close), atr, signal)

                state.add_signal(
                    market=self.market_name,
                    symbol=symbol,
                    direction=signal,
                    price=float(last_close),
                    stop_loss=sl,
                    take_profit=tp,
                    atr=atr,
                    strategy=self.strategy.name,
                )
                state.add_alert(
                    "trade",
                    f"ENTRY {signal.upper()} {symbol} @ {last_close:.2f} SL={sl:.2f} TP={tp:.2f}",
                    self.bot_name,
                )
                # CHECK 1 — mark symbol as signalled today
                self._signals_queued_today.add(symbol)
                logger.info("ENTRY signal: %s %s @ %.2f", signal, symbol, last_close)

    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all technical indicators needed by the strategy."""
        # Indicator functions expect full DataFrame (they access df["close"] internally)
        df["rsi"] = calculate_rsi(df, settings.DIV_RSI_PERIOD)
        df["atr"] = calculate_atr(df, settings.ATR_PERIOD)
        df["adx"] = calculate_adx(df, settings.MOM_ADX_PERIOD)

        df["ema_fast"] = calculate_ema(df, settings.TREND_EMA_FAST)
        df["ema_slow"] = calculate_ema(df, settings.TREND_EMA_SLOW)
        df["ema_macro"] = calculate_ema(df, settings.TREND_EMA_MACRO)

        df["volume_ma"] = df["volume"].rolling(20).mean()

        macd_result = calculate_macd(
            df, settings.MACD_FAST, settings.MACD_SLOW, settings.MACD_SIGNAL,
        )
        df["macd"] = macd_result["macd"]
        df["macd_signal"] = macd_result["signal"]
        df["macd_histogram"] = macd_result["histogram"]

        return df

    def run_loop(self, interval_seconds: int = 60):
        """
        Run signal scanning in a loop.

        For daily strategy, interval should be large (e.g. run once per day).
        For intraday, use candle interval (e.g. 900 for 15m).
        """
        logger.info("SignalBot(%s) starting loop (interval=%ds)", self.market_name, interval_seconds)
        while True:
            try:
                self.scan_once()
            except Exception:
                logger.exception("SignalBot scan loop error")
            time.sleep(interval_seconds)
