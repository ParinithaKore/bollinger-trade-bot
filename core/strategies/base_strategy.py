"""
Abstract base strategy — all strategies must inherit this.

Enforces consistent interface across all strategies.
Each strategy defines its own name matching a STRATEGY_TIMEFRAMES key.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from core import settings

logger = logging.getLogger(__name__)


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.

    All strategies must inherit this and implement:
      - name (property): strategy identifier matching STRATEGY_TIMEFRAMES key
      - entry_signal(): returns "long", "short", or "none"
      - exit_signal(): returns (should_exit, reason)
    """

    def __init__(self, market_config):
        """
        Initialise strategy with market configuration.

        Args:
            market_config: Market configuration module (india or usa config).
        """
        self.market_config = market_config
        self.timeframe = self._resolve_timeframe()
        logger.info(
            "Strategy '%s' initialised | tf=%s | market=%s",
            self.name, self.timeframe, market_config.EXCHANGE,
        )

    def _resolve_timeframe(self) -> str:
        """
        Resolve timeframe based on DATA_MODE.

        Returns BACKTEST_TIMEFRAME in backtest mode,
        strategy-specific timeframe in paper/live mode.
        """
        if settings.DATA_MODE == "backtest":
            return settings.BACKTEST_TIMEFRAME
        return settings.STRATEGY_TIMEFRAMES[self.name]

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy identifier — must match STRATEGY_TIMEFRAMES key."""

    @abstractmethod
    def entry_signal(
        self,
        df: pd.DataFrame,
        index: int,
    ) -> str:
        """
        Evaluate entry conditions at a given candle index.

        Args:
            df: OHLCV DataFrame with all indicators pre-calculated.
            index: Current candle index (integer position).

        Returns:
            "long", "short", or "none".
        """

    @abstractmethod
    def exit_signal(
        self,
        df: pd.DataFrame,
        index: int,
        position: dict,
    ) -> tuple:
        """
        Evaluate exit conditions for an open position.

        Args:
            df: OHLCV DataFrame with all indicators pre-calculated.
            index: Current candle index (integer position).
            position: Dict with trade details (entry_price, direction,
                      stop_loss, take_profit, trailing_stop, candles_held, etc.)

        Returns:
            Tuple of (should_exit: bool, reason: str).
            Reason is one of: "take_profit", "stop_loss", "trailing_stop",
            "breakeven", "rsi_exit", "time_stop", "force_exit".
        """
