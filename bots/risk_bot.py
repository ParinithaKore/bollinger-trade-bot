"""
Risk bot — monitors open positions and enforces risk limits.

Responsibilities:
  1. Update trailing stops as price moves favorably
  2. Check breakeven triggers
  3. Monitor daily loss limits — halt trading if breached
  4. Track unrealized P&L across all positions
  5. Increment bars_held counter on each scan
"""

import logging
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import settings
from core.shared_state import state
from core.risk.manager import (
    calculate_trailing_stop,
    should_move_to_breakeven,
    check_daily_loss_limit,
)

logger = logging.getLogger(__name__)


class RiskBot:
    """
    Monitors positions and enforces risk management rules.
    """

    def __init__(self, market_name: str):
        self.market_name = market_name
        self.bot_name = f"risk_{market_name}"

        if market_name == "india":
            from markets.india import config as market_config
        else:
            from markets.usa import config as market_config

        self.market_config = market_config
        logger.info("RiskBot(%s) initialized", market_name)

    def check_once(self):
        """Run one risk check cycle."""
        if state.is_halted():
            return

        state.heartbeat(self.bot_name, "checking risk")

        # Check daily loss limit
        self._check_daily_loss()

        # Update all open positions
        positions = state.get_all_positions(self.market_name)
        total_unrealized = 0.0

        for symbol, pos in positions.items():
            unrealized = self._update_position(symbol, pos)
            total_unrealized += unrealized

        state.update_unrealized_pnl(self.market_name, total_unrealized)

    def _check_daily_loss(self):
        """Check if daily loss limit has been breached."""
        day_start = state.get_day_start_capital(self.market_name)
        current = state.get_capital(self.market_name)

        if check_daily_loss_limit(day_start, current):
            state.halt(f"Daily loss limit hit on {self.market_name}")
            state.add_alert(
                "error",
                (f"DAILY LOSS LIMIT HIT — {self.market_name.upper()}\n"
                 f"  Start: {self.market_config.CURRENCY_SYMBOL}{day_start:,.2f}\n"
                 f"  Current: {self.market_config.CURRENCY_SYMBOL}{current:,.2f}\n"
                 f"  Loss: {((day_start - current) / day_start * 100):.1f}%"),
                self.bot_name,
            )

    def _update_position(self, symbol: str, pos: dict) -> float:
        """
        Update a single position's risk parameters.

        Returns unrealized P&L.
        """
        current_price = state.get_price(symbol)
        if current_price is None:
            return 0.0

        direction = pos["direction"]
        entry = pos["entry_price"]
        shares = pos["shares"]
        atr = pos.get("atr_at_entry", 0)

        # Calculate unrealized P&L
        if direction == "long":
            unrealized = (current_price - entry) * shares
        else:
            unrealized = (entry - current_price) * shares

        updates = {"unrealized_pnl": unrealized}

        # Update peak/trough tracking
        peak = pos.get("peak_price", entry)
        trough = pos.get("trough_price", entry)

        if direction == "long":
            if current_price > peak:
                updates["peak_price"] = current_price
                peak = current_price
        else:
            if current_price < trough:
                updates["trough_price"] = current_price
                trough = current_price

        # Update trailing stop
        if atr > 0:
            current_stop = pos.get("trailing_stop", pos["stop_loss"])
            peak_or_trough = peak if direction == "long" else trough
            new_trail = calculate_trailing_stop(current_stop, peak_or_trough, atr, direction)
            if new_trail != current_stop:
                updates["trailing_stop"] = new_trail
                # Also update hard stop if trailing is tighter
                if direction == "long" and new_trail > pos["stop_loss"]:
                    updates["stop_loss"] = new_trail
                elif direction == "short" and new_trail < pos["stop_loss"]:
                    updates["stop_loss"] = new_trail

        # Check breakeven trigger
        if not pos.get("breakeven_active", False) and atr > 0:
            if should_move_to_breakeven(entry, current_price, atr, direction):
                updates["breakeven_active"] = True
                logger.info("Breakeven triggered for %s", symbol)

        # Increment bars held
        updates["bars_held"] = pos.get("bars_held", 0) + 1

        state.update_position(self.market_name, symbol, updates)
        return unrealized

    def run_loop(self, interval_seconds: int = 30):
        """Run risk monitoring in a loop."""
        logger.info("RiskBot(%s) starting loop (interval=%ds)", self.market_name, interval_seconds)
        while True:
            try:
                self.check_once()
            except Exception:
                logger.exception("RiskBot loop error")
            time.sleep(interval_seconds)
