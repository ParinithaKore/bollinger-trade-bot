"""
Portfolio bot — tracks portfolio-level metrics and rebalancing.

Responsibilities:
  1. Track total portfolio value across markets
  2. Calculate portfolio-level metrics (total P&L, exposure, drawdown)
  3. Enforce max open positions across markets
  4. Daily capital reset at market open
"""

import logging
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import settings
from core.shared_state import state

logger = logging.getLogger(__name__)


class PortfolioBot:
    """
    Portfolio-level management across all markets.
    """

    def __init__(self):
        self.bot_name = "portfolio"
        self.markets = ["india", "usa"]
        logger.info("PortfolioBot initialized")

    def update_once(self):
        """Run one portfolio update cycle."""
        state.heartbeat(self.bot_name, "updating portfolio")

        summary = self.get_portfolio_summary()

        # Check total exposure
        total_positions = summary["total_positions"]
        if total_positions > 0:
            logger.info(
                "Portfolio: %d positions | P&L: realized=%.2f unrealized=%.2f",
                total_positions,
                summary["total_realized"],
                summary["total_unrealized"],
            )

    def get_portfolio_summary(self) -> dict:
        """Calculate portfolio-wide summary metrics."""
        total_capital = 0.0
        total_realized = 0.0
        total_unrealized = 0.0
        total_positions = 0
        market_summaries = {}

        for market in self.markets:
            capital = state.get_capital(market)
            daily = state.get_daily_pnl(market)
            positions = state.get_all_positions(market)
            n_positions = len(positions)

            total_capital += capital
            total_realized += daily["realized"]
            total_unrealized += daily["unrealized"]
            total_positions += n_positions

            market_summaries[market] = {
                "capital": capital,
                "realized": daily["realized"],
                "unrealized": daily["unrealized"],
                "trades_today": daily["trades_today"],
                "positions": n_positions,
            }

        return {
            "total_capital": total_capital,
            "total_realized": total_realized,
            "total_unrealized": total_unrealized,
            "total_pnl": total_realized + total_unrealized,
            "total_positions": total_positions,
            "markets": market_summaries,
        }

    def daily_reset(self):
        """Reset daily counters for all markets."""
        for market in self.markets:
            state.reset_daily(market)

        # CHECK 5 — verify session reset
        self._verify_session_reset()

        state.add_alert("info", "Daily reset complete", self.bot_name)
        logger.info("Daily reset complete for all markets")

    def _verify_session_reset(self):
        """
        CHECK 5 — Verify all daily counters are at zero after reset.
        """
        failed = []

        for market in self.markets:
            daily = state.get_daily_pnl(market)
            capital = state.get_capital(market)
            day_start = state.get_day_start_capital(market)

            if abs(daily["realized"]) > 0.001:
                failed.append(f"{market}_realized_pnl={daily['realized']:.2f}")
            if daily["trades_today"] != 0:
                failed.append(f"{market}_trades_today={daily['trades_today']}")
            if abs(capital - day_start) > 0.001:
                failed.append(f"{market}_capital_mismatch(current={capital:.2f},day_start={day_start:.2f})")

        if state.is_halted():
            failed.append("halted_flag_still_set")

        if failed:
            msg = f"Session reset incomplete: {', '.join(failed)}"
            logger.error(msg)
            state.add_alert("error", msg, self.bot_name)
        else:
            logger.info("Session reset verified — all daily counters at zero")

    def run_loop(self, interval_seconds: int = 60):
        """Run portfolio updates in a loop."""
        logger.info("PortfolioBot starting loop (interval=%ds)", interval_seconds)
        while True:
            try:
                self.update_once()
            except Exception:
                logger.exception("PortfolioBot loop error")
            time.sleep(interval_seconds)
