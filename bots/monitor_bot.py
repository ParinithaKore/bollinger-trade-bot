"""
Monitor bot — system health monitoring and diagnostics.

Responsibilities:
  1. Check all bot heartbeats (alert if any bot is dead)
  2. Monitor state file freshness
  3. Log periodic system status
  4. Detect anomalies (e.g. position stuck for too long)
"""

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.shared_state import state

logger = logging.getLogger(__name__)

HEARTBEAT_TIMEOUT_SECONDS = 120  # Alert if no heartbeat in 2 minutes


class MonitorBot:
    """
    Monitors system health and alerts on issues.
    """

    def __init__(self):
        self.bot_name = "monitor"
        logger.info("MonitorBot initialized")

    def check_once(self):
        """Run one monitoring cycle."""
        state.heartbeat(self.bot_name, "monitoring")

        self._check_heartbeats()
        self._check_stuck_positions()

    def _check_heartbeats(self):
        """Check that all bots have recent heartbeats."""
        bot_status = state.get_bot_status()
        now = datetime.now()

        for name, info in bot_status.items():
            if name == self.bot_name:
                continue

            last_hb = info.get("last_heartbeat", "")
            if not last_hb:
                continue

            try:
                hb_time = datetime.fromisoformat(last_hb)
                age = (now - hb_time).total_seconds()

                if age > HEARTBEAT_TIMEOUT_SECONDS:
                    state.add_alert(
                        "warning",
                        f"Bot '{name}' has not heartbeated in {age:.0f}s (limit: {HEARTBEAT_TIMEOUT_SECONDS}s)",
                        self.bot_name,
                    )
                    logger.warning("Bot '%s' heartbeat stale: %ds ago", name, age)
            except (ValueError, TypeError):
                pass

    def _check_stuck_positions(self):
        """Alert if any position has been open for too many bars."""
        max_bars = 50  # Daily strategy: 50 trading days is unusually long

        for market in ("india", "usa"):
            positions = state.get_all_positions(market)
            for symbol, pos in positions.items():
                bars = pos.get("bars_held", 0)
                if bars > max_bars:
                    state.add_alert(
                        "warning",
                        f"Position {symbol} ({market}) held for {bars} bars — check for stuck trade",
                        self.bot_name,
                    )

    def print_status(self):
        """Print system status to console."""
        bot_status = state.get_bot_status()
        halted = state.is_halted()

        print(f"\n  SYSTEM STATUS {'[HALTED]' if halted else '[RUNNING]'}")
        print(f"  {'Bot':20s} | {'Status':8s} | {'Last Heartbeat':20s} | {'Message'}")
        print(f"  {'-' * 70}")

        for name, info in sorted(bot_status.items()):
            hb = info.get("last_heartbeat", "never")[:19]
            msg = info.get("message", "")
            status = info.get("status", "unknown")
            print(f"  {name:20s} | {status:8s} | {hb:20s} | {msg}")

        for market in ("india", "usa"):
            positions = state.get_all_positions(market)
            daily = state.get_daily_pnl(market)
            capital = state.get_capital(market)
            print(f"\n  {market.upper()}: capital={capital:,.2f} | positions={len(positions)} | "
                  f"realized={daily['realized']:+,.2f} | unrealized={daily['unrealized']:+,.2f}")

    def run_loop(self, interval_seconds: int = 60):
        """Run monitoring in a loop."""
        logger.info("MonitorBot starting loop (interval=%ds)", interval_seconds)
        while True:
            try:
                self.check_once()
            except Exception:
                logger.exception("MonitorBot loop error")
            time.sleep(interval_seconds)
