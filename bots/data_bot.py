"""
Data bot — fetches and maintains live market data.

Responsibilities:
  1. Fetch latest prices for all symbols on a timer
  2. Update shared_state with current market prices
  3. Detect market open/close times
  4. Manage data freshness (alert if data is stale)
"""

import logging
import time
from datetime import datetime
from pathlib import Path

import pytz

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import settings
from core.shared_state import state

logger = logging.getLogger(__name__)


class DataBot:
    """
    Maintains live market data for all symbols.
    """

    def __init__(self, market_name: str):
        self.market_name = market_name
        self.bot_name = f"data_{market_name}"

        if market_name == "india":
            from markets.india import config as market_config
            from markets.india.broker.upstox_broker import UpstoxBroker
            self.broker = UpstoxBroker()
        else:
            from markets.usa import config as market_config
            from markets.usa.broker.alpaca_broker import AlpacaBroker
            self.broker = AlpacaBroker()

        self.market_config = market_config
        self.symbols = market_config.SYMBOLS
        self.tz = pytz.timezone(market_config.TIMEZONE)

        logger.info("DataBot(%s) initialized — %d symbols", market_name, len(self.symbols))

    def fetch_prices(self):
        """Fetch latest prices for all symbols and update shared state."""
        state.heartbeat(self.bot_name, "fetching prices")

        quotes = self.broker.get_market_quotes(self.symbols)

        updated = 0
        for symbol, price in quotes.items():
            if price is not None:
                state.update_price(symbol, float(price))
                updated += 1

        if updated > 0:
            logger.debug("Updated %d/%d prices for %s", updated, len(self.symbols), self.market_name)
        elif len(self.symbols) > 0:
            logger.warning("No prices updated for %s", self.market_name)

    def is_market_open(self) -> bool:
        """Check if the market is currently open."""
        now = datetime.now(self.tz)
        open_parts = self.market_config.MARKET_OPEN.split(":")
        close_parts = self.market_config.MARKET_CLOSE.split(":")

        market_open = now.replace(
            hour=int(open_parts[0]), minute=int(open_parts[1]), second=0, microsecond=0,
        )
        market_close = now.replace(
            hour=int(close_parts[0]), minute=int(close_parts[1]), second=0, microsecond=0,
        )

        # Skip weekends
        if now.weekday() >= 5:
            return False

        return market_open <= now <= market_close

    def run_loop(self, interval_seconds: int = 30):
        """Run data fetching in a loop."""
        logger.info("DataBot(%s) starting loop (interval=%ds)", self.market_name, interval_seconds)
        while True:
            try:
                if self.is_market_open():
                    self.fetch_prices()
                else:
                    state.heartbeat(self.bot_name, "market closed")
            except Exception:
                logger.exception("DataBot loop error")
            time.sleep(interval_seconds)
