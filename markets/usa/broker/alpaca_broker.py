"""
Alpaca broker connection — order placement, position tracking, order status.

Uses Alpaca Trading API v2 for:
  - Place market/limit orders
  - Cancel/modify pending orders
  - Get open positions and P&L
  - Get order book and status

Auth: API key + secret via ALPACA_API_KEY / ALPACA_SECRET_KEY from .env
Paper trading URL: https://paper-api.alpaca.markets
Live trading URL:  https://api.alpaca.markets

All order placement is DISABLED in paper mode — orders are simulated locally.
In live mode, real orders are sent to Alpaca.
"""

import logging
import os
from datetime import datetime
from pathlib import Path

import requests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from core import settings

logger = logging.getLogger(__name__)

# Alpaca paper vs live base URLs
ALPACA_PAPER_BASE = "https://paper-api.alpaca.markets/v2"
ALPACA_LIVE_BASE = "https://api.alpaca.markets/v2"
ALPACA_DATA_BASE = "https://data.alpaca.markets/v2"


class AlpacaBroker:
    """
    Alpaca broker interface for USA (NYSE/NASDAQ) trading.

    Modes:
      - paper: All orders are simulated locally. No real API calls for orders.
               Uses Alpaca only for live price quotes via data API.
      - live:  Real orders sent to Alpaca paper-trading API (safe for testing).
               Switch to ALPACA_LIVE_BASE for real money.
    """

    def __init__(self):
        self.api_key = os.getenv("ALPACA_API_KEY", "")
        self.secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        self._headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
        }
        # Use paper trading endpoint (safe for testing)
        self._base_url = ALPACA_PAPER_BASE
        self._validated = False
        logger.info("AlpacaBroker initialized (mode=%s)", settings.DATA_MODE)

    # ── Authentication ───────────────────────────────────────

    def validate_connection(self) -> bool:
        """
        Validate API keys by calling the account endpoint.

        Returns:
            True if authenticated, False otherwise.
        """
        if not self.api_key or not self.secret_key:
            logger.error("ALPACA_API_KEY or ALPACA_SECRET_KEY not set in .env")
            return False

        try:
            resp = requests.get(
                f"{self._base_url}/account",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                logger.info(
                    "Alpaca connected: %s (buying_power=$%s)",
                    data.get("account_number", "unknown"),
                    data.get("buying_power", "0"),
                )
                self._validated = True
                return True

            logger.error("Alpaca auth failed: %s %s", resp.status_code, resp.text[:200])
            return False

        except requests.RequestException as e:
            logger.error("Alpaca connection error: %s", e)
            return False

    def is_connected(self) -> bool:
        """Check if broker connection is validated."""
        return self._validated

    # ── Order Placement ──────────────────────────────────────

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str = "market",
        limit_price: float = 0.0,
        stop_price: float = 0.0,
        time_in_force: str = "day",
    ) -> dict:
        """
        Place an order on Alpaca.

        In paper mode: returns a simulated order dict (no real API call).
        In live mode: sends order to Alpaca API.

        Args:
            symbol: Trading symbol (e.g. 'AAPL', 'META').
            side: 'buy' or 'sell'.
            quantity: Number of shares.
            order_type: 'market', 'limit', 'stop', 'stop_limit'.
            limit_price: Limit price (for limit/stop_limit orders).
            stop_price: Stop price (for stop/stop_limit orders).
            time_in_force: 'day', 'gtc', 'ioc', 'fok'.

        Returns:
            Order response dict with keys:
              - order_id: str
              - status: str ('pending', 'filled', 'rejected')
              - message: str
        """
        if quantity <= 0:
            logger.warning("Invalid quantity %d for %s — skipping", quantity, symbol)
            return {"order_id": None, "status": "rejected", "message": "Invalid quantity"}

        # Paper mode — simulate order
        if settings.DATA_MODE == "paper":
            return self._simulate_order(symbol, side, quantity, order_type, limit_price)

        # Live mode — real order
        return self._place_real_order(
            symbol, side, quantity, order_type, limit_price, stop_price, time_in_force,
        )

    def _simulate_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str,
        limit_price: float,
    ) -> dict:
        """Simulate an order for paper trading."""
        order_id = f"PAPER-{symbol}-{side.upper()}-{datetime.now().strftime('%H%M%S%f')}"
        logger.info(
            "PAPER ORDER: %s %s %d x %s @ %s",
            side.upper(), symbol, quantity, order_type,
            f"${limit_price:.2f}" if limit_price > 0 else "MARKET",
        )
        return {
            "order_id": order_id,
            "status": "filled",
            "message": "Paper order simulated",
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "order_type": order_type,
            "limit_price": limit_price,
            "timestamp": datetime.now().isoformat(),
        }

    def _place_real_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str,
        limit_price: float,
        stop_price: float,
        time_in_force: str,
    ) -> dict:
        """Send a real order to Alpaca API."""
        if not self._validated:
            logger.error("Cannot place order — broker not validated")
            return {"order_id": None, "status": "rejected", "message": "Not authenticated"}

        payload = {
            "symbol": symbol,
            "qty": str(quantity),
            "side": side.lower(),
            "type": order_type.lower(),
            "time_in_force": time_in_force,
        }

        if order_type in ("limit", "stop_limit") and limit_price > 0:
            payload["limit_price"] = str(limit_price)
        if order_type in ("stop", "stop_limit") and stop_price > 0:
            payload["stop_price"] = str(stop_price)

        try:
            resp = requests.post(
                f"{self._base_url}/orders",
                headers=self._headers,
                json=payload,
                timeout=10,
            )

            if resp.status_code in (200, 201):
                data = resp.json()
                order_id = data.get("id", "")
                logger.info(
                    "Order placed: %s %s %d x %s → %s",
                    side.upper(), symbol, quantity, order_type, order_id,
                )
                return {
                    "order_id": order_id,
                    "status": self._map_order_status(data.get("status", "")),
                    "message": "Order placed",
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                }
            else:
                error_msg = resp.text[:300]
                logger.error("Order rejected: %s %s — %s", side.upper(), symbol, error_msg)
                return {"order_id": None, "status": "rejected", "message": error_msg}

        except requests.RequestException as e:
            logger.error("Order request failed: %s", e)
            return {"order_id": None, "status": "rejected", "message": str(e)}

    # ── Order Management ─────────────────────────────────────

    def cancel_order(self, order_id: str) -> dict:
        """Cancel a pending order."""
        if settings.DATA_MODE == "paper":
            logger.info("PAPER CANCEL: %s", order_id)
            return {"status": "success", "message": "Paper cancel simulated"}

        try:
            resp = requests.delete(
                f"{self._base_url}/orders/{order_id}",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code in (200, 204):
                logger.info("Order cancelled: %s", order_id)
                return {"status": "success", "message": "Order cancelled"}
            error_msg = resp.text[:200]
            logger.error("Cancel failed for %s: %s", order_id, error_msg)
            return {"status": "error", "message": error_msg}
        except requests.RequestException as e:
            logger.error("Cancel request failed: %s", e)
            return {"status": "error", "message": str(e)}

    def cancel_all_orders(self) -> dict:
        """Cancel all open orders."""
        if settings.DATA_MODE == "paper":
            return {"status": "success", "message": "Paper cancel all"}

        try:
            resp = requests.delete(
                f"{self._base_url}/orders",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code in (200, 204, 207):
                logger.info("All orders cancelled")
                return {"status": "success", "message": "All orders cancelled"}
            return {"status": "error", "message": resp.text[:200]}
        except requests.RequestException as e:
            logger.error("Cancel all failed: %s", e)
            return {"status": "error", "message": str(e)}

    def get_order_status(self, order_id: str) -> dict:
        """Get status of a specific order."""
        if settings.DATA_MODE == "paper":
            return {
                "order_id": order_id,
                "status": "filled",
                "message": "Paper order — always filled",
            }

        try:
            resp = requests.get(
                f"{self._base_url}/orders/{order_id}",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "order_id": data.get("id"),
                    "status": self._map_order_status(data.get("status", "")),
                    "filled_qty": int(data.get("filled_qty", 0)),
                    "avg_price": float(data.get("filled_avg_price") or 0),
                    "message": data.get("status", ""),
                }
            return {"order_id": order_id, "status": "unknown", "message": resp.text[:200]}
        except requests.RequestException as e:
            logger.error("Order status request failed: %s", e)
            return {"order_id": order_id, "status": "unknown", "message": str(e)}

    def get_order_book(self) -> list:
        """Get all orders for today."""
        if settings.DATA_MODE == "paper":
            return []

        try:
            resp = requests.get(
                f"{self._base_url}/orders",
                headers=self._headers,
                params={"status": "all", "limit": 100},
                timeout=10,
            )
            if resp.status_code == 200:
                return resp.json()
            logger.error("Order book fetch failed: %s", resp.status_code)
            return []
        except requests.RequestException as e:
            logger.error("Order book request failed: %s", e)
            return []

    # ── Positions ────────────────────────────────────────────

    def get_positions(self) -> list:
        """
        Get current open positions from Alpaca.

        Returns list of position dicts.
        """
        if settings.DATA_MODE == "paper":
            return []  # Paper positions tracked in shared_state

        try:
            resp = requests.get(
                f"{self._base_url}/positions",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                positions = resp.json()
                return [
                    {
                        "symbol": p.get("symbol", ""),
                        "quantity": int(p.get("qty", 0)),
                        "avg_price": float(p.get("avg_entry_price", 0)),
                        "current_price": float(p.get("current_price", 0)),
                        "pnl": float(p.get("unrealized_pl", 0)),
                        "pnl_pct": float(p.get("unrealized_plpc", 0)) * 100,
                        "side": p.get("side", ""),
                        "market_value": float(p.get("market_value", 0)),
                    }
                    for p in positions
                ]
            logger.error("Positions fetch failed: %s", resp.status_code)
            return []
        except requests.RequestException as e:
            logger.error("Positions request failed: %s", e)
            return []

    def close_position(self, symbol: str) -> dict:
        """Close an entire position for a symbol."""
        if settings.DATA_MODE == "paper":
            logger.info("PAPER CLOSE POSITION: %s", symbol)
            return {"status": "success", "message": f"Paper close {symbol}"}

        try:
            resp = requests.delete(
                f"{self._base_url}/positions/{symbol}",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                logger.info("Position closed: %s", symbol)
                return {"status": "success", "message": f"Closed {symbol}"}
            return {"status": "error", "message": resp.text[:200]}
        except requests.RequestException as e:
            logger.error("Close position failed: %s", e)
            return {"status": "error", "message": str(e)}

    def close_all_positions(self) -> dict:
        """Close all open positions."""
        if settings.DATA_MODE == "paper":
            return {"status": "success", "message": "Paper close all"}

        try:
            resp = requests.delete(
                f"{self._base_url}/positions",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code in (200, 204, 207):
                logger.info("All positions closed")
                return {"status": "success", "message": "All positions closed"}
            return {"status": "error", "message": resp.text[:200]}
        except requests.RequestException as e:
            logger.error("Close all positions failed: %s", e)
            return {"status": "error", "message": str(e)}

    # ── Account Info ─────────────────────────────────────────

    def get_account(self) -> dict:
        """Get account info (buying power, equity, etc.)."""
        if settings.DATA_MODE == "paper":
            return {"buying_power": 0, "equity": 0, "cash": 0}

        try:
            resp = requests.get(
                f"{self._base_url}/account",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "buying_power": float(data.get("buying_power", 0)),
                    "equity": float(data.get("equity", 0)),
                    "cash": float(data.get("cash", 0)),
                    "portfolio_value": float(data.get("portfolio_value", 0)),
                }
            return {"buying_power": 0, "equity": 0, "cash": 0}
        except requests.RequestException as e:
            logger.error("Account request failed: %s", e)
            return {"buying_power": 0, "equity": 0, "cash": 0}

    # ── Live Quotes ──────────────────────────────────────────

    def get_ltp(self, symbol: str) -> float | None:
        """Get last traded price via Alpaca data API."""
        try:
            resp = requests.get(
                f"{ALPACA_DATA_BASE}/stocks/{symbol}/trades/latest",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data.get("trade", {}).get("p")
            return None
        except requests.RequestException as e:
            logger.error("LTP request failed for %s: %s", symbol, e)
            return None

    def get_market_quotes(self, symbols: list) -> dict:
        """Get latest trade prices for multiple symbols."""
        if not symbols:
            return {}
        try:
            resp = requests.get(
                f"{ALPACA_DATA_BASE}/stocks/trades/latest",
                headers=self._headers,
                params={"symbols": ",".join(symbols)},
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                trades = data.get("trades", {})
                return {sym: t.get("p") for sym, t in trades.items()}
            return {}
        except requests.RequestException as e:
            logger.error("Market quotes request failed: %s", e)
            return {}

    # ── Helpers ──────────────────────────────────────────────

    @staticmethod
    def _map_order_status(alpaca_status: str) -> str:
        """Map Alpaca order status to our internal status."""
        mapping = {
            "new": "pending",
            "partially_filled": "open",
            "filled": "complete",
            "done_for_day": "complete",
            "canceled": "cancelled",
            "expired": "cancelled",
            "replaced": "cancelled",
            "pending_new": "pending",
            "accepted": "pending",
            "pending_cancel": "pending",
            "pending_replace": "pending",
            "stopped": "complete",
            "rejected": "rejected",
            "suspended": "rejected",
        }
        return mapping.get(alpaca_status.lower(), "unknown")
