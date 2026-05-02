"""
Upstox broker connection — order placement, position tracking, order status.

Uses Upstox v2 API (authenticated) for:
  - Place market/limit orders (MIS product for intraday, CNC for daily)
  - Cancel/modify pending orders
  - Get open positions and P&L
  - Get order book and status

Auth: Bearer token via UPSTOX_ACCESS_TOKEN from .env
Docs: https://upstox.com/developer/api-documentation/

All order placement is DISABLED in paper mode — orders are simulated locally.
In live mode, real orders are sent to Upstox.
"""

import logging
import os
from datetime import datetime
from enum import Enum
from pathlib import Path

import requests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from core import settings
from markets.india.data.instrument_resolver import resolve_instrument_key

logger = logging.getLogger(__name__)

UPSTOX_API_BASE = "https://api.upstox.com/v2"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL = "SL"
    SL_M = "SL-M"


class ProductType(Enum):
    INTRADAY = "I"       # MIS — squared off at EOD
    DELIVERY = "D"       # CNC — delivery (for daily strategy holding overnight)


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    PENDING = "pending"
    OPEN = "open"
    COMPLETE = "complete"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    UNKNOWN = "unknown"


class UpstoxBroker:
    """
    Upstox broker interface for India (NSE) trading.

    Modes:
      - paper: All orders are simulated. No real API calls for orders.
               Positions tracked in shared_state. Uses Upstox only for
               live price quotes.
      - live:  Real orders sent to Upstox API.
    """

    def __init__(self):
        self.access_token = os.getenv("UPSTOX_ACCESS_TOKEN", "")
        self.api_key = os.getenv("UPSTOX_API_KEY", "")
        self.api_secret = os.getenv("UPSTOX_SECRET_KEY", "") or os.getenv("UPSTOX_API_SECRET", "")
        self._headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.access_token:
            self._headers["Authorization"] = f"Bearer {self.access_token}"

        self._validated = False
        logger.info("UpstoxBroker initialized (mode=%s)", settings.DATA_MODE)

    # ── Authentication ───────────────────────────────────────

    def validate_connection(self) -> bool:
        """
        Validate the access token by calling the profile endpoint.

        Returns:
            True if authenticated, False otherwise.
        """
        if not self.access_token:
            logger.error("UPSTOX_ACCESS_TOKEN not set in .env")
            return False

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/user/profile",
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "success":
                    user = data.get("data", {})
                    logger.info(
                        "Upstox connected: %s (%s)",
                        user.get("user_name", "unknown"),
                        user.get("user_id", "unknown"),
                    )
                    self._validated = True
                    return True

            logger.error("Upstox auth failed: %s %s", resp.status_code, resp.text[:200])
            return False

        except requests.RequestException as e:
            logger.error("Upstox connection error: %s", e)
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
        order_type: str = "MARKET",
        price: float = 0.0,
        trigger_price: float = 0.0,
        product: str = "D",
    ) -> dict:
        """
        Place an order on Upstox.

        In paper mode: returns a simulated order dict (no real API call).
        In live mode: sends order to Upstox API.

        Args:
            symbol: Trading symbol (e.g. 'RELIANCE.NS').
            side: 'BUY' or 'SELL'.
            quantity: Number of shares.
            order_type: 'MARKET', 'LIMIT', 'SL', 'SL-M'.
            price: Limit price (required for LIMIT/SL orders).
            trigger_price: Trigger price (required for SL/SL-M orders).
            product: 'D' (delivery/CNC) or 'I' (intraday/MIS).

        Returns:
            Order response dict with keys:
              - order_id: str
              - status: str ('pending', 'complete', 'rejected')
              - message: str
        """
        if quantity <= 0:
            logger.warning("Invalid quantity %d for %s — skipping", quantity, symbol)
            return {"order_id": None, "status": "rejected", "message": "Invalid quantity"}

        # Paper mode — simulate order
        if settings.DATA_MODE == "paper":
            return self._simulate_order(symbol, side, quantity, order_type, price, product)

        # Live mode — real order
        return self._place_real_order(
            symbol, side, quantity, order_type, price, trigger_price, product,
        )

    def _simulate_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str,
        price: float,
        product: str,
    ) -> dict:
        """Simulate an order for paper trading — no real API calls."""
        order_id = f"PAPER-{symbol}-{side}-{datetime.now().strftime('%H%M%S%f')}"
        logger.info(
            "PAPER ORDER: %s %s %d x %s @ %s (product=%s)",
            side, symbol, quantity, order_type,
            f"{price:.2f}" if price > 0 else "MARKET", product,
        )
        return {
            "order_id": order_id,
            "status": "complete",
            "message": "Paper order simulated",
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "order_type": order_type,
            "price": price,
            "product": product,
            "timestamp": datetime.now().isoformat(),
        }

    def _place_real_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str,
        price: float,
        trigger_price: float,
        product: str,
    ) -> dict:
        """Send a real order to Upstox API."""
        if not self._validated:
            logger.error("Cannot place order — broker not validated")
            return {"order_id": None, "status": "rejected", "message": "Not authenticated"}

        instrument_key = resolve_instrument_key(symbol)
        if not instrument_key:
            logger.error("Cannot resolve instrument key for %s", symbol)
            return {"order_id": None, "status": "rejected", "message": f"Unknown symbol: {symbol}"}

        payload = {
            "quantity": quantity,
            "product": product,
            "validity": "DAY",
            "price": price if order_type in ("LIMIT", "SL") else 0,
            "tag": "tradingbot_v2",
            "instrument_token": instrument_key,
            "order_type": order_type,
            "transaction_type": side,
            "disclosed_quantity": 0,
            "trigger_price": trigger_price if order_type in ("SL", "SL-M") else 0,
            "is_amo": False,
        }

        try:
            resp = requests.post(
                f"{UPSTOX_API_BASE}/order/place",
                headers=self._headers,
                json=payload,
                timeout=10,
            )
            data = resp.json()

            if data.get("status") == "success":
                order_id = data.get("data", {}).get("order_id", "")
                logger.info("Order placed: %s %s %d x %s → %s", side, symbol, quantity, order_type, order_id)
                return {
                    "order_id": order_id,
                    "status": "pending",
                    "message": "Order placed",
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                }
            else:
                error_msg = str(data.get("errors", data.get("message", "Unknown error")))
                logger.error("Order rejected: %s %s — %s", side, symbol, error_msg)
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
                f"{UPSTOX_API_BASE}/order/cancel",
                headers=self._headers,
                params={"order_id": order_id},
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == "success":
                logger.info("Order cancelled: %s", order_id)
                return {"status": "success", "message": "Order cancelled"}
            error_msg = str(data.get("errors", "Cancel failed"))
            logger.error("Cancel failed for %s: %s", order_id, error_msg)
            return {"status": "error", "message": error_msg}
        except requests.RequestException as e:
            logger.error("Cancel request failed: %s", e)
            return {"status": "error", "message": str(e)}

    def get_order_status(self, order_id: str) -> dict:
        """Get status of a specific order."""
        if settings.DATA_MODE == "paper":
            return {
                "order_id": order_id,
                "status": "complete",
                "message": "Paper order — always complete",
            }

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/order/details",
                headers=self._headers,
                params={"order_id": order_id},
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == "success":
                order = data.get("data", {})
                return {
                    "order_id": order.get("order_id"),
                    "status": self._map_order_status(order.get("status", "")),
                    "filled_qty": order.get("filled_quantity", 0),
                    "avg_price": order.get("average_price", 0.0),
                    "message": order.get("status_message", ""),
                }
            return {"order_id": order_id, "status": "unknown", "message": str(data)}
        except requests.RequestException as e:
            logger.error("Order status request failed: %s", e)
            return {"order_id": order_id, "status": "unknown", "message": str(e)}

    def get_order_book(self) -> list:
        """Get all orders for today."""
        if settings.DATA_MODE == "paper":
            return []

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/order/retrieve-all",
                headers=self._headers,
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == "success":
                return data.get("data", [])
            logger.error("Order book fetch failed: %s", data)
            return []
        except requests.RequestException as e:
            logger.error("Order book request failed: %s", e)
            return []

    # ── Positions ────────────────────────────────────────────

    def get_positions(self) -> list:
        """
        Get current open positions from Upstox.

        Returns list of position dicts with:
          - symbol, quantity, avg_price, pnl, product
        """
        if settings.DATA_MODE == "paper":
            return []  # Paper positions tracked in shared_state

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/portfolio/short-term-positions",
                headers=self._headers,
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == "success":
                positions = data.get("data", [])
                return [
                    {
                        "symbol": p.get("trading_symbol", ""),
                        "instrument_key": p.get("instrument_token", ""),
                        "quantity": p.get("quantity", 0),
                        "avg_price": p.get("average_price", 0.0),
                        "last_price": p.get("last_price", 0.0),
                        "pnl": p.get("pnl", 0.0),
                        "product": p.get("product", ""),
                        "side": "long" if p.get("quantity", 0) > 0 else "short",
                    }
                    for p in positions
                    if p.get("quantity", 0) != 0
                ]
            logger.error("Positions fetch failed: %s", data)
            return []
        except requests.RequestException as e:
            logger.error("Positions request failed: %s", e)
            return []

    def get_holdings(self) -> list:
        """Get delivery holdings (CNC positions held overnight)."""
        if settings.DATA_MODE == "paper":
            return []

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/portfolio/long-term-holdings",
                headers=self._headers,
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == "success":
                return data.get("data", [])
            logger.error("Holdings fetch failed: %s", data)
            return []
        except requests.RequestException as e:
            logger.error("Holdings request failed: %s", e)
            return []

    # ── Live Quotes ──────────────────────────────────────────

    def get_ltp(self, symbol: str) -> float | None:
        """
        Get last traded price for a symbol.

        Uses the Upstox market quote API (requires auth).
        """
        instrument_key = resolve_instrument_key(symbol)
        if not instrument_key:
            return None

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/market-quote/ltp",
                headers=self._headers,
                params={"instrument_key": instrument_key},
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == "success":
                quotes = data.get("data", {})
                for key, quote in quotes.items():
                    return quote.get("last_price")
            return None
        except requests.RequestException as e:
            logger.error("LTP request failed for %s: %s", symbol, e)
            return None

    def get_market_quotes(self, symbols: list) -> dict:
        """
        Get LTP for multiple symbols in a single call.

        Returns:
            Dict of {symbol: last_price}
        """
        keys = []
        key_to_symbol = {}
        for sym in symbols:
            key = resolve_instrument_key(sym)
            if key:
                keys.append(key)
                key_to_symbol[key] = sym

        if not keys:
            return {}

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/market-quote/ltp",
                headers=self._headers,
                params={"instrument_key": ",".join(keys)},
                timeout=10,
            )
            data = resp.json()
            result = {}
            if data.get("status") == "success":
                for key, quote in data.get("data", {}).items():
                    sym = key_to_symbol.get(key, key)
                    result[sym] = quote.get("last_price")
            return result
        except requests.RequestException as e:
            logger.error("Market quotes request failed: %s", e)
            return {}

    # ── Fund Info ────────────────────────────────────────────

    def get_funds(self) -> dict:
        """Get available margin/funds."""
        if settings.DATA_MODE == "paper":
            return {"available": 0, "used": 0}

        try:
            resp = requests.get(
                f"{UPSTOX_API_BASE}/user/get-funds-and-margin",
                headers=self._headers,
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == "success":
                equity = data.get("data", {}).get("equity", {})
                return {
                    "available": equity.get("available_margin", 0),
                    "used": equity.get("used_margin", 0),
                }
            return {"available": 0, "used": 0}
        except requests.RequestException as e:
            logger.error("Funds request failed: %s", e)
            return {"available": 0, "used": 0}

    # ── Helpers ──────────────────────────────────────────────

    @staticmethod
    def _map_order_status(upstox_status: str) -> str:
        """Map Upstox order status to our internal status."""
        mapping = {
            "complete": "complete",
            "rejected": "rejected",
            "cancelled": "cancelled",
            "open": "open",
            "pending": "pending",
            "trigger pending": "pending",
            "not cancelled": "open",
            "not modified": "open",
            "after market order req received": "pending",
        }
        return mapping.get(upstox_status.lower(), "unknown")
