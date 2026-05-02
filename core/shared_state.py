"""
Shared state — thread-safe cross-bot state management.

All bots read/write to this central state object. State is stored in-memory
with periodic JSON snapshots to disk for crash recovery.

State sections:
  - positions: Open paper-trading positions (per market)
  - orders: Recent order history
  - capital: Current capital per market
  - signals: Pending signals from signal_bot
  - daily_pnl: Running P&L for the day
  - bot_status: Health/heartbeat of each bot
  - alerts: Queue of messages for alert_bot
  - market_data: Latest prices per symbol
"""

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

STATE_DIR = Path(__file__).resolve().parent.parent / "state"
STATE_FILE = STATE_DIR / "shared_state.json"
SNAPSHOT_INTERVAL = 30  # Save to disk every 30 seconds


def _now() -> str:
    """ISO timestamp."""
    return datetime.now().isoformat()


class SharedState:
    """
    Thread-safe shared state for all trading bots.

    Usage:
        from core.shared_state import state
        state.add_signal("RELIANCE.NS", "long", 2450.0, ...)
        signals = state.get_pending_signals("india")
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._state = {
            "positions": {
                "india": {},   # symbol -> position dict
                "usa": {},
            },
            "orders": [],          # Recent order log (last 200)
            "capital": {
                "india": {"initial": 100000, "current": 100000, "day_start": 100000},
                "usa": {"initial": 10000, "current": 10000, "day_start": 10000},
            },
            "signals": [],         # Pending entry/exit signals
            "daily_pnl": {
                "india": {"realized": 0.0, "unrealized": 0.0, "trades_today": 0},
                "usa": {"realized": 0.0, "unrealized": 0.0, "trades_today": 0},
            },
            "bot_status": {},      # bot_name -> {status, last_heartbeat, message}
            "alerts": [],          # Pending alert messages
            "market_data": {},     # symbol -> {price, timestamp}
            "halted": False,       # Emergency halt flag
            "last_snapshot": None,
        }
        self._snapshot_thread = None
        self._running = False

        # Load from disk if exists
        self._load_snapshot()

    # ── Lifecycle ────────────────────────────────────────────

    def start_snapshots(self):
        """Start background thread to periodically save state to disk."""
        if self._running:
            return
        self._running = True
        self._snapshot_thread = threading.Thread(
            target=self._snapshot_loop, daemon=True, name="state-snapshot",
        )
        self._snapshot_thread.start()
        logger.info("State snapshot thread started (interval=%ds)", SNAPSHOT_INTERVAL)

    def stop_snapshots(self):
        """Stop background snapshot thread and save final state."""
        self._running = False
        self._save_snapshot()
        logger.info("State snapshot thread stopped")

    def _snapshot_loop(self):
        """Periodically save state to disk."""
        while self._running:
            time.sleep(SNAPSHOT_INTERVAL)
            self._save_snapshot()

    def _save_snapshot(self):
        """Save current state to JSON file."""
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            with self._lock:
                self._state["last_snapshot"] = _now()
                data = json.dumps(self._state, indent=2, default=str)
            STATE_FILE.write_text(data, encoding="utf-8")
            logger.debug("State snapshot saved")
        except Exception:
            logger.exception("Failed to save state snapshot")

    def _load_snapshot(self):
        """Load state from disk if available."""
        if not STATE_FILE.exists():
            return
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            with self._lock:
                # Merge loaded state into defaults (keeps new keys)
                for key in self._state:
                    if key in data:
                        self._state[key] = data[key]
            logger.info("Loaded state snapshot from %s", data.get("last_snapshot", "unknown"))
        except Exception:
            logger.exception("Failed to load state snapshot — starting fresh")

    # ── Positions ────────────────────────────────────────────

    def open_position(
        self,
        market: str,
        symbol: str,
        direction: str,
        entry_price: float,
        shares: int,
        stop_loss: float,
        take_profit: float,
        atr: float,
        order_id: str = "",
    ):
        """Record a new open position."""
        with self._lock:
            self._state["positions"][market][symbol] = {
                "symbol": symbol,
                "direction": direction,
                "entry_price": entry_price,
                "shares": shares,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "trailing_stop": stop_loss,
                "atr_at_entry": atr,
                "entry_time": _now(),
                "order_id": order_id,
                "bars_held": 0,
                "peak_price": entry_price,
                "trough_price": entry_price,
                "breakeven_active": False,
                "unrealized_pnl": 0.0,
            }
            logger.info("Position opened: %s %s %s @ %.2f x %d", market, direction, symbol, entry_price, shares)

    def close_position(self, market: str, symbol: str, exit_price: float, exit_reason: str) -> dict | None:
        """
        Close a position and return the trade record.

        Returns:
            Trade dict with P&L, or None if no position found.
        """
        with self._lock:
            pos = self._state["positions"][market].pop(symbol, None)
            if not pos:
                logger.warning("No position to close for %s %s", market, symbol)
                return None

            direction = pos["direction"]
            entry = pos["entry_price"]
            shares = pos["shares"]

            if direction == "long":
                gross_pnl = (exit_price - entry) * shares
            else:
                gross_pnl = (entry - exit_price) * shares

            trade = {
                "symbol": symbol,
                "market": market,
                "direction": direction,
                "entry_price": entry,
                "exit_price": exit_price,
                "shares": shares,
                "gross_pnl": gross_pnl,
                "exit_reason": exit_reason,
                "entry_time": pos["entry_time"],
                "exit_time": _now(),
                "bars_held": pos["bars_held"],
            }

            # Update capital and daily P&L
            self._state["capital"][market]["current"] += gross_pnl
            self._state["daily_pnl"][market]["realized"] += gross_pnl
            self._state["daily_pnl"][market]["trades_today"] += 1

            # Log to order history
            self._state["orders"].append(trade)
            if len(self._state["orders"]) > 200:
                self._state["orders"] = self._state["orders"][-200:]

            logger.info(
                "Position closed: %s %s %s @ %.2f → %.2f  PnL=%.2f  reason=%s",
                market, direction, symbol, entry, exit_price, gross_pnl, exit_reason,
            )
            return trade

    def get_position(self, market: str, symbol: str) -> dict | None:
        """Get a single position."""
        with self._lock:
            return self._state["positions"][market].get(symbol)

    def get_all_positions(self, market: str) -> dict:
        """Get all open positions for a market."""
        with self._lock:
            return dict(self._state["positions"][market])

    def get_open_position_count(self, market: str) -> int:
        """Number of open positions for a market."""
        with self._lock:
            return len(self._state["positions"][market])

    def update_position(self, market: str, symbol: str, updates: dict):
        """Update fields on an open position (e.g. trailing stop, bars_held)."""
        with self._lock:
            pos = self._state["positions"][market].get(symbol)
            if pos:
                pos.update(updates)

    # ── Signals ──────────────────────────────────────────────

    def add_signal(
        self,
        market: str,
        symbol: str,
        direction: str,
        price: float,
        stop_loss: float,
        take_profit: float,
        atr: float,
        strategy: str = "momentum_daily",
    ):
        """Add an entry signal for execution_bot to pick up."""
        with self._lock:
            signal = {
                "market": market,
                "symbol": symbol,
                "direction": direction,
                "price": price,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "atr": atr,
                "strategy": strategy,
                "timestamp": _now(),
                "status": "pending",
            }
            self._state["signals"].append(signal)
            logger.info("Signal added: %s %s %s @ %.2f", market, direction, symbol, price)

    def get_pending_signals(self, market: str = None) -> list:
        """Get all pending signals, optionally filtered by market."""
        with self._lock:
            signals = [s for s in self._state["signals"] if s["status"] == "pending"]
            if market:
                signals = [s for s in signals if s["market"] == market]
            return signals

    def mark_signal_processed(self, signal: dict, status: str = "executed"):
        """Mark a signal as executed or rejected."""
        with self._lock:
            for s in self._state["signals"]:
                if (s["symbol"] == signal["symbol"]
                        and s["timestamp"] == signal["timestamp"]
                        and s["status"] == "pending"):
                    s["status"] = status
                    break
            # Prune old signals (keep last 100)
            self._state["signals"] = self._state["signals"][-100:]

    # ── Capital ──────────────────────────────────────────────

    def get_capital(self, market: str) -> float:
        """Get current available capital for a market."""
        with self._lock:
            return self._state["capital"][market]["current"]

    def get_day_start_capital(self, market: str) -> float:
        """Get capital at start of trading day."""
        with self._lock:
            return self._state["capital"][market]["day_start"]

    def reset_daily(self, market: str):
        """Reset daily counters at start of trading day."""
        with self._lock:
            self._state["capital"][market]["day_start"] = self._state["capital"][market]["current"]
            self._state["daily_pnl"][market] = {
                "realized": 0.0,
                "unrealized": 0.0,
                "trades_today": 0,
            }
            logger.info("Daily reset: %s capital=%.2f", market, self._state["capital"][market]["current"])

    # ── Daily P&L ────────────────────────────────────────────

    def get_daily_pnl(self, market: str) -> dict:
        """Get today's P&L for a market."""
        with self._lock:
            return dict(self._state["daily_pnl"][market])

    def update_unrealized_pnl(self, market: str, unrealized: float):
        """Update unrealized P&L (from current market prices)."""
        with self._lock:
            self._state["daily_pnl"][market]["unrealized"] = unrealized

    # ── Market Data ──────────────────────────────────────────

    def update_price(self, symbol: str, price: float):
        """Update latest price for a symbol."""
        with self._lock:
            self._state["market_data"][symbol] = {
                "price": price,
                "timestamp": _now(),
            }

    def get_price(self, symbol: str) -> float | None:
        """Get latest price for a symbol."""
        with self._lock:
            entry = self._state["market_data"].get(symbol)
            return entry["price"] if entry else None

    def get_all_prices(self) -> dict:
        """Get all latest prices."""
        with self._lock:
            return {sym: d["price"] for sym, d in self._state["market_data"].items()}

    # ── Bot Status ───────────────────────────────────────────

    def heartbeat(self, bot_name: str, message: str = "running"):
        """Record bot heartbeat."""
        with self._lock:
            self._state["bot_status"][bot_name] = {
                "status": "alive",
                "last_heartbeat": _now(),
                "message": message,
            }

    def get_bot_status(self) -> dict:
        """Get status of all bots."""
        with self._lock:
            return dict(self._state["bot_status"])

    # ── Alerts ───────────────────────────────────────────────

    def add_alert(self, level: str, message: str, source: str = "system"):
        """Queue an alert message for Telegram/dashboard."""
        with self._lock:
            self._state["alerts"].append({
                "level": level,  # info, warning, error, trade
                "message": message,
                "source": source,
                "timestamp": _now(),
                "sent": False,
            })
            # Keep last 500 alerts
            if len(self._state["alerts"]) > 500:
                self._state["alerts"] = self._state["alerts"][-500:]

    def get_unsent_alerts(self) -> list:
        """Get alerts that haven't been sent yet."""
        with self._lock:
            return [a for a in self._state["alerts"] if not a["sent"]]

    def mark_alert_sent(self, alert: dict):
        """Mark an alert as sent."""
        with self._lock:
            for a in self._state["alerts"]:
                if a["timestamp"] == alert["timestamp"] and a["message"] == alert["message"]:
                    a["sent"] = True
                    break

    # ── Emergency Halt ───────────────────────────────────────

    def halt(self, reason: str = "manual"):
        """Set emergency halt — all bots should stop trading."""
        with self._lock:
            self._state["halted"] = True
            self.add_alert("error", f"TRADING HALTED: {reason}", "system")
            logger.warning("TRADING HALTED: %s", reason)

    def resume(self):
        """Clear halt flag."""
        with self._lock:
            self._state["halted"] = False
            self.add_alert("info", "Trading resumed", "system")
            logger.info("Trading resumed")

    def is_halted(self) -> bool:
        """Check if trading is halted."""
        with self._lock:
            return self._state["halted"]

    # ── Full State ───────────────────────────────────────────

    def get_full_state(self) -> dict:
        """Get complete state snapshot (for dashboard API)."""
        with self._lock:
            return json.loads(json.dumps(self._state, default=str))


# Module-level singleton — import this everywhere
state = SharedState()
