"""
Execution bot — picks up signals from shared_state and places orders.

Flow:
  1. Poll shared_state for pending signals
  2. For entry signals: calculate position size, place order via broker
  3. For exit signals (direction="close"): close position via broker
  4. Record results back to shared_state
"""

import logging
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import settings
from core.shared_state import state
from core.risk.manager import calculate_position_size
from core.notifications.telegram_alerts import send_message

logger = logging.getLogger(__name__)


class ExecutionBot:
    """
    Executes trading signals by placing orders through the broker.

    In paper mode: simulates fills at signal price.
    In live mode: sends real orders to Upstox/Alpaca.
    """

    def __init__(self, market_name: str):
        self.market_name = market_name
        self.bot_name = f"execution_{market_name}"

        if market_name == "india":
            from markets.india import config as market_config
            from markets.india.broker.upstox_broker import UpstoxBroker
            self.broker = UpstoxBroker()
        else:
            from markets.usa import config as market_config
            from markets.usa.broker.alpaca_broker import AlpacaBroker
            self.broker = AlpacaBroker()

        self.market_config = market_config
        logger.info("ExecutionBot(%s) initialized", market_name)

    def process_signals(self):
        """Process all pending signals for this market."""
        if state.is_halted():
            return

        state.heartbeat(self.bot_name, "processing signals")
        signals = state.get_pending_signals(self.market_name)

        for signal in signals:
            try:
                self._execute_signal(signal)
            except Exception:
                logger.exception("Error executing signal: %s", signal)
                state.mark_signal_processed(signal, "error")

    def _execute_signal(self, signal: dict):
        """Execute a single signal."""
        symbol = signal["symbol"]
        direction = signal["direction"]

        if direction == "close":
            self._close_position(signal)
        else:
            self._open_position(signal)

    def _verify_state_sync(self, symbol: str, expected_exists: bool):
        """
        CHECK 3 — Verify position state is consistent after execution.

        Args:
            symbol: The symbol that was just traded.
            expected_exists: True if position should exist (after open),
                             False if it should not (after close).
        """
        position = state.get_position(self.market_name, symbol)
        actual_exists = position is not None

        if actual_exists != expected_exists:
            msg = (
                f"STATE SYNC FAILURE — {symbol}: "
                f"expected position {'exists' if expected_exists else 'removed'}, "
                f"actual {'exists' if actual_exists else 'removed'}"
            )
            logger.error(msg)
            state.add_alert("error", msg, self.bot_name)
            send_message(
                f"<b>STATE SYNC FAILURE</b>\n{symbol} — manual check required",
                parse_mode="HTML",
            )

    def _verify_exit_complete(self, symbol: str, trade: dict | None, pre_exit_pnl: float):
        """
        CHECK 4 — Verify all exit artifacts are updated.

        Args:
            symbol: The closed symbol.
            trade: The trade record from close_position.
            pre_exit_pnl: Realized P&L before this exit.
        """
        failed_checks = []

        # Position should be removed
        if state.get_position(self.market_name, symbol) is not None:
            failed_checks.append("position_not_removed")

        # P&L should have changed
        current_pnl = state.get_daily_pnl(self.market_name)["realized"]
        if trade and abs(current_pnl - pre_exit_pnl) < 0.001:
            failed_checks.append("pnl_not_updated")

        # Trade record should exist
        if trade is None:
            failed_checks.append("no_trade_record")

        if failed_checks:
            msg = f"Exit incomplete for {symbol}: {', '.join(failed_checks)}"
            logger.error(msg)
            state.add_alert("error", msg, self.bot_name)
        else:
            logger.info("Exit verified complete: %s", symbol)

    def _is_position_size_safe(
        self, shares: int, price: float, capital: float,
    ) -> bool:
        """
        Final safety check before order.
        Position value must not exceed capital / MAX_OPEN_POSITIONS.
        """
        position_value = shares * price
        max_allowed = capital / settings.MAX_OPEN_POSITIONS

        if position_value > max_allowed * 1.05:
            logger.error(
                "Position size safety check FAILED: "
                "value=%.2f max=%.2f (%.1f%%)",
                position_value, max_allowed,
                (position_value / max_allowed) * 100,
            )
            return False
        return True

    def _open_position(self, signal: dict):
        """Open a new position from an entry signal."""
        symbol = signal["symbol"]
        direction = signal["direction"]
        price = signal["price"]
        stop_loss = signal["stop_loss"]
        take_profit = signal["take_profit"]
        atr = signal["atr"]

        # Calculate position size
        capital = state.get_capital(self.market_name)
        shares = calculate_position_size(capital, price, stop_loss)

        if shares <= 0:
            logger.warning("Position size 0 for %s — skipping", symbol)
            state.mark_signal_processed(signal, "rejected_size")
            return

        # Safety check — prevent any single position from using too much capital
        if not self._is_position_size_safe(shares, price, capital):
            state.mark_signal_processed(signal, "rejected_safety")
            state.add_alert(
                "error",
                f"Position size safety BLOCKED: {symbol} "
                f"{shares} shares @ {price:.2f} = {shares * price:,.2f} "
                f"exceeds max {capital / settings.MAX_OPEN_POSITIONS:,.2f}",
                self.bot_name,
            )
            return

        # Place order
        side = "BUY" if direction == "long" else "SELL"
        result = self.broker.place_order(
            symbol=symbol,
            side=side,
            quantity=shares,
            order_type="MARKET",
            product="D",  # Delivery for daily strategy
        )

        if result["status"] in ("complete", "filled", "pending"):
            # Record position in shared state
            state.open_position(
                market=self.market_name,
                symbol=symbol,
                direction=direction,
                entry_price=price,
                shares=shares,
                stop_loss=stop_loss,
                take_profit=take_profit,
                atr=atr,
                order_id=result.get("order_id", ""),
            )
            state.mark_signal_processed(signal, "executed")

            # CHECK 3 — verify state sync after open
            self._verify_state_sync(symbol, expected_exists=True)

            cost = price * shares
            state.add_alert(
                "trade",
                (f"OPENED {direction.upper()} {symbol}\n"
                 f"  Price: {self.market_config.CURRENCY_SYMBOL}{price:,.2f}\n"
                 f"  Shares: {shares}\n"
                 f"  Cost: {self.market_config.CURRENCY_SYMBOL}{cost:,.2f}\n"
                 f"  SL: {self.market_config.CURRENCY_SYMBOL}{stop_loss:,.2f}\n"
                 f"  TP: {self.market_config.CURRENCY_SYMBOL}{take_profit:,.2f}"),
                self.bot_name,
            )
        else:
            state.mark_signal_processed(signal, "rejected")
            state.add_alert(
                "warning",
                f"Order REJECTED: {direction} {symbol} — {result.get('message', '')}",
                self.bot_name,
            )

    def _close_position(self, signal: dict):
        """Close an existing position."""
        symbol = signal["symbol"]
        price = signal["price"]

        position = state.get_position(self.market_name, symbol)
        if not position:
            state.mark_signal_processed(signal, "no_position")
            return

        # CHECK 4 — capture pre-exit P&L for verification
        pre_exit_pnl = state.get_daily_pnl(self.market_name)["realized"]

        # Place closing order
        side = "SELL" if position["direction"] == "long" else "BUY"
        result = self.broker.place_order(
            symbol=symbol,
            side=side,
            quantity=position["shares"],
            order_type="MARKET",
            product="D",
        )

        if result["status"] in ("complete", "filled", "pending"):
            trade = state.close_position(self.market_name, symbol, price, "signal_exit")
            state.mark_signal_processed(signal, "executed")

            # CHECK 3 — verify position removed from state
            self._verify_state_sync(symbol, expected_exists=False)

            # CHECK 4 — verify exit complete
            self._verify_exit_complete(symbol, trade, pre_exit_pnl)

            if trade:
                pnl = trade["gross_pnl"]
                emoji = "+" if pnl >= 0 else ""
                state.add_alert(
                    "trade",
                    (f"CLOSED {position['direction'].upper()} {symbol}\n"
                     f"  Entry: {self.market_config.CURRENCY_SYMBOL}{position['entry_price']:,.2f}\n"
                     f"  Exit: {self.market_config.CURRENCY_SYMBOL}{price:,.2f}\n"
                     f"  P&L: {emoji}{self.market_config.CURRENCY_SYMBOL}{pnl:,.2f}\n"
                     f"  Bars held: {position.get('bars_held', 0)}"),
                    self.bot_name,
                )
        else:
            state.mark_signal_processed(signal, "close_failed")
            state.add_alert(
                "error",
                f"CLOSE FAILED: {symbol} — {result.get('message', '')}",
                self.bot_name,
            )

    def run_loop(self, interval_seconds: int = 10):
        """Run execution processing in a loop."""
        logger.info("ExecutionBot(%s) starting loop (interval=%ds)", self.market_name, interval_seconds)
        while True:
            try:
                self.process_signals()
            except Exception:
                logger.exception("ExecutionBot loop error")
            time.sleep(interval_seconds)
