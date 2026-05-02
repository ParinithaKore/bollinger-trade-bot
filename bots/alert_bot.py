"""
Alert bot — sends notifications via Telegram.

Responsibilities:
  1. Poll shared_state for unsent alerts
  2. Format and send via Telegram Bot API
  3. Mark alerts as sent
  4. Rate-limit to avoid Telegram API throttling
"""

import logging
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.shared_state import state
from core.notifications.telegram_alerts import send_message, send_test

logger = logging.getLogger(__name__)

MIN_SEND_INTERVAL = 1.0  # Minimum seconds between messages (Telegram rate limit)


class AlertBot:
    """
    Sends alert messages to Telegram.
    """

    def __init__(self):
        self.bot_name = "alert"
        self._last_send_time = 0.0

        # Check if Telegram is configured
        from core.notifications.telegram_alerts import _get_config
        token, chat_id = _get_config()
        self._telegram_enabled = bool(token and chat_id)

        if not self._telegram_enabled:
            logger.warning("Telegram credentials not set — alerts will be logged only")

        logger.info("AlertBot initialized (telegram=%s)", "enabled" if self._telegram_enabled else "disabled")

    def process_alerts(self):
        """Send all unsent alerts via Telegram."""
        state.heartbeat(self.bot_name, "processing alerts")

        alerts = state.get_unsent_alerts()
        for alert in alerts:
            self._send_alert(alert)
            state.mark_alert_sent(alert)

    def _send_alert(self, alert: dict):
        """Send a single alert."""
        level = alert.get("level", "info")
        message = alert.get("message", "")
        source = alert.get("source", "system")
        timestamp = alert.get("timestamp", "")[:19]

        # Format message
        level_icon = {
            "info": "\u2139\ufe0f",
            "warning": "\u26a0\ufe0f",
            "error": "\U0001f6a8",
            "trade": "\U0001f4ca",
        }.get(level, "\U0001f4cb")

        # Escape HTML entities in dynamic content
        safe_msg = (
            message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        safe_src = (
            source.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        text = (
            f"{level_icon} <b>{level.upper()}</b> | {safe_src}\n"
            f"{safe_msg}\n"
            f"<i>{timestamp}</i>"
        )

        # Always log
        logger.info("ALERT [%s] %s: %s", level, source, message)

        # Send to Telegram if configured
        if self._telegram_enabled:
            self._rate_limited_send(text, parse_mode="HTML")

    def _rate_limited_send(self, text: str, parse_mode: str = "Markdown"):
        """Send a message to Telegram with rate limiting."""
        elapsed = time.time() - self._last_send_time
        if elapsed < MIN_SEND_INTERVAL:
            time.sleep(MIN_SEND_INTERVAL - elapsed)

        send_message(text, parse_mode=parse_mode)
        self._last_send_time = time.time()

    def send_startup_message(self):
        """Send the startup test message."""
        send_test()

    def send_direct(self, message: str):
        """Send a direct message (bypass alert queue)."""
        if self._telegram_enabled:
            self._rate_limited_send(message)
        logger.info("Direct alert: %s", message)

    def run_loop(self, interval_seconds: int = 5):
        """Run alert processing in a loop."""
        logger.info("AlertBot starting loop (interval=%ds)", interval_seconds)
        while True:
            try:
                self.process_alerts()
            except Exception:
                logger.exception("AlertBot loop error")
            time.sleep(interval_seconds)
