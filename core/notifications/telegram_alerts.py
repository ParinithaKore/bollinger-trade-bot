"""
Telegram alert module — send messages to Telegram via Bot API.

Setup:
  1. Message @BotFather on Telegram → /newbot → get token
  2. Message @userinfobot → get your chat ID
  3. Add to .env:
     TELEGRAM_BOT_TOKEN=your_token_here
     TELEGRAM_CHAT_ID=your_chat_id_here

Usage:
    from core.notifications.telegram_alerts import send_alert, send_test
    send_alert("ENTRY LONG AAPL @ $253.28")
    send_test()  # sends a startup message
"""

import logging
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

# Load env
_root = Path(__file__).resolve().parents[2]
load_dotenv(_root / ".env")
load_dotenv(_root.parent / ".env")

logger = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"


def _get_config() -> tuple:
    """Get Telegram bot token and chat ID from environment."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    return token, chat_id


def send_message(text: str, parse_mode: str = "Markdown") -> bool:
    """
    Send a message to Telegram.

    Args:
        text: Message text (supports Markdown formatting).
        parse_mode: 'Markdown' or 'HTML'.

    Returns:
        True if sent successfully, False otherwise.
    """
    token, chat_id = _get_config()

    if not token or not chat_id:
        logger.warning("Telegram not configured — message logged only: %s", text[:100])
        return False

    import time as _time

    for attempt in range(3):
        try:
            resp = requests.post(
                f"{TELEGRAM_API}/bot{token}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )

            if resp.status_code == 200:
                logger.debug("Telegram message sent")
                return True
            else:
                logger.error("Telegram send failed: %s %s", resp.status_code, resp.text[:200])
                return False

        except requests.RequestException as e:
            if attempt < 2:
                logger.debug("Telegram attempt %d failed, retrying: %s", attempt + 1, e)
                _time.sleep(2)
            else:
                logger.error("Telegram request failed after 3 attempts: %s", e)
                return False

    return False


def send_alert(message: str, level: str = "info") -> bool:
    """
    Send a formatted alert to Telegram.

    Args:
        message: Alert text.
        level: 'info', 'warning', 'error', 'trade'.
    """
    icon = {
        "info": "\u2139\ufe0f",
        "warning": "\u26a0\ufe0f",
        "error": "\U0001f6a8",
        "trade": "\U0001f4ca",
    }.get(level, "\U0001f4cb")

    text = f"{icon} *{level.upper()}*\n{message}"
    return send_message(text)


def send_trade_alert(
    action: str,
    symbol: str,
    direction: str,
    price: float,
    shares: int = 0,
    pnl: float = 0.0,
    reason: str = "",
) -> bool:
    """
    Send a formatted trade alert.

    Args:
        action: 'ENTRY' or 'EXIT'.
        symbol: Ticker symbol.
        direction: 'long' or 'short'.
        price: Trade price.
        shares: Number of shares.
        pnl: P&L (for exits).
        reason: Exit reason (for exits).
    """
    if action.upper() == "ENTRY":
        text = (
            f"\U0001f4ca *{action.upper()} {direction.upper()}*\n"
            f"Symbol: `{symbol}`\n"
            f"Price: `${price:,.2f}`\n"
            f"Shares: `{shares}`"
        )
    else:
        pnl_emoji = "\u2705" if pnl >= 0 else "\u274c"
        text = (
            f"{pnl_emoji} *{action.upper()} {direction.upper()}*\n"
            f"Symbol: `{symbol}`\n"
            f"Price: `${price:,.2f}`\n"
            f"P&L: `{'+'if pnl>=0 else ''}{pnl:,.2f}`\n"
            f"Reason: _{reason}_"
        )
    return send_message(text)


def send_test() -> bool:
    """Send a test message to verify Telegram setup."""
    text = (
        "\U0001f916 *TradingBot v2.0 Online*\n"
        "\n"
        "Paper trading active.\n"
        "Monitoring 5 USA symbols.\n"
        "Strategy: `momentum_daily`\n"
        "Waiting for first signal.\n"
        "\n"
        "_META, AMZN, GOOGL, MSFT, AAPL_"
    )
    result = send_message(text)
    if result:
        print("  Telegram test message sent successfully!")
    else:
        token, chat_id = _get_config()
        if not token:
            print("  ERROR: TELEGRAM_BOT_TOKEN not set in .env")
        elif not chat_id:
            print("  ERROR: TELEGRAM_CHAT_ID not set in .env")
        else:
            print("  ERROR: Message failed — check token and chat ID")
    return result


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    send_test()
