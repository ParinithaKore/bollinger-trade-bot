"""
Upstox instrument key resolver — maps friendly symbols to Upstox keys.

Downloads the NSE instrument master from Upstox, caches it locally,
and provides lookup by trading symbol or ISIN.

Usage:
    from markets.india.data.instrument_resolver import resolve_instrument_key
    key = resolve_instrument_key("RELIANCE.NS")
    # → "NSE_EQ|INE002A01018"
"""

import gzip
import json
import logging
import os
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
CACHE_FILE = CACHE_DIR / "nse_instruments.json"
CACHE_MAX_AGE_SECONDS = 86400  # Re-download if older than 24 hours


def _download_master() -> list:
    """Download and decompress the Upstox NSE instrument master."""
    logger.info("Downloading Upstox instrument master from %s", MASTER_URL)
    resp = requests.get(MASTER_URL, timeout=60)
    resp.raise_for_status()
    data = json.loads(gzip.decompress(resp.content))
    logger.info("Downloaded %d instruments", len(data))
    return data


def _load_master() -> list:
    """Load instrument master, using cache if fresh enough."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_FILE.exists():
        age = time.time() - CACHE_FILE.stat().st_mtime
        if age < CACHE_MAX_AGE_SECONDS:
            logger.debug("Using cached instrument master (age=%.0fs)", age)
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)

    data = _download_master()

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)
    logger.info("Cached instrument master to %s", CACHE_FILE)

    return data


def _build_equity_map(master: list) -> dict:
    """
    Build mapping: trading_symbol → instrument_key for NSE equities.

    Only includes segment=NSE_EQ, instrument_type=EQ.
    """
    eq_map = {}
    for item in master:
        if item.get("segment") == "NSE_EQ" and item.get("instrument_type") == "EQ":
            symbol = item.get("trading_symbol", "")
            key = item.get("instrument_key", "")
            if symbol and key:
                eq_map[symbol] = key
    return eq_map


def _build_index_map(master: list) -> dict:
    """Build mapping: index name → instrument_key for NSE indices."""
    idx_map = {}
    for item in master:
        if item.get("segment") == "NSE_INDEX":
            name = item.get("name", "")
            key = item.get("instrument_key", "")
            if name and key:
                idx_map[name] = key
    return idx_map


# Module-level cache (populated on first call)
_equity_map: dict | None = None
_index_map: dict | None = None


def _ensure_maps():
    """Load maps if not yet loaded."""
    global _equity_map, _index_map
    if _equity_map is None:
        master = _load_master()
        _equity_map = _build_equity_map(master)
        _index_map = _build_index_map(master)
        logger.info(
            "Built maps: %d equities, %d indices",
            len(_equity_map), len(_index_map),
        )


def resolve_instrument_key(symbol: str) -> str | None:
    """
    Map a friendly symbol to its Upstox instrument key.

    Accepts:
      - "RELIANCE.NS" → strips .NS suffix → looks up "RELIANCE"
      - "RELIANCE"    → direct lookup
      - "^NSEI"       → maps to Nifty 50 index

    Returns:
        Upstox instrument key string, or None if not found.

    Examples:
        "RELIANCE.NS"  → "NSE_EQ|INE002A01018"
        "INFY.NS"      → "NSE_EQ|INE009A01021"
        "HDFCBANK.NS"  → "NSE_EQ|INE040A01034"
        "TCS.NS"       → "NSE_EQ|INE467B01029"
        "ICICIBANK.NS" → "NSE_EQ|INE090A01021"
        "^NSEI"        → "NSE_INDEX|Nifty 50"
    """
    _ensure_maps()

    # Handle index symbols
    INDEX_ALIASES = {
        "^NSEI": "Nifty 50",
        "^NSEBANK": "Nifty Bank",
    }
    if symbol in INDEX_ALIASES:
        index_name = INDEX_ALIASES[symbol]
        key = _index_map.get(index_name)
        if key:
            return key
        logger.warning("Index %s (%s) not found in master", symbol, index_name)
        return None

    # Strip .NS suffix for equity lookup
    clean = symbol.replace(".NS", "").replace(".BO", "")
    key = _equity_map.get(clean)

    if key is None:
        logger.warning("Symbol %s (clean=%s) not found in instrument master", symbol, clean)

    return key


def resolve_regime_key(regime_symbol: str) -> str | None:
    """Resolve a regime index symbol to Upstox key."""
    return resolve_instrument_key(regime_symbol)


def clear_cache():
    """Force re-download on next call."""
    global _equity_map, _index_map
    _equity_map = None
    _index_map = None
    if CACHE_FILE.exists():
        CACHE_FILE.unlink()
        logger.info("Cleared instrument cache")
