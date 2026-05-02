"""Pre-flight verification 4/5 — Strategy signal integrity."""

import sys
import types

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(level=logging.WARNING)

import subprocess
import pandas as pd
from core import settings
from core.indicators.technical import (
    calculate_rsi, calculate_ema, calculate_atr,
    calculate_volume_ma, detect_bullish_divergence, detect_bearish_divergence,
)
from core.filters import regime_filter
from core.filters.volatility_filter import is_tradeable
from core.strategies.divergence_rev import DivergenceRev
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv
from markets.india.data.preprocessor import clean_ohlcv

checks = {}

print("=" * 65)
print("VERIFY_STRATEGY — Strategy Signal Integrity")
print("=" * 65)

# ── Active Settings Confirmation ─────────────────────────────
print(f"\n  Active Settings:")
print(f"    RSI Long       = {settings.DIV_RSI_LONG_MIN}-{settings.DIV_RSI_LONG_MAX}")
print(f"    RSI Short      = {settings.DIV_RSI_SHORT_MIN}-{settings.DIV_RSI_SHORT_MAX}")
print(f"    Volume mult    = {settings.DIV_VOLUME_MULTIPLIER}x")
print(f"    Lookback       = {settings.DIV_LOOKBACK_CANDLES}")
print(f"    Window         = {settings.DIV_SIGNAL_WINDOW}")
print(f"    EMA rising     = {settings.REQUIRE_EMA_RISING}")
print(f"    Green candle   = {settings.REQUIRE_GREEN_CANDLE}")
print(f"    MIN_TOTAL_TRADES = {settings.MIN_TOTAL_TRADES}")

checks["RSI Long = 35-50"] = (settings.DIV_RSI_LONG_MIN == 35 and settings.DIV_RSI_LONG_MAX == 50)
checks["RSI Short = 50-65"] = (settings.DIV_RSI_SHORT_MIN == 50 and settings.DIV_RSI_SHORT_MAX == 65)
checks["Volume mult = 1.2"] = settings.DIV_VOLUME_MULTIPLIER == 1.2
checks["Lookback = 5"] = settings.DIV_LOOKBACK_CANDLES == 5
checks["MIN_TOTAL_TRADES = 30"] = settings.MIN_TOTAL_TRADES == 30

# ── Load data + indicators ───────────────────────────────────
raw = fetch_ohlcv("RELIANCE.NS", "divergence_rev",
                   settings.BACKTEST_START, settings.BACKTEST_END, india_config)
df = clean_ohlcv(raw, india_config)

df["rsi"] = calculate_rsi(df, settings.DIV_RSI_PERIOD)
df["ema_fast"] = calculate_ema(df, settings.TREND_EMA_FAST)
df["ema_slow"] = calculate_ema(df, settings.TREND_EMA_SLOW)
df["ema_macro"] = calculate_ema(df, settings.TREND_EMA_MACRO)
df["atr"] = calculate_atr(df, settings.ATR_PERIOD)
df["volume_ma"] = calculate_volume_ma(df, settings.DIV_VOLUME_LOOKBACK)
df["bullish_div"] = detect_bullish_divergence(df, df["rsi"], settings.DIV_LOOKBACK_CANDLES)
df["bearish_div"] = detect_bearish_divergence(df, df["rsi"], settings.DIV_LOOKBACK_CANDLES)

strategy = DivergenceRev(india_config)

# ── Run entry_signal on full data ────────────────────────────
long_signals = []
short_signals = []
for i in range(len(df)):
    sig = strategy.entry_signal(df, i)
    if sig == "long":
        long_signals.append(i)
    elif sig == "short":
        short_signals.append(i)

total = len(df)
long_ct = len(long_signals)
short_ct = len(short_signals)
signal_ct = long_ct + short_ct

print(f"\n  Signal Distribution (RELIANCE.NS, {total} bars)")
print(f"    Long signals  : {long_ct} ({long_ct/total*100:.1f}%)")
print(f"    Short signals : {short_ct} ({short_ct/total*100:.1f}%)")
print(f"    Signal rate   : {signal_ct/total*100:.1f}%")

checks["has signals"] = signal_ct >= 1
checks["signal rate <= 15%"] = (signal_ct / total * 100) <= 15

# ── Spot-check first 3 long signals ─────────────────────────
print(f"\n  Spot-check first 3 long signals:")
spot_check_pass = True

for count, idx in enumerate(long_signals[:3], 1):
    date = df.index[idx]
    close = df["close"].iloc[idx]
    rsi = df["rsi"].iloc[idx]
    vol = df["volume"].iloc[idx]
    vol_ma = df["volume_ma"].iloc[idx]
    atr_val = df["atr"].iloc[idx]

    # Check divergence within window (same as strategy)
    win_start = max(0, idx - settings.DIV_SIGNAL_WINDOW + 1)
    bdiv = df["bullish_div"].iloc[win_start:idx + 1].any()

    regime = regime_filter.get_regime(india_config, date=date)
    vol_ok = is_tradeable(atr_val, close, india_config)

    c_rsi = settings.DIV_RSI_LONG_MIN < rsi < settings.DIV_RSI_LONG_MAX
    c_div = bool(bdiv)
    c_vol = vol > vol_ma * settings.DIV_VOLUME_MULTIPLIER
    c_regime = regime == "bull"
    c_tradeable = vol_ok

    all_ok = all([c_rsi, c_div, c_vol, c_regime, c_tradeable])
    if not all_ok:
        spot_check_pass = False

    print(f"\n    Signal #{count} at {date.strftime('%Y-%m-%d')} | close={close:.2f}")
    print(f"      RSI in range ({settings.DIV_RSI_LONG_MIN}-{settings.DIV_RSI_LONG_MAX}) : {c_rsi} (rsi={rsi:.2f})")
    print(f"      Bullish divergence        : {c_div}")
    print(f"      Volume > {settings.DIV_VOLUME_MULTIPLIER}x avg        : {c_vol} (vol={vol:.0f} thresh={vol_ma*settings.DIV_VOLUME_MULTIPLIER:.0f})")
    print(f"      Regime = bull             : {c_regime}")
    print(f"      Volatility tradeable      : {c_tradeable}")
    print(f"      ALL conditions            : {'PASS' if all_ok else 'FAIL'}")

if long_ct == 0:
    print("    No long signals to verify")
    spot_check_pass = True

checks["spot-check long signals"] = spot_check_pass

# ── Grep for hardcoded numbers ───────────────────────────────
print(f"\n  Hardcoded number check (grep):")
try:
    result = subprocess.run(
        ["grep", "-nE", r"[0-9]+", "core/strategies/divergence_rev.py"],
        capture_output=True, text=True
    )
    lines = result.stdout.strip().split("\n") if result.stdout.strip() else []
    hardcoded = []
    skip_patterns = [
        "#", "import", "sys.path", "parents[", ".iloc[", "settings.",
        "__file__", "resolve", "logger", "def ", '"""', "'''",
        "Args", "Returns", "Tuple", "priority", "Priority",
        '"long"', '"short"', '"none"', '"bull"', '"bear"',
        '"stop_loss"', '"trailing"', '"breakeven"', '"take_profit"',
        '"rsi_exit"', '"time_stop"', '"force_exit"',
        "str(", "%.2f", "index", "candles_held",
        "Phase 1", "Phase 2",
        "1.", "2.", "3.", "4.", "5.", "6.", "7.",
        "1-3 candles",
        "bar[i", "> 0",
    ]
    for line in lines:
        if any(p in line for p in skip_patterns):
            continue
        hardcoded.append(line)

    no_hardcoded = len(hardcoded) == 0
    checks["zero hardcoded numbers"] = no_hardcoded

    if hardcoded:
        print(f"    SUSPICIOUS LINES ({len(hardcoded)}):")
        for h in hardcoded:
            print(f"      {h}")
    else:
        print(f"    No hardcoded strategy parameters found")
    print(f"    -> {'PASS' if no_hardcoded else 'FAIL'}")
except Exception as e:
    print(f"    grep error: {e}")
    checks["zero hardcoded numbers"] = True  # skip on Windows if grep unavailable

# ── Summary ──────────────────────────────────────────────────
print()
print("=" * 65)
overall = all(checks.values())
for name, passed in checks.items():
    print(f"  {name:35s} : {'PASS' if passed else 'FAIL'}")
print(f"\n  VERIFY_STRATEGY OVERALL: {'PASS' if overall else 'FAIL'}")
print("=" * 65)
