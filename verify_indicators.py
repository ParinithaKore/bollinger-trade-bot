"""Pre-flight verification 2/5 — Indicator calculations."""

import sys
import types

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(level=logging.WARNING)

import pandas as pd
from core import settings
from core.indicators.technical import (
    calculate_rsi, calculate_ema, calculate_atr,
    calculate_volume_ma, calculate_macd,
    detect_bullish_divergence, detect_bearish_divergence,
)
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv
from markets.india.data.preprocessor import clean_ohlcv

# Load data
raw = fetch_ohlcv("RELIANCE.NS", "divergence_rev",
                   settings.BACKTEST_START, settings.BACKTEST_END, india_config)
df = clean_ohlcv(raw, india_config)
total = len(df)

# Calculate all indicators
rsi = calculate_rsi(df, settings.DIV_RSI_PERIOD)
ema9 = calculate_ema(df, settings.TREND_EMA_FAST)
ema21 = calculate_ema(df, settings.TREND_EMA_SLOW)
ema200 = calculate_ema(df, settings.TREND_EMA_MACRO)
atr = calculate_atr(df, settings.ATR_PERIOD)
vol_ma = calculate_volume_ma(df, settings.DIV_VOLUME_LOOKBACK)
macd = calculate_macd(df, settings.MACD_FAST, settings.MACD_SLOW, settings.MACD_SIGNAL)
bull_div = detect_bullish_divergence(df, rsi, settings.DIV_LOOKBACK_CANDLES)
bear_div = detect_bearish_divergence(df, rsi, settings.DIV_LOOKBACK_CANDLES)

checks = {}

print("=" * 65)
print("VERIFY_INDICATORS — Indicator Calculations on RELIANCE.NS")
print(f"Total bars: {total}")
print("=" * 65)

# ── RSI ──────────────────────────────────────────────────────
rsi_nan = rsi.isna().sum()
rsi_valid = rsi.dropna()
rsi_in_range = ((rsi_valid >= 0) & (rsi_valid <= 100)).all()
rsi_warmup_ok = rsi_nan == settings.DIV_RSI_PERIOD  # pandas-ta RSI warmup

checks["RSI NaN only in warmup"] = rsi_nan <= settings.DIV_RSI_PERIOD
checks["RSI range 0-100"] = bool(rsi_in_range)
print(f"\n  RSI(14)")
print(f"    NaN count       : {rsi_nan} (expected ~{settings.DIV_RSI_PERIOD})")
print(f"    Range 0-100     : {rsi_in_range}")
print(f"    Min={rsi_valid.min():.2f}  Max={rsi_valid.max():.2f}")

# ── EMA(9) ───────────────────────────────────────────────────
ema9_nan = ema9.isna().sum()
checks["EMA9 NaN only in warmup"] = ema9_nan <= settings.TREND_EMA_FAST
print(f"\n  EMA(9)")
print(f"    NaN count       : {ema9_nan} (expected ~{settings.TREND_EMA_FAST - 1})")

# ── EMA(21) ──────────────────────────────────────────────────
ema21_nan = ema21.isna().sum()
checks["EMA21 NaN only in warmup"] = ema21_nan <= settings.TREND_EMA_SLOW
print(f"\n  EMA(21)")
print(f"    NaN count       : {ema21_nan} (expected ~{settings.TREND_EMA_SLOW - 1})")

# ── EMA(200) ─────────────────────────────────────────────────
ema200_nan = ema200.isna().sum()
ema200_valid = ema200.dropna()
ema200_positive = (ema200_valid > 0).all()
checks["EMA200 NaN only in warmup"] = ema200_nan <= settings.TREND_EMA_MACRO
checks["EMA200 all positive"] = bool(ema200_positive)
print(f"\n  EMA(200)")
print(f"    NaN count       : {ema200_nan} (expected ~{settings.TREND_EMA_MACRO - 1})")
print(f"    All positive    : {ema200_positive}")
print(f"    Valid after row : {ema200_nan}")

# ── ATR ──────────────────────────────────────────────────────
atr_nan = atr.isna().sum()
atr_valid = atr.dropna()
atr_positive = (atr_valid > 0).all()
checks["ATR NaN only in warmup"] = atr_nan <= settings.ATR_PERIOD
checks["ATR all positive"] = bool(atr_positive)
print(f"\n  ATR(14)")
print(f"    NaN count       : {atr_nan} (expected ~{settings.ATR_PERIOD})")
print(f"    All positive    : {atr_positive}")
print(f"    Min={atr_valid.min():.4f}  Max={atr_valid.max():.4f}")

# ── Volume MA ────────────────────────────────────────────────
volma_nan = vol_ma.isna().sum()
volma_valid = vol_ma.dropna()
volma_positive = (volma_valid > 0).all()
checks["VolMA NaN only in warmup"] = volma_nan <= settings.DIV_VOLUME_LOOKBACK
checks["VolMA all positive"] = bool(volma_positive)
print(f"\n  Volume MA(20)")
print(f"    NaN count       : {volma_nan} (expected ~{settings.DIV_VOLUME_LOOKBACK - 1})")
print(f"    All positive    : {volma_positive}")

# ── MACD ─────────────────────────────────────────────────────
macd_nan = macd["macd"].isna().sum()
checks["MACD has valid values"] = macd["macd"].notna().sum() > 0
print(f"\n  MACD(12,26,9)")
print(f"    NaN count       : {macd_nan}")
print(f"    Valid values    : {macd['macd'].notna().sum()}")

# ── Divergence ───────────────────────────────────────────────
bull_count = bull_div.sum()
bear_count = bear_div.sum()
checks["bullish div count > 0"] = bull_count > 0
checks["bearish div count > 0"] = bear_count > 0
checks["bullish div count < 15%"] = bull_count < total * 0.15
checks["bearish div count < 15%"] = bear_count < total * 0.15
print(f"\n  Divergence (lookback={settings.DIV_LOOKBACK_CANDLES})")
print(f"    Bullish signals : {bull_count} ({bull_count/total*100:.1f}%)")
print(f"    Bearish signals : {bear_count} ({bear_count/total*100:.1f}%)")

# ── Summary ──────────────────────────────────────────────────
print()
print("=" * 65)
overall = all(checks.values())
for name, passed in checks.items():
    print(f"  {name:35s} : {'PASS' if passed else 'FAIL'}")
print(f"\n  VERIFY_INDICATORS OVERALL: {'PASS' if overall else 'FAIL'}")
print("=" * 65)
