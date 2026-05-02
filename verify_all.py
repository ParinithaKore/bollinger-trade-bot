"""Pre-flight verification 5/5 — Summary of all checks."""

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
from core.risk.manager import (
    calculate_stop_loss, calculate_take_profit, calculate_trailing_stop,
    should_move_to_breakeven, calculate_position_size, check_daily_loss_limit,
)
from core.strategies.divergence_rev import DivergenceRev
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india
from markets.usa import config as usa_config
from markets.usa.data.fetcher import fetch_ohlcv as fetch_usa
from markets.usa.data.preprocessor import clean_ohlcv as clean_usa

all_checks = {}

print("=" * 65)
print("VERIFY_ALL — Pre-Flight Summary for Step 9")
print("=" * 65)

# ═══════════════════════════════════════════════════════════════
# 1. DATA PIPELINE
# ═══════════════════════════════════════════════════════════════
print("\n[1] DATA PIPELINE")
REQUIRED_COLS = ["open", "high", "low", "close", "volume"]

for sym, fetch_fn, clean_fn, cfg in [
    ("RELIANCE.NS", fetch_india, clean_india, india_config),
    ("AAPL", fetch_usa, clean_usa, usa_config),
]:
    raw = fetch_fn(sym, "divergence_rev", settings.BACKTEST_START, settings.BACKTEST_END, cfg)
    df = clean_fn(raw, cfg)

    rows_ok = len(df) >= settings.MIN_REQUIRED_ROWS
    cols_ok = all(c in df.columns for c in REQUIRED_COLS)
    nan_ok = df[REQUIRED_COLS].isna().sum().sum() == 0
    zero_vol_ok = (df["volume"] == 0).sum() == 0
    ohlc_ok = bool(
        (df["high"] >= df["low"]).all()
        and (df["high"] >= df["open"]).all()
        and (df["high"] >= df["close"]).all()
    )
    sorted_ok = df.index.is_monotonic_increasing

    data_pass = all([rows_ok, cols_ok, nan_ok, zero_vol_ok, ohlc_ok, sorted_ok])
    all_checks[f"data_{sym}"] = data_pass
    print(f"  {sym:15s} rows={len(df)} | cols={cols_ok} | nan={nan_ok} | ohlc={ohlc_ok} -> {'PASS' if data_pass else 'FAIL'}")

# ═══════════════════════════════════════════════════════════════
# 2. INDICATORS
# ═══════════════════════════════════════════════════════════════
print("\n[2] INDICATORS (RELIANCE.NS)")
raw = fetch_india("RELIANCE.NS", "divergence_rev", settings.BACKTEST_START, settings.BACKTEST_END, india_config)
df = clean_india(raw, india_config)
total = len(df)

rsi = calculate_rsi(df, settings.DIV_RSI_PERIOD)
ema200 = calculate_ema(df, settings.TREND_EMA_MACRO)
atr = calculate_atr(df, settings.ATR_PERIOD)
vol_ma = calculate_volume_ma(df, settings.DIV_VOLUME_LOOKBACK)
bull_div = detect_bullish_divergence(df, rsi, settings.DIV_LOOKBACK_CANDLES)

rsi_valid = rsi.dropna()
rsi_ok = bool(((rsi_valid >= 0) & (rsi_valid <= 100)).all())
atr_ok = bool((atr.dropna() > 0).all())
ema200_ok = bool((ema200.dropna() > 0).all())
div_ok = 0 < bull_div.sum() < total * 0.15

all_checks["indicators_rsi_range"] = rsi_ok
all_checks["indicators_atr_positive"] = atr_ok
all_checks["indicators_ema200_valid"] = ema200_ok
all_checks["indicators_divergence"] = div_ok

print(f"  RSI 0-100          : {'PASS' if rsi_ok else 'FAIL'}")
print(f"  ATR positive       : {'PASS' if atr_ok else 'FAIL'}")
print(f"  EMA200 valid       : {'PASS' if ema200_ok else 'FAIL'}")
print(f"  Divergence count   : {bull_div.sum()} -> {'PASS' if div_ok else 'FAIL'}")

# ═══════════════════════════════════════════════════════════════
# 3. RISK MANAGER
# ═══════════════════════════════════════════════════════════════
print("\n[3] RISK MANAGER")

sl = calculate_stop_loss(100.0, 2.0, "long")
tp = calculate_take_profit(100.0, 2.0, "long")
sl_ok = abs(sl - 97.0) < 0.01
tp_ok = abs(tp - 105.0) < 0.01
rr = abs(tp - 100) / abs(100 - sl)
rr_ok = abs(rr - 1.67) < 0.01

pos = calculate_position_size(100000.0, 500.0, 490.0)
pos_ok = pos > 0
zero = calculate_position_size(100000.0, 100.0, 100.0)
zero_ok = zero == 0

loss_2 = check_daily_loss_limit(100000.0, 98000.0)
loss_3 = check_daily_loss_limit(100000.0, 97000.0)
loss_4 = check_daily_loss_limit(100000.0, 96000.0)
loss_ok = (not loss_2) and loss_3 and loss_4

ts1 = calculate_trailing_stop(95.0, 100.0, 2.0, "long")
ts2 = calculate_trailing_stop(ts1, 105.0, 2.0, "long")
ts3 = calculate_trailing_stop(ts2, 102.0, 2.0, "long")
trail_ok = ts2 >= ts1 and ts3 >= ts2

all_checks["risk_sl_tp"] = sl_ok and tp_ok
all_checks["risk_rr_ratio"] = rr_ok
all_checks["risk_position_size"] = pos_ok and zero_ok
all_checks["risk_daily_loss"] = loss_ok
all_checks["risk_trailing_stop"] = trail_ok

print(f"  SL/TP math         : {'PASS' if sl_ok and tp_ok else 'FAIL'} (SL={sl:.2f} TP={tp:.2f})")
print(f"  R:R ratio          : {'PASS' if rr_ok else 'FAIL'} ({rr:.2f})")
print(f"  Position sizing    : {'PASS' if pos_ok and zero_ok else 'FAIL'} (pos={pos}, zero={zero})")
print(f"  Daily loss limit   : {'PASS' if loss_ok else 'FAIL'} (-2%={loss_2}, -3%={loss_3}, -4%={loss_4})")
print(f"  Trailing stop      : {'PASS' if trail_ok else 'FAIL'} ({ts1:.1f} -> {ts2:.1f} -> {ts3:.1f})")

# ═══════════════════════════════════════════════════════════════
# 4. STRATEGY SIGNALS
# ═══════════════════════════════════════════════════════════════
print("\n[4] STRATEGY SIGNALS")

# Settings verification
settings_ok = (
    settings.DIV_RSI_LONG_MIN == 35
    and settings.DIV_RSI_LONG_MAX == 50
    and settings.DIV_RSI_SHORT_MIN == 50
    and settings.DIV_RSI_SHORT_MAX == 65
    and settings.DIV_VOLUME_MULTIPLIER == 1.2
    and settings.DIV_LOOKBACK_CANDLES == 5
    and settings.MIN_TOTAL_TRADES == 30
)
all_checks["strategy_settings"] = settings_ok
print(f"  Settings correct   : {'PASS' if settings_ok else 'FAIL'}")

# Signal counts per market
for market_name, symbols, fetch_fn, clean_fn, cfg, min_target in [
    ("India", india_config.SYMBOLS, fetch_india, clean_india, india_config, 25),
    ("USA", usa_config.SYMBOLS, fetch_usa, clean_usa, usa_config, 25),
]:
    strategy = DivergenceRev(cfg)
    market_total = 0
    per_sym = []
    for sym in symbols:
        raw = fetch_fn(sym, "divergence_rev", settings.BACKTEST_START, settings.BACKTEST_END, cfg)
        d = clean_fn(raw, cfg)
        d["rsi"] = calculate_rsi(d, settings.DIV_RSI_PERIOD)
        d["ema_fast"] = calculate_ema(d, settings.TREND_EMA_FAST)
        d["ema_slow"] = calculate_ema(d, settings.TREND_EMA_SLOW)
        d["ema_macro"] = calculate_ema(d, settings.TREND_EMA_MACRO)
        d["atr"] = calculate_atr(d, settings.ATR_PERIOD)
        d["volume_ma"] = calculate_volume_ma(d, settings.DIV_VOLUME_LOOKBACK)
        d["bullish_div"] = detect_bullish_divergence(d, d["rsi"], settings.DIV_LOOKBACK_CANDLES)
        d["bearish_div"] = detect_bearish_divergence(d, d["rsi"], settings.DIV_LOOKBACK_CANDLES)

        count = sum(1 for i in range(len(d)) if strategy.entry_signal(d, i) != "none")
        market_total += count
        per_sym.append(f"{sym}={count}")

    market_ok = market_total >= min_target
    all_checks[f"strategy_{market_name.lower()}_signals"] = market_ok
    print(f"  {market_name:5s} signals      : {market_total} (min {min_target}) -> {'PASS' if market_ok else 'FAIL'}")
    print(f"    Per symbol: {', '.join(per_sym)}")

grand_total_key = "strategy_grand_total"
india_total = all_checks.get("strategy_india_signals", False)
usa_total = all_checks.get("strategy_usa_signals", False)

# ═══════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════
print()
print("=" * 65)
print("FINAL PRE-FLIGHT SUMMARY")
print("=" * 65)

sections = {
    "DATA PIPELINE": ["data_RELIANCE.NS", "data_AAPL"],
    "INDICATORS": ["indicators_rsi_range", "indicators_atr_positive",
                    "indicators_ema200_valid", "indicators_divergence"],
    "RISK MANAGER": ["risk_sl_tp", "risk_rr_ratio", "risk_position_size",
                     "risk_daily_loss", "risk_trailing_stop"],
    "STRATEGY": ["strategy_settings", "strategy_india_signals", "strategy_usa_signals"],
}

section_results = {}
for section_name, keys in sections.items():
    section_pass = all(all_checks.get(k, False) for k in keys)
    section_results[section_name] = section_pass
    print(f"  {section_name:20s} : {'PASS' if section_pass else 'FAIL'}")

print()
overall = all(section_results.values())
if overall:
    print("  *** READY FOR STEP 9 ***")
else:
    print("  *** NOT READY — FIX FAILURES ABOVE ***")
print()
print("=" * 65)
