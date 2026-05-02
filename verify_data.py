"""Pre-flight verification 1/5 — Data pipeline integrity."""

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
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india
from markets.usa import config as usa_config
from markets.usa.data.fetcher import fetch_ohlcv as fetch_usa
from markets.usa.data.preprocessor import clean_ohlcv as clean_usa

results = {}

REQUIRED_COLS = ["open", "high", "low", "close", "volume"]

def check_symbol(name, fetch_fn, clean_fn, market_config):
    """Run all data checks for one symbol. Returns dict of check -> bool."""
    checks = {}
    raw = fetch_fn(name, "divergence_rev", settings.BACKTEST_START, settings.BACKTEST_END, market_config)
    df = clean_fn(raw, market_config)

    # 1. Row count
    checks["rows >= MIN_REQUIRED_ROWS"] = len(df) >= settings.MIN_REQUIRED_ROWS

    # 2. Required columns present
    checks["columns present"] = all(c in df.columns for c in REQUIRED_COLS)

    # 3. No NaN in OHLCV
    ohlcv_nan = df[REQUIRED_COLS].isna().sum().sum()
    checks["zero NaN in OHLCV"] = ohlcv_nan == 0

    # 4. No zero volume
    zero_vol = (df["volume"] == 0).sum()
    checks["zero-volume bars"] = zero_vol == 0

    # 5. OHLC integrity: high >= low, high >= open, high >= close, low <= open, low <= close
    ohlc_ok = (
        (df["high"] >= df["low"]).all()
        and (df["high"] >= df["open"]).all()
        and (df["high"] >= df["close"]).all()
        and (df["low"] <= df["open"]).all()
        and (df["low"] <= df["close"]).all()
    )
    checks["OHLC integrity"] = bool(ohlc_ok)

    # 6. Index is DatetimeIndex
    checks["DatetimeIndex"] = isinstance(df.index, pd.DatetimeIndex)

    # 7. Data spans expected range (at least 2 years)
    date_range_days = (df.index[-1] - df.index[0]).days
    checks["date range >= 700 days"] = date_range_days >= 700

    # 8. No duplicate dates
    checks["no duplicate dates"] = not df.index.duplicated().any()

    # 9. Sorted ascending
    checks["sorted ascending"] = df.index.is_monotonic_increasing

    return checks, len(df)


print("=" * 65)
print("VERIFY_DATA — Data Pipeline Integrity")
print("=" * 65)

for sym, fetch_fn, clean_fn, cfg, market_name in [
    ("RELIANCE.NS", fetch_india, clean_india, india_config, "India"),
    ("AAPL", fetch_usa, clean_usa, usa_config, "USA"),
]:
    print(f"\n  {sym} ({market_name})")
    print(f"  {'-' * 50}")
    checks, row_count = check_symbol(sym, fetch_fn, clean_fn, cfg)
    all_pass = True
    for check_name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"    {check_name:30s} : {status}")
    print(f"    {'rows':30s} : {row_count}")
    results[sym] = all_pass

print()
print("=" * 65)
overall = all(results.values())
for sym, passed in results.items():
    print(f"  {sym:15s} : {'PASS' if passed else 'FAIL'}")
print(f"\n  VERIFY_DATA OVERALL: {'PASS' if overall else 'FAIL'}")
print("=" * 65)
