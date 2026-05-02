"""Phase 2 Step 1 — Test Upstox 15-min fetch for RELIANCE.NS."""

import sys
import types

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from datetime import datetime, timedelta
from core import settings
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv

# Calculate 6 months ago
end_date = datetime.now().strftime("%Y-%m-%d")
start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

print()
print("=" * 65)
print("  PHASE 2 STEP 1 — Upstox 15-min Fetch Test")
print("=" * 65)
print(f"  Symbol:     RELIANCE.NS")
print(f"  Mode:       {settings.DATA_MODE}")
print(f"  Timeframe:  {settings.BACKTEST_TIMEFRAME}")
print(f"  Period:     {start_date} to {end_date}")
print()

df = fetch_ohlcv("RELIANCE.NS", "divergence_rev", start_date, end_date, india_config)

if df.empty:
    print("  ERROR: No data returned!")
    sys.exit(1)

print(f"  Shape:      {df.shape}")
print(f"  Date range: {df.index[0]} to {df.index[-1]}")
print(f"  Timezone:   {df.index.tz}")
print(f"  Columns:    {list(df.columns)}")
print(f"  Dtype:      {df.dtypes.to_dict()}")
print()

print("  -- First 5 rows --")
print(df.head().to_string())
print()

print("  -- Last 5 rows --")
print(df.tail().to_string())
print()

# Data quality checks
nan_count = df.isna().sum().sum()
print(f"  NaN values:    {nan_count}")
print(f"  Min volume:    {df['volume'].min()}")
print(f"  Max volume:    {df['volume'].max()}")
print(f"  OHLC valid:    {(df['high'] >= df['low']).all()}")
print(f"  Total rows:    {len(df)}")

# Count trading days
unique_days = df.index.date
unique_dates = set(unique_days)
print(f"  Trading days:  {len(unique_dates)}")

# Candles per day (sample)
from collections import Counter
day_counts = Counter(str(d) for d in unique_days)
sample_day = list(day_counts.keys())[-1]
print(f"  Candles on {sample_day}: {day_counts[sample_day]}")
print()
print("=" * 65)
