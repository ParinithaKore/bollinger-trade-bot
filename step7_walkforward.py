"""Step 7 -- Walk-forward analysis: full backtest, split trades by year."""

import sys
import types

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from core import settings
from core.strategies.momentum_daily import MomentumDaily
from core.backtesting.engine import BacktestEngine
from core.filters import regime_filter

# Shared ATR settings
settings.DATA_MODE = "backtest"
settings.BACKTEST_TIMEFRAME = "1d"
settings.MIN_REQUIRED_ROWS = 100
settings.TREND_EMA_FAST = settings.MOM_EMA_FAST
settings.TREND_EMA_SLOW = settings.MOM_EMA_SLOW
settings.ATR_STOP_MULTIPLIER = 1.5
settings.ATR_TARGET_MULTIPLIER = 4.0
settings.ATR_TRAIL_MULTIPLIER = 2.5
settings.BREAKEVEN_TRIGGER_MULT = 10.0
settings.BACKTEST_START = "2023-01-01"
settings.BACKTEST_END = "2026-01-01"


def walkforward_from_trades(trades):
    """Split trades into yearly buckets by entry_date and compute PF per year."""
    years = {}
    for t in trades:
        ed = t["entry_date"]
        if hasattr(ed, "year"):
            y = ed.year
        else:
            y = int(str(ed)[:4])
        years.setdefault(y, []).append(t)

    results = []
    for y in sorted(years):
        bucket = years[y]
        n = len(bucket)
        wins = [t for t in bucket if t["pnl_currency"] > 0]
        losses = [t for t in bucket if t["pnl_currency"] <= 0]
        gp = sum(t["pnl_currency"] for t in wins)
        gl = abs(sum(t["pnl_currency"] for t in losses))
        pf = gp / gl if gl > 0 else float("inf")
        wr = len(wins) / n * 100 if n > 0 else 0
        pnl = sum(t["pnl_currency"] for t in bucket)
        results.append({"year": y, "trades": n, "pf": pf, "wr": wr, "pnl": pnl})
    return results


# ── India ──
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india

regime_filter.clear_cache()
strategy = MomentumDaily(india_config)
engine = BacktestEngine(strategy, india_config)
result_india = engine.run(india_config.SYMBOLS, fetch_india, clean_india)

india_wf = walkforward_from_trades(result_india["trades"])
print("\n  WALK-FORWARD: INDIA")
print(f"  {'Year':6s} | {'Trades':>6s} | {'PF':>6s} | {'WR%':>5s} | {'P&L':>10s}")
print(f"  {'-' * 42}")
for r in india_wf:
    pf_str = f"{r['pf']:.2f}" if r['pf'] != float("inf") else "inf"
    print(f"  {r['year']}   | {r['trades']:6d} | {pf_str:>6s} | {r['wr']:5.1f} | INR{r['pnl']:>8,.0f}")

india_above_1 = sum(1 for r in india_wf if r["pf"] > 1.0)
print(f"  Consistent > 1.0 in {india_above_1} of {len(india_wf)} years? {'YES' if india_above_1 >= 2 else 'NO'}")


# ── USA ──
from markets.usa import config as usa_config
from markets.usa.data.fetcher import fetch_ohlcv as fetch_usa
from markets.usa.data.preprocessor import clean_ohlcv as clean_usa

regime_filter.clear_cache()
strategy = MomentumDaily(usa_config)
engine = BacktestEngine(strategy, usa_config)
result_usa = engine.run(usa_config.SYMBOLS, fetch_usa, clean_usa)

usa_wf = walkforward_from_trades(result_usa["trades"])
print("\n  WALK-FORWARD: USA")
print(f"  {'Year':6s} | {'Trades':>6s} | {'PF':>6s} | {'WR%':>5s} | {'P&L':>10s}")
print(f"  {'-' * 42}")
for r in usa_wf:
    pf_str = f"{r['pf']:.2f}" if r['pf'] != float("inf") else "inf"
    print(f"  {r['year']}   | {r['trades']:6d} | {pf_str:>6s} | {r['wr']:5.1f} | ${r['pnl']:>9,.0f}")

usa_above_1 = sum(1 for r in usa_wf if r["pf"] > 1.0)
print(f"  Consistent > 1.0 in {usa_above_1} of {len(usa_wf)} years? {'YES' if usa_above_1 >= 2 else 'NO'}")
