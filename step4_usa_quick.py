"""Quick USA 15-min test — inverted divergence_rev on META + AMZN."""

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

from datetime import datetime, timedelta
from core import settings
from core.strategies.divergence_rev import DivergenceRev
from core.backtesting.engine import BacktestEngine
from core.backtesting.metrics import calculate_metrics
from core.filters import regime_filter
from markets.usa import config as usa_config
from markets.usa.data.fetcher import fetch_ohlcv as fetch_usa
from markets.usa.data.preprocessor import clean_ohlcv as clean_usa

# ── 6-month period ────────────────────────────────────────
end_date = datetime.now().strftime("%Y-%m-%d")
start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
settings.BACKTEST_START = start_date
settings.BACKTEST_END = end_date

# Only META and AMZN
test_symbols = ["META", "AMZN"]

print()
print("=" * 55)
print("  USA 15-MIN TEST — INVERTED DIVERGENCE_REV")
print("=" * 55)
print(f"  Symbols:  {test_symbols}")
print(f"  Period:   {start_date} to {end_date}")
print(f"  ATR: stop={settings.ATR_STOP_MULTIPLIER} trail={settings.ATR_TRAIL_MULTIPLIER} "
      f"tp={settings.ATR_TARGET_MULTIPLIER} be={settings.BREAKEVEN_TRIGGER_MULT}")
print("=" * 55)

regime_filter.clear_cache()
strategy = DivergenceRev(usa_config)
engine = BacktestEngine(strategy, usa_config)
result = engine.run(test_symbols, fetch_usa, clean_usa)

trades = result["trades"]
n = len(trades)

if n == 0:
    print("\n  NO TRADES GENERATED.")
    print(f"  Errors: {result['errors']}")
    sys.exit(0)

metrics = calculate_metrics(result, usa_config)
p = metrics["performance"]

from core.backtesting.metrics import calculate_atr_reach_rate

atr_reach = calculate_atr_reach_rate(trades)

correct = sum(
    1 for t in trades
    if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
    or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
)
dir_acc = correct / n * 100

print()
print(f"  Trades        : {n}")
print(f"  Direction Acc : {dir_acc:.1f}%")
print(f"  +1 ATR        : {atr_reach.get('reached_1_atr_pct', 0)}%")
print(f"  Win Rate      : {p['win_rate']*100:.1f}%")
print(f"  Profit Factor : {p['profit_factor']:.4f}")
print(f"  Net P&L       : ${p['total_pnl']:,.2f}")
print()

if p["profit_factor"] > 1.0:
    print("  >>> PF > 1.0 — CONTINUE WITH USA")
elif p["profit_factor"] < 0.5:
    print("  >>> PF < 0.5 — STOP 15-MIN, REVERT TO DAILY")
else:
    print("  >>> MARGINAL (0.5 < PF < 1.0)")
print()
