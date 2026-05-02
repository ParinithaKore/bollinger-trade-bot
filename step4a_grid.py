"""Step 4A Grid Search — find optimal ATR multipliers for India 15-min."""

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
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india

# ── Fix period ────────────────────────────────────────────
end_date = datetime.now().strftime("%Y-%m-%d")
start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
settings.BACKTEST_START = start_date
settings.BACKTEST_END = end_date

# ── Grid parameters ──────────────────────────────────────
ATR_TRAIL_VALUES  = [1.5, 2.0, 2.5]
ATR_STOP_VALUES   = [1.5, 2.0, 2.5]
ATR_TARGET_VALUES = [2.0, 2.5, 3.0]
BREAKEVEN_VALUES  = [0.5, 1.0, 1.5]

total_combos = (
    len(ATR_TRAIL_VALUES) * len(ATR_STOP_VALUES)
    * len(ATR_TARGET_VALUES) * len(BREAKEVEN_VALUES)
)

print(f"\nGrid search: {total_combos} combinations")
print(f"Period: {start_date} to {end_date}")
print(f"Symbols: {india_config.SYMBOLS}")
print()

results = []
done = 0

for trail in ATR_TRAIL_VALUES:
    for stop in ATR_STOP_VALUES:
        for target in ATR_TARGET_VALUES:
            for be in BREAKEVEN_VALUES:
                done += 1
                # Skip nonsensical combos
                if target <= stop:
                    continue
                if be >= target:
                    continue

                settings.ATR_TRAIL_MULTIPLIER = trail
                settings.ATR_STOP_MULTIPLIER = stop
                settings.ATR_TARGET_MULTIPLIER = target
                settings.BREAKEVEN_TRIGGER_MULT = be

                regime_filter.clear_cache()
                strategy = DivergenceRev(india_config)
                engine = BacktestEngine(strategy, india_config)
                result = engine.run(india_config.SYMBOLS, fetch_india, clean_india)

                trades = result["trades"]
                n = len(trades)
                if n < 10:
                    continue

                metrics = calculate_metrics(result, india_config)
                p = metrics["performance"]
                r = metrics["risk"]

                results.append({
                    "trail": trail,
                    "stop": stop,
                    "target": target,
                    "be": be,
                    "trades": n,
                    "win_rate": p["win_rate"],
                    "pf": p["profit_factor"],
                    "pnl": p["total_pnl"],
                    "sharpe": r["sharpe_ratio"],
                    "max_dd": r["max_drawdown_pct"],
                })

                if done % 10 == 0:
                    print(f"  ... {done}/{total_combos} tested", flush=True)

# ── Sort by profit factor and print top 10 ────────────────
results.sort(key=lambda x: x["pf"], reverse=True)

print(f"\n{'='*85}")
print(f"  TOP 10 BY PROFIT FACTOR  ({len(results)} valid combos from {total_combos} total)")
print(f"{'='*85}")
print(f"  {'Trail':>5s} {'Stop':>5s} {'Target':>6s} {'BE':>4s} | {'Trades':>6s} {'WR%':>6s} {'PF':>7s} {'Sharpe':>7s} {'MaxDD%':>7s} | {'P&L':>12s}")
print(f"  {'-'*80}")

for i, r in enumerate(results[:10]):
    print(
        f"  {r['trail']:5.1f} {r['stop']:5.1f} {r['target']:6.1f} {r['be']:4.1f} |"
        f" {r['trades']:6d} {r['win_rate']*100:6.1f} {r['pf']:7.4f} {r['sharpe']:7.4f} {r['max_dd']*100:7.2f} |"
        f" INR{r['pnl']:>10,.2f}"
    )

print(f"{'='*85}")

# Also print bottom 3 for contrast
if len(results) > 3:
    print(f"\n  BOTTOM 3 (worst)")
    print(f"  {'-'*80}")
    for r in results[-3:]:
        print(
            f"  {r['trail']:5.1f} {r['stop']:5.1f} {r['target']:6.1f} {r['be']:4.1f} |"
            f" {r['trades']:6d} {r['win_rate']*100:6.1f} {r['pf']:7.4f} {r['sharpe']:7.4f} {r['max_dd']*100:7.2f} |"
            f" INR{r['pnl']:>10,.2f}"
        )
