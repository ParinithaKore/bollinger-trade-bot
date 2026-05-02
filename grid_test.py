"""Step 10.1 — Parameter grid test on India market (81 combinations)."""

import sys
import types

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(level=logging.WARNING)

import itertools
import pandas as pd
import numpy as np

from core import settings
from core.strategies.divergence_rev import DivergenceRev
from core.backtesting.engine import BacktestEngine
from core.backtesting.metrics import calculate_metrics
from core.filters import regime_filter
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india


# ── Pre-fetch data once ──────────────────────────────────────
# We'll run the engine many times — avoid re-fetching data.
# Monkey-patch to cache fetched data.
print("Pre-fetching India data...")
_data_cache = {}

_orig_fetch = fetch_india
def cached_fetch(*args, **kwargs):
    key = (args[0], args[1])  # symbol, strategy_name
    if key not in _data_cache:
        _data_cache[key] = _orig_fetch(*args, **kwargs)
    return _data_cache[key].copy()

# Warm the cache
for sym in india_config.SYMBOLS:
    cached_fetch(sym, "divergence_rev", settings.BACKTEST_START,
                 settings.BACKTEST_END, india_config)
print(f"  Cached {len(_data_cache)} symbol datasets.\n")


# ── Grid definition ──────────────────────────────────────────
trail_values = [1.5, 2.0, 2.5]
stop_values = [1.5, 2.0, 2.5]
be_values = [1.0, 1.5, 2.0]
target_values = [2.5, 3.5, 4.5]

combos = list(itertools.product(trail_values, stop_values, be_values, target_values))
print(f"Total combinations: {len(combos)}")
print("Running grid test...\n")

results = []

for i, (trail, stop, be, target) in enumerate(combos):
    # Set params
    settings.ATR_TRAIL_MULTIPLIER = trail
    settings.ATR_STOP_MULTIPLIER = stop
    settings.BREAKEVEN_TRIGGER_MULT = be
    settings.ATR_TARGET_MULTIPLIER = target

    # Clear regime cache
    regime_filter.clear_cache()

    # Run backtest
    strategy = DivergenceRev(india_config)
    engine = BacktestEngine(strategy, india_config)
    result = engine.run(india_config.SYMBOLS, cached_fetch, clean_india)

    trades = result["trades"]
    total = len(trades)

    if total == 0:
        results.append({
            "trail": trail, "stop": stop, "be": be, "target": target,
            "pf": 0.0, "win_rate": 0.0, "sharpe": 0.0,
            "trades": 0, "accuracy": 0.0, "pnl": 0.0,
        })
        continue

    # Calculate metrics
    metrics = calculate_metrics(result, india_config)

    # Direction accuracy
    correct = sum(
        1 for t in trades
        if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
        or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
    )
    accuracy = correct / total * 100

    pf = metrics["performance"]["profit_factor"]
    wr = metrics["performance"]["win_rate"] * 100
    sharpe = metrics["risk"]["sharpe_ratio"]
    pnl = metrics["performance"]["total_pnl"]

    results.append({
        "trail": trail, "stop": stop, "be": be, "target": target,
        "pf": pf, "win_rate": wr, "sharpe": sharpe,
        "trades": total, "accuracy": accuracy, "pnl": pnl,
    })

    # Progress
    if (i + 1) % 10 == 0 or i == 0:
        print(f"  [{i+1:3d}/{len(combos)}] trail={trail} stop={stop} be={be} "
              f"target={target} -> PF={pf:.4f} WR={wr:.1f}% trades={total}")


# ── Results ──────────────────────────────────────────────────
print("\n" + "=" * 80)
print("GRID TEST RESULTS")
print("=" * 80)

# Sort by PF descending
ranked = sorted(results, key=lambda r: r["pf"], reverse=True)

print(f"\n  Top 10 by Profit Factor:")
print(f"  {'#':>3s} | {'Trail':>5s} | {'Stop':>5s} | {'BE':>5s} | {'TP':>5s} | "
      f"{'PF':>8s} | {'WR%':>6s} | {'Sharpe':>7s} | {'Trades':>6s} | {'DirAcc':>6s} | {'P&L':>10s}")
print(f"  {'-' * 85}")

for rank, r in enumerate(ranked[:10], 1):
    print(f"  {rank:3d} | {r['trail']:5.1f} | {r['stop']:5.1f} | {r['be']:5.1f} | {r['target']:5.1f} | "
          f"{r['pf']:8.4f} | {r['win_rate']:6.1f} | {r['sharpe']:7.4f} | {r['trades']:6d} | "
          f"{r['accuracy']:6.1f} | {r['pnl']:10.2f}")

best = ranked[0]
print(f"\n  Best PF: {best['pf']:.4f}")
print(f"    Settings: trail={best['trail']}, stop={best['stop']}, "
      f"be={best['be']}, target={best['target']}")
print(f"    Win Rate: {best['win_rate']:.1f}%")
print(f"    Sharpe:   {best['sharpe']:.4f}")
print(f"    Trades:   {best['trades']}")
print(f"    Dir Acc:  {best['accuracy']:.1f}%")
print(f"    P&L:      {best['pnl']:.2f}")

pf_above_1 = sum(1 for r in results if r["pf"] > 1.0)
pf_above_06 = sum(1 for r in results if r["pf"] > 0.6)
print(f"\n  Combinations with PF > 1.0: {pf_above_1}/{len(results)}")
print(f"  Combinations with PF > 0.6: {pf_above_06}/{len(results)}")

# Decision
print(f"\n  DECISION:")
if best["pf"] > 1.3:
    print(f"    Best PF ({best['pf']:.4f}) > 1.3 -> GEOMETRY FIX SUFFICIENT")
    print(f"    Path: Update settings -> rerun both markets -> Step 11")
elif best["pf"] >= 0.6:
    print(f"    Best PF ({best['pf']:.4f}) between 0.6-1.3 -> PARTIAL EDGE")
    print(f"    Path: Add ADX + EMA200 filters -> re-grid -> evaluate")
else:
    print(f"    Best PF ({best['pf']:.4f}) < 0.6 -> SIGNAL TIMING PROBLEM")
    print(f"    Path: Add structure confirmation + structure trail")

print("=" * 80)

# Save best settings for next script to use
with open("grid_best.txt", "w") as f:
    f.write(f"{best['trail']},{best['stop']},{best['be']},{best['target']},{best['pf']}")
