"""Deep diagnostic on India backtest trades."""

import sys
import types

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(level=logging.WARNING)

import pandas as pd
from collections import defaultdict

from core import settings
from core.strategies.divergence_rev import DivergenceRev
from core.backtesting.engine import BacktestEngine
from core.filters import regime_filter
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india

# Run backtest
strategy = DivergenceRev(india_config)
engine = BacktestEngine(strategy, india_config)
result = engine.run(india_config.SYMBOLS, fetch_india, clean_india)
trades = result["trades"]

print("=" * 70)
print("DIAGNOSTIC 1 -- Exit Reason Breakdown")
print("=" * 70)

by_reason = defaultdict(list)
for t in trades:
    by_reason[t["exit_reason"]].append(t)

all_reasons = ["trailing_stop", "stop_loss", "take_profit", "time_stop",
               "rsi_exit", "end_of_backtest", "breakeven"]
for reason in all_reasons:
    group = by_reason.get(reason, [])
    count = len(group)
    avg_pnl = sum(t["pnl_currency"] for t in group) / count if count else 0
    avg_gross = sum(t["gross_pnl"] for t in group) / count if count else 0
    print(f"  {reason:20s}: count={count:3d}  avg_net={avg_pnl:>8.2f}  avg_gross={avg_gross:>8.2f}")


print()
print("=" * 70)
print("DIAGNOSTIC 2 -- Win/Loss Size Comparison")
print("=" * 70)

wins = [t for t in trades if t["pnl_currency"] > 0]
losses = [t for t in trades if t["pnl_currency"] <= 0]

avg_win = sum(t["pnl_currency"] for t in wins) / len(wins) if wins else 0
avg_loss = abs(sum(t["pnl_currency"] for t in losses) / len(losses)) if losses else 0
ratio = avg_win / avg_loss if avg_loss > 0 else float("inf")

print(f"  Winning trades:  {len(wins)}")
print(f"  Losing trades:   {len(losses)}")
print(f"  Avg win P&L:     {avg_win:>10.2f}")
print(f"  Avg loss P&L:    {-avg_loss:>10.2f}")
print(f"  Ratio (W/L):     {ratio:>10.4f}")
print()

# Cost impact analysis
print("  -- Cost Impact Analysis --")
cost_only_losers = 0
for t in trades:
    if t["gross_pnl"] > 0 and t["pnl_currency"] <= 0:
        cost_only_losers += 1
        print(f"    {t['symbol']:15s} gross={t['gross_pnl']:>8.2f} cost={t['cost']:>8.2f} net={t['pnl_currency']:>8.2f}")

print(f"  Trades profitable before costs but losing after: {cost_only_losers}/{len(trades)}")

# Zero-cost profit factor
gross_wins_nocost = sum(t["gross_pnl"] for t in trades if t["gross_pnl"] > 0)
gross_losses_nocost = abs(sum(t["gross_pnl"] for t in trades if t["gross_pnl"] <= 0))
pf_nocost = gross_wins_nocost / gross_losses_nocost if gross_losses_nocost > 0 else float("inf")
pf_withcost = sum(t["pnl_currency"] for t in wins) / abs(sum(t["pnl_currency"] for t in losses)) if losses else float("inf")
print(f"  Profit factor WITH costs:    {pf_withcost:.4f}")
print(f"  Profit factor WITHOUT costs: {pf_nocost:.4f}")
print(f"  Total costs paid:            {result['total_costs']:.2f}")
avg_cost_per_trade = result['total_costs'] / len(trades) if trades else 0
print(f"  Avg cost per trade:          {avg_cost_per_trade:.2f}")


print()
print("=" * 70)
print("DIAGNOSTIC 3 -- Signal Timing (Regime at Entry)")
print("=" * 70)

regime_series = regime_filter.get_regime_series(india_config)
bull_entries = 0
bear_entries = 0

for t in trades:
    entry_date = pd.Timestamp(t["entry_date"])
    regime = regime_filter.get_regime(india_config, date=entry_date)
    if regime == "bull":
        bull_entries += 1
    else:
        bear_entries += 1

print(f"  Entries during BULL regime: {bull_entries}")
print(f"  Entries during BEAR regime: {bear_entries}")
print()

# Per-trade regime detail
print(f"  {'Date':12s} | {'Symbol':15s} | {'Dir':5s} | {'Regime':5s} | {'P&L':>10s} | {'Exit Reason'}")
print(f"  {'-' * 75}")
for t in trades:
    entry_date = pd.Timestamp(t["entry_date"])
    regime = regime_filter.get_regime(india_config, date=entry_date)
    d_str = entry_date.strftime("%Y-%m-%d")
    print(f"  {d_str:12s} | {t['symbol']:15s} | {t['direction']:5s} | {regime:5s} | {t['pnl_currency']:>10.2f} | {t['exit_reason']}")


print()
print("=" * 70)
print("DIAGNOSTIC 4 -- Trade Duration (Winners vs Losers)")
print("=" * 70)

win_holds = []
loss_holds = []
for t in trades:
    entry = pd.Timestamp(t["entry_date"])
    exit_ = pd.Timestamp(t["exit_date"])
    days = (exit_ - entry).days
    if t["pnl_currency"] > 0:
        win_holds.append(days)
    else:
        loss_holds.append(days)

avg_win_hold = sum(win_holds) / len(win_holds) if win_holds else 0
avg_loss_hold = sum(loss_holds) / len(loss_holds) if loss_holds else 0

print(f"  Avg hold (winners): {avg_win_hold:.1f} days  (n={len(win_holds)})")
print(f"  Avg hold (losers):  {avg_loss_hold:.1f} days  (n={len(loss_holds)})")
print(f"  Candles held distribution:")

candle_dist = defaultdict(int)
for t in trades:
    candle_dist[t["candles_held"]] += 1
for c in sorted(candle_dist.keys()):
    print(f"    {c} candles: {candle_dist[c]} trades")


print()
print("=" * 70)
print("DIAGNOSTIC 5 -- Monthly P&L Pattern")
print("=" * 70)

monthly = defaultdict(float)
monthly_count = defaultdict(int)
for t in trades:
    key = pd.Timestamp(t["exit_date"]).strftime("%Y-%m")
    monthly[key] += t["pnl_currency"]
    monthly_count[key] += 1

start = pd.Timestamp(settings.BACKTEST_START)
end = pd.Timestamp(settings.BACKTEST_END)
current = start.replace(day=1)
losing_streak = 0
max_losing_streak = 0

while current < end:
    key = current.strftime("%Y-%m")
    pnl = monthly.get(key, 0.0)
    count = monthly_count.get(key, 0)
    bar = "+" * int(pnl / 100) if pnl > 0 else "-" * int(abs(pnl) / 100) if pnl < 0 else ""
    print(f"  {key}: {pnl:>10.2f} ({count:2d} trades) {bar}")
    if pnl < 0:
        losing_streak += 1
        max_losing_streak = max(max_losing_streak, losing_streak)
    elif pnl > 0:
        losing_streak = 0
    current += pd.DateOffset(months=1)

print(f"\n  Max consecutive losing months: {max_losing_streak}")


print()
print("=" * 70)
print("DIAGNOSTIC 6 -- 5 Worst Trades (Full Detail)")
print("=" * 70)

sorted_trades = sorted(trades, key=lambda t: t["pnl_currency"])
for i, t in enumerate(sorted_trades[:5], 1):
    entry_d = pd.Timestamp(t["entry_date"]).strftime("%Y-%m-%d")
    exit_d = pd.Timestamp(t["exit_date"]).strftime("%Y-%m-%d")
    print(f"\n  WORST #{i}:")
    print(f"    Symbol:      {t['symbol']}")
    print(f"    Direction:   {t['direction']}")
    print(f"    Entry:       {entry_d} @ {t['entry_price']:.2f}")
    print(f"    Exit:        {exit_d} @ {t['exit_price']:.2f}")
    print(f"    Stop Loss:   {t['stop_loss']:.2f}")
    print(f"    Take Profit: {t['take_profit']:.2f}")
    print(f"    Shares:      {t['shares']}")
    print(f"    Gross P&L:   {t['gross_pnl']:.2f}")
    print(f"    Cost:        {t['cost']:.2f}")
    print(f"    Net P&L:     {t['pnl_currency']:.2f}")
    print(f"    Exit Reason: {t['exit_reason']}")
    print(f"    Candles Held:{t['candles_held']}")

    # Price move analysis
    move_pct = (t['exit_price'] - t['entry_price']) / t['entry_price'] * 100
    sl_dist = abs(t['entry_price'] - t['stop_loss']) / t['entry_price'] * 100
    tp_dist = abs(t['take_profit'] - t['entry_price']) / t['entry_price'] * 100
    print(f"    Price move:  {move_pct:>+.2f}%")
    print(f"    SL distance: {sl_dist:.2f}% from entry")
    print(f"    TP distance: {tp_dist:.2f}% from entry")


print()
print("=" * 70)
print("DIAGNOSTIC 7 -- Price Direction After Entry")
print("=" * 70)

# For each trade, check if price moved in the expected direction
# at any point during the trade (using gross_pnl as proxy)
correct_direction = 0
wrong_direction = 0
for t in trades:
    if t["direction"] == "long":
        if t["exit_price"] > t["entry_price"]:
            correct_direction += 1
        else:
            wrong_direction += 1
    else:
        if t["exit_price"] < t["entry_price"]:
            correct_direction += 1
        else:
            wrong_direction += 1

print(f"  Price moved in expected direction: {correct_direction}/{len(trades)} ({correct_direction/len(trades)*100:.1f}%)")
print(f"  Price moved AGAINST entry:         {wrong_direction}/{len(trades)} ({wrong_direction/len(trades)*100:.1f}%)")

# Gross P&L positive (before costs)
gross_positive = sum(1 for t in trades if t["gross_pnl"] > 0)
print(f"  Gross P&L positive (before costs): {gross_positive}/{len(trades)} ({gross_positive/len(trades)*100:.1f}%)")


print()
print("=" * 70)
print("SUMMARY -- Root Cause Diagnosis")
print("=" * 70)
print(f"""
  FINDINGS:
  - Exit breakdown: {len(by_reason.get('trailing_stop', []))} trailing, {len(by_reason.get('stop_loss', []))} SL, {len(by_reason.get('take_profit', []))} TP
  - Win/Loss ratio: {ratio:.4f} (avg_win={avg_win:.2f}, avg_loss={-avg_loss:.2f})
  - Cost-only losers: {cost_only_losers}/{len(trades)} trades profitable before costs
  - PF without costs: {pf_nocost:.4f} vs with costs: {pf_withcost:.4f}
  - Direction accuracy: {correct_direction}/{len(trades)} ({correct_direction/len(trades)*100:.1f}%)
  - Avg hold: winners={avg_win_hold:.1f}d, losers={avg_loss_hold:.1f}d
  - All entries in {('BULL' if bull_entries > bear_entries else 'BEAR')} regime ({bull_entries} bull, {bear_entries} bear)
""")
print("=" * 70)
