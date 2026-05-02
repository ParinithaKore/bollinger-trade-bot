"""Step 10 test script — all 8 tests for backtesting metrics."""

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
from core.strategies.divergence_rev import DivergenceRev
from core.backtesting.engine import BacktestEngine
from core.backtesting.metrics import calculate_metrics, calculate_symbol_metrics
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india
from markets.usa import config as usa_config
from markets.usa.data.fetcher import fetch_ohlcv as fetch_usa
from markets.usa.data.preprocessor import clean_ohlcv as clean_usa


# ── Run backtests ────────────────────────────────────────────
print("Running India backtest...")
strategy_india = DivergenceRev(india_config)
engine_india = BacktestEngine(strategy_india, india_config)
result_india = engine_india.run(india_config.SYMBOLS, fetch_india, clean_india)

print("Running USA backtest...")
strategy_usa = DivergenceRev(usa_config)
engine_usa = BacktestEngine(strategy_usa, usa_config)
result_usa = engine_usa.run(usa_config.SYMBOLS, fetch_usa, clean_usa)

# ── Calculate metrics ────────────────────────────────────────
metrics_india = calculate_metrics(result_india, india_config)
metrics_usa = calculate_metrics(result_usa, usa_config)
sym_india = calculate_symbol_metrics(result_india, india_config)
sym_usa = calculate_symbol_metrics(result_usa, usa_config)


# ============================================================
# TEST 1 — Profit Factor Calculation
# ============================================================
print()
print("=" * 65)
print("TEST 1: PROFIT FACTOR CALCULATION")
print("=" * 65)

trades = result_india["trades"]
wins = [t for t in trades if t["pnl_currency"] > 0]
losses = [t for t in trades if t["pnl_currency"] <= 0]
manual_gross_wins = sum(t["pnl_currency"] for t in wins)
manual_gross_losses = abs(sum(t["pnl_currency"] for t in losses))
manual_pf = manual_gross_wins / manual_gross_losses if manual_gross_losses > 0 else float("inf")

engine_pf = metrics_india["performance"]["profit_factor"]
pf_match = abs(engine_pf - manual_pf) < 0.001

print(f"  Manual profit factor:  {manual_pf:.4f}")
print(f"  Engine profit factor:  {engine_pf:.4f}")
print(f"  Gross wins:  {manual_gross_wins:.2f}")
print(f"  Gross losses: {manual_gross_losses:.2f}")

test1 = pf_match
print(f"  TEST 1: {'PASS' if test1 else 'FAIL'}")


# ============================================================
# TEST 2 — Win Rate Calculation
# ============================================================
print()
print("=" * 65)
print("TEST 2: WIN RATE CALCULATION")
print("=" * 65)

total_trades = len(trades)
win_count = len(wins)
manual_wr = win_count / total_trades if total_trades > 0 else 0.0
engine_wr = metrics_india["performance"]["win_rate"]

wr_match = abs(engine_wr - manual_wr) < 0.001

print(f"  Total trades: {total_trades}")
print(f"  Winning trades: {win_count}")
print(f"  Manual win rate: {manual_wr:.4f} ({manual_wr*100:.1f}%)")
print(f"  Engine win rate: {engine_wr:.4f} ({engine_wr*100:.1f}%)")

test2 = wr_match
print(f"  TEST 2: {'PASS' if test2 else 'FAIL'}")


# ============================================================
# TEST 3 — Sharpe Ratio Calculation
# ============================================================
print()
print("=" * 65)
print("TEST 3: SHARPE RATIO CALCULATION")
print("=" * 65)

import numpy as np

eq = result_india["equity_curve"]
sharpe = metrics_india["risk"]["sharpe_ratio"]

# Manual verification
values = [e[1] for e in eq]
returns = []
for i in range(1, len(values)):
    if values[i - 1] > 0:
        returns.append((values[i] - values[i - 1]) / values[i - 1])

if len(returns) >= 2:
    mean_r = np.mean(returns)
    std_r = np.std(returns, ddof=1)
    rf_daily = settings.RISK_FREE_RATE / settings.ANNUALIZATION_FACTOR
    manual_sharpe = (mean_r - rf_daily) / std_r * np.sqrt(settings.ANNUALIZATION_FACTOR) if std_r > 0 else 0.0
else:
    manual_sharpe = 0.0

sharpe_match = abs(sharpe - manual_sharpe) < 0.01

print(f"  Equity curve points: {len(eq)}")
print(f"  Daily returns: {len(returns)}")
print(f"  Manual Sharpe: {manual_sharpe:.4f}")
print(f"  Engine Sharpe: {sharpe:.4f}")

# Sanity: Sharpe is a real number (not NaN/inf)
sharpe_finite = np.isfinite(sharpe)

test3 = sharpe_match and sharpe_finite
print(f"  Sharpe is finite: {'PASS' if sharpe_finite else 'FAIL'}")
print(f"  TEST 3: {'PASS' if test3 else 'FAIL'}")


# ============================================================
# TEST 4 — Monthly Breakdown
# ============================================================
print()
print("=" * 65)
print("TEST 4: MONTHLY BREAKDOWN")
print("=" * 65)

monthly = metrics_india["monthly"]
months = monthly["months"]

# All 36 months should be initialized (2023-01 to 2025-12)
start = pd.Timestamp(settings.BACKTEST_START)
end = pd.Timestamp(settings.BACKTEST_END)
expected_months = 0
current = start.replace(day=1)
while current < end:
    expected_months += 1
    current += pd.DateOffset(months=1)

has_all_months = len(months) == expected_months

# Sum of monthly P&L should match total P&L
monthly_sum = sum(months.values())
total_pnl = metrics_india["performance"]["total_pnl"]
sum_match = abs(monthly_sum - total_pnl) < 0.01

# Green + red + flat should equal total months
count_match = (monthly["green_count"] + monthly["red_count"] + monthly["flat_count"]) == len(months)

print(f"  Expected months: {expected_months}")
print(f"  Actual months:   {len(months)}")
print(f"  Monthly P&L sum: {monthly_sum:.2f}")
print(f"  Total P&L:       {total_pnl:.2f}")
print(f"  Green: {monthly['green_count']} | Red: {monthly['red_count']} | Flat: {monthly['flat_count']}")

test4 = has_all_months and sum_match and count_match
print(f"  All months present: {'PASS' if has_all_months else 'FAIL'}")
print(f"  Sum matches total:  {'PASS' if sum_match else 'FAIL'}")
print(f"  Counts add up:      {'PASS' if count_match else 'FAIL'}")
print(f"  TEST 4: {'PASS' if test4 else 'FAIL'}")


# ============================================================
# TEST 5 — Drawdown Calculation
# ============================================================
print()
print("=" * 65)
print("TEST 5: DRAWDOWN CALCULATION")
print("=" * 65)

dd_pct = metrics_india["risk"]["max_drawdown_pct"]
dd_dur = metrics_india["risk"]["max_drawdown_duration"]
dd_start = metrics_india["risk"]["drawdown_start"]
dd_end = metrics_india["risk"]["drawdown_end"]

# Drawdown must be >= 0 and <= 1
dd_range_ok = 0.0 <= dd_pct <= 1.0
# Duration must be >= 0
dd_dur_ok = dd_dur >= 0
# If there are trades with losses, drawdown should be > 0
has_losses = any(t["pnl_currency"] < 0 for t in trades)
dd_nonzero = dd_pct > 0 if has_losses else True

print(f"  Max drawdown: {dd_pct*100:.2f}%")
print(f"  Duration: {dd_dur} days")
print(f"  Start: {dd_start}")
print(f"  End: {dd_end}")

test5 = dd_range_ok and dd_dur_ok and dd_nonzero
print(f"  Range [0, 1]: {'PASS' if dd_range_ok else 'FAIL'}")
print(f"  Duration >= 0: {'PASS' if dd_dur_ok else 'FAIL'}")
print(f"  Non-zero (losses exist): {'PASS' if dd_nonzero else 'FAIL'}")
print(f"  TEST 5: {'PASS' if test5 else 'FAIL'}")


# ============================================================
# TEST 6 — Edge Cases (Empty Trades)
# ============================================================
print()
print("=" * 65)
print("TEST 6: EDGE CASES (EMPTY TRADES)")
print("=" * 65)

empty_result = {
    "trades": [],
    "equity_curve": [],
    "errors": [],
    "daily_loss_halts": [],
    "max_concurrent_positions": 0,
    "total_costs": 0.0,
    "gross_pnl": 0.0,
    "net_pnl": 0.0,
    "final_capital": india_config.INITIAL_CAPITAL,
}

empty_metrics = calculate_metrics(empty_result, india_config)

e_wr = empty_metrics["performance"]["win_rate"] == 0.0
e_pf = empty_metrics["performance"]["profit_factor"] == float("inf")
e_dd = empty_metrics["risk"]["max_drawdown_pct"] == 0.0
e_sh = empty_metrics["risk"]["sharpe_ratio"] == 0.0
e_tt = empty_metrics["trade_stats"]["total_trades"] == 0

print(f"  Win rate = 0:       {'PASS' if e_wr else 'FAIL'}")
print(f"  Profit factor = inf: {'PASS' if e_pf else 'FAIL'}")
print(f"  Drawdown = 0:       {'PASS' if e_dd else 'FAIL'}")
print(f"  Sharpe = 0:         {'PASS' if e_sh else 'FAIL'}")
print(f"  Total trades = 0:   {'PASS' if e_tt else 'FAIL'}")

test6 = e_wr and e_pf and e_dd and e_sh and e_tt
print(f"  TEST 6: {'PASS' if test6 else 'FAIL'}")


# ============================================================
# TEST 7 — Per-Symbol Metrics
# ============================================================
print()
print("=" * 65)
print("TEST 7: PER-SYMBOL METRICS")
print("=" * 65)

# Every symbol in result should have metrics
sym_trades = set(t["symbol"] for t in result_india["trades"])
sym_keys = set(sym_india.keys())
all_symbols_present = sym_trades == sym_keys

# Sum of per-symbol trades should equal total
sym_trade_sum = sum(s["trades"] for s in sym_india.values())
sum_trades_match = sym_trade_sum == len(result_india["trades"])

# Sum of per-symbol P&L should match total
sym_pnl_sum = sum(s["pnl"] for s in sym_india.values())
pnl_match = abs(sym_pnl_sum - metrics_india["performance"]["total_pnl"]) < 0.01

print(f"  Symbols with trades: {sym_trades}")
print(f"  Symbols in metrics: {sym_keys}")
print(f"  Trade count sum: {sym_trade_sum} vs total: {len(result_india['trades'])}")
print(f"  P&L sum: {sym_pnl_sum:.2f} vs total: {metrics_india['performance']['total_pnl']:.2f}")

for sym, sm in sym_india.items():
    print(f"    {sym:15s} | trades={sm['trades']:3d} | wins={sm['wins']:3d} | "
          f"pnl={sm['pnl']:10.2f} | wr={sm['win_rate']*100:.1f}%")

test7 = all_symbols_present and sum_trades_match and pnl_match
print(f"  All symbols present: {'PASS' if all_symbols_present else 'FAIL'}")
print(f"  Trade sum matches:   {'PASS' if sum_trades_match else 'FAIL'}")
print(f"  P&L sum matches:     {'PASS' if pnl_match else 'FAIL'}")
print(f"  TEST 7: {'PASS' if test7 else 'FAIL'}")


# ============================================================
# TEST 8 — Threshold Checks
# ============================================================
print()
print("=" * 65)
print("TEST 8: THRESHOLD CHECKS")
print("=" * 65)

thresholds = metrics_india["thresholds"]

# Verify all expected thresholds exist
expected_keys = {"win_rate", "profit_factor", "max_drawdown", "sharpe_ratio", "total_trades"}
keys_present = set(thresholds.keys()) == expected_keys

# Verify each threshold has value, threshold, passed keys
structure_ok = True
for name, check in thresholds.items():
    if not all(k in check for k in ("value", "threshold", "passed")):
        structure_ok = False
    status = "PASS" if check["passed"] else "FAIL"
    print(f"  {name:20s}: value={check['value']:.4f}  threshold={check['threshold']:.4f}  -> {status}")

test8 = keys_present and structure_ok
print(f"  All threshold keys present: {'PASS' if keys_present else 'FAIL'}")
print(f"  Structure valid:            {'PASS' if structure_ok else 'FAIL'}")
print(f"  TEST 8: {'PASS' if test8 else 'FAIL'}")


# ============================================================
# FORMATTED OUTPUT — INDIA
# ============================================================
print()
print("=" * 65)
print("INDIA BACKTEST METRICS")
print("=" * 65)

p = metrics_india["performance"]
r = metrics_india["risk"]
ts = metrics_india["trade_stats"]
eb = metrics_india["exit_breakdown"]
mo = metrics_india["monthly"]

print(f"\n  -- Performance " + "-" * 38)
print(f"  Total P&L:         {p['total_pnl']:>12.2f} ({p['total_pnl_pct']*100:>+.2f}%)")
print(f"  Win Rate:          {p['win_rate']*100:>12.1f}%")
print(f"  Profit Factor:     {p['profit_factor']:>12.4f}")
print(f"  Avg Win:           {p['avg_win']:>12.2f}")
print(f"  Avg Loss:          {p['avg_loss']:>12.2f}")
print(f"  Avg R:R Realized:  {p['avg_rr_realized']:>12.4f}")
print(f"  Total Costs:       {p['total_costs']:>12.2f}")

print(f"\n  -- Risk " + "-" * 46)
print(f"  Max Drawdown:      {r['max_drawdown_pct']*100:>12.2f}%")
print(f"  DD Duration:       {r['max_drawdown_duration']:>12d} days")
print(f"  Sharpe Ratio:      {r['sharpe_ratio']:>12.4f}")
print(f"  Sortino Ratio:     {r['sortino_ratio']:>12.4f}")

print(f"\n  -- Trade Stats " + "-" * 38)
print(f"  Total Trades:      {ts['total_trades']:>12d}")
print(f"  Long Trades:       {ts['long_trades']:>12d}")
print(f"  Short Trades:      {ts['short_trades']:>12d}")
print(f"  Avg Hold (days):   {ts['avg_hold_days']:>12.1f}")
print(f"  Best Trade:        {ts['best_trade']:>12.2f}")
print(f"  Worst Trade:       {ts['worst_trade']:>12.2f}")
print(f"  Consec Wins:       {ts['consecutive_wins']:>12d}")
print(f"  Consec Losses:     {ts['consecutive_losses']:>12d}")

print(f"\n  -- Exit Breakdown " + "-" * 35)
for reason, data in eb.items():
    print(f"  {reason:20s}: {data['count']:>4d} ({data['pct']:>5.1f}%)")

print(f"\n  -- Monthly P&L " + "-" * 38)
for month, pnl in mo["months"].items():
    bar = "+" if pnl > 0 else "-" if pnl < 0 else " "
    print(f"  {month}: {pnl:>10.2f} {bar}")
print(f"  Green: {mo['green_count']} | Red: {mo['red_count']} | Flat: {mo['flat_count']}")


# ============================================================
# FORMATTED OUTPUT — USA
# ============================================================
print()
print("=" * 65)
print("USA BACKTEST METRICS")
print("=" * 65)

p2 = metrics_usa["performance"]
r2 = metrics_usa["risk"]
ts2 = metrics_usa["trade_stats"]
eb2 = metrics_usa["exit_breakdown"]
mo2 = metrics_usa["monthly"]

print(f"\n  -- Performance " + "-" * 38)
print(f"  Total P&L:         {p2['total_pnl']:>12.2f} ({p2['total_pnl_pct']*100:>+.2f}%)")
print(f"  Win Rate:          {p2['win_rate']*100:>12.1f}%")
print(f"  Profit Factor:     {p2['profit_factor']:>12.4f}")
print(f"  Avg Win:           {p2['avg_win']:>12.2f}")
print(f"  Avg Loss:          {p2['avg_loss']:>12.2f}")
print(f"  Avg R:R Realized:  {p2['avg_rr_realized']:>12.4f}")
print(f"  Total Costs:       {p2['total_costs']:>12.2f}")

print(f"\n  -- Risk " + "-" * 46)
print(f"  Max Drawdown:      {r2['max_drawdown_pct']*100:>12.2f}%")
print(f"  DD Duration:       {r2['max_drawdown_duration']:>12d} days")
print(f"  Sharpe Ratio:      {r2['sharpe_ratio']:>12.4f}")
print(f"  Sortino Ratio:     {r2['sortino_ratio']:>12.4f}")

print(f"\n  -- Trade Stats " + "-" * 38)
print(f"  Total Trades:      {ts2['total_trades']:>12d}")
print(f"  Long Trades:       {ts2['long_trades']:>12d}")
print(f"  Short Trades:      {ts2['short_trades']:>12d}")
print(f"  Avg Hold (days):   {ts2['avg_hold_days']:>12.1f}")
print(f"  Best Trade:        {ts2['best_trade']:>12.2f}")
print(f"  Worst Trade:       {ts2['worst_trade']:>12.2f}")
print(f"  Consec Wins:       {ts2['consecutive_wins']:>12d}")
print(f"  Consec Losses:     {ts2['consecutive_losses']:>12d}")

print(f"\n  -- Exit Breakdown " + "-" * 35)
for reason, data in eb2.items():
    print(f"  {reason:20s}: {data['count']:>4d} ({data['pct']:>5.1f}%)")

print(f"\n  -- Monthly P&L " + "-" * 38)
for month, pnl in mo2["months"].items():
    bar = "+" if pnl > 0 else "-" if pnl < 0 else " "
    print(f"  {month}: {pnl:>10.2f} {bar}")
print(f"  Green: {mo2['green_count']} | Red: {mo2['red_count']} | Flat: {mo2['flat_count']}")


# ============================================================
# PER-SYMBOL TABLES
# ============================================================
print()
print("=" * 65)
print("PER-SYMBOL METRICS — INDIA")
print("=" * 65)
print(f"  {'Symbol':15s} | {'Trades':>6s} | {'Wins':>4s} | {'WR%':>5s} | {'PF':>8s} | {'P&L':>10s} | {'AvgHold':>7s}")
print(f"  {'-' * 68}")
for sym, sm in sym_india.items():
    pf_str = f"{sm['profit_factor']:.2f}" if sm['profit_factor'] != float("inf") else "inf"
    print(f"  {sym:15s} | {sm['trades']:6d} | {sm['wins']:4d} | {sm['win_rate']*100:5.1f} | {pf_str:>8s} | {sm['pnl']:10.2f} | {sm['avg_hold_days']:7.1f}")

print()
print("=" * 65)
print("PER-SYMBOL METRICS — USA")
print("=" * 65)
print(f"  {'Symbol':15s} | {'Trades':>6s} | {'Wins':>4s} | {'WR%':>5s} | {'PF':>8s} | {'P&L':>10s} | {'AvgHold':>7s}")
print(f"  {'-' * 68}")
for sym, sm in sym_usa.items():
    pf_str = f"{sm['profit_factor']:.2f}" if sm['profit_factor'] != float("inf") else "inf"
    print(f"  {sym:15s} | {sm['trades']:6d} | {sm['wins']:4d} | {sm['win_rate']*100:5.1f} | {pf_str:>8s} | {sm['pnl']:10.2f} | {sm['avg_hold_days']:7.1f}")

# Green stocks check
india_green = sum(1 for s in sym_india.values() if s["pnl"] > 0)
usa_green = sum(1 for s in sym_usa.values() if s["pnl"] > 0)
india_green_pct = india_green / len(sym_india) if sym_india else 0
usa_green_pct = usa_green / len(sym_usa) if sym_usa else 0
print(f"\n  India green stocks: {india_green}/{len(sym_india)} ({india_green_pct*100:.0f}%)")
print(f"  USA green stocks:   {usa_green}/{len(sym_usa)} ({usa_green_pct*100:.0f}%)")


# ============================================================
# FINAL SUMMARY
# ============================================================
print()
print("=" * 65)
print("STEP 10 TEST RESULTS")
print("=" * 65)

results = {
    "TEST 1 (Profit factor)": test1,
    "TEST 2 (Win rate)": test2,
    "TEST 3 (Sharpe ratio)": test3,
    "TEST 4 (Monthly breakdown)": test4,
    "TEST 5 (Drawdown)": test5,
    "TEST 6 (Edge cases)": test6,
    "TEST 7 (Per-symbol)": test7,
    "TEST 8 (Thresholds)": test8,
}

all_pass = True
for name, result in results.items():
    status = "PASS" if result else "FAIL"
    if not result:
        all_pass = False
    print(f"  {name}: {status}")

print(f"\n  OVERALL: {'ALL PASS' if all_pass else 'SOME FAILED'}")
print("=" * 65)
