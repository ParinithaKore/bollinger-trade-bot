"""Step 4 — ORB India 5-min backtest with full diagnostics."""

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

import numpy as np
import pandas as pd

from core import settings
from core.strategies.orb import ORB
from core.backtesting.engine import BacktestEngine
from core.backtesting.metrics import (
    calculate_metrics, calculate_symbol_metrics,
    calculate_early_exit_rate, calculate_atr_reach_rate,
    calculate_avg_hold_bars, calculate_daily_halt_rate,
)
from core.filters import regime_filter
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india

from datetime import datetime, timedelta

# ── Configure for 5-min ORB ──────────────────────────────
end_date = datetime.now().strftime("%Y-%m-%d")
start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

settings.BACKTEST_START = start_date
settings.BACKTEST_END = end_date
settings.DATA_MODE = "paper"
settings.BACKTEST_TIMEFRAME = "5m"
settings.MIN_REQUIRED_ROWS = 100   # Lower threshold for 6-month intraday

print()
print("=" * 55)
print("  ORB INDIA 5-MIN BACKTEST")
print("=" * 55)
print(f"  Mode:       {settings.DATA_MODE}")
print(f"  Timeframe:  5m (via STRATEGY_TIMEFRAMES['orb'])")
print(f"  Period:     {start_date} to {end_date}")
print(f"  Symbols:    {india_config.SYMBOLS}")
print(f"  Capital:    INR {india_config.INITIAL_CAPITAL:,.0f}")
print(f"  ORB bars:   {settings.ORB_OPENING_BARS}")
print(f"  ATR: stop={settings.ATR_STOP_MULTIPLIER} trail={settings.ATR_TRAIL_MULTIPLIER} "
      f"tp={settings.ATR_TARGET_MULTIPLIER} be={settings.BREAKEVEN_TRIGGER_MULT}")
print("=" * 55)

# ── Run backtest ─────────────────────────────────────────
regime_filter.clear_cache()
strategy = ORB(india_config)
engine = BacktestEngine(strategy, india_config)
result = engine.run(india_config.SYMBOLS, fetch_india, clean_india)

trades = result["trades"]
total_trades = len(trades)

if total_trades == 0:
    print("\n  NO TRADES GENERATED.")
    print(f"  Errors: {result['errors']}")
    sys.exit(0)

# ── Calculate all metrics ────────────────────────────────
metrics = calculate_metrics(result, india_config)
sym_metrics = calculate_symbol_metrics(result, india_config)
early_exit = calculate_early_exit_rate(trades)
atr_reach = calculate_atr_reach_rate(trades)
hold_bars = calculate_avg_hold_bars(trades)

unique_sessions = len(set(
    (e[0].date() if hasattr(e[0], 'date') else e[0])
    for e in result.get("equity_curve", [])
))
halt_rate = calculate_daily_halt_rate(trades, unique_sessions)

p = metrics["performance"]
r = metrics["risk"]
eb = metrics["exit_breakdown"]

# Direction accuracy
correct = sum(
    1 for t in trades
    if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
    or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
)
dir_acc = correct / total_trades * 100

trades_per_session = total_trades / unique_sessions if unique_sessions > 0 else 0

def exit_pct(reason):
    e = eb.get(reason, {})
    return e.get("pct", 0.0)

# ── Audit 5 — Signal discrimination ─────────────────────
# For ORB, "signal strength" = breakout distance from ORB range in ATR units
sorted_by_pnl = sorted(trades, key=lambda t: t["pnl_pct"], reverse=True)
best_10 = sorted_by_pnl[:min(10, len(sorted_by_pnl))]
worst_10 = sorted_by_pnl[-min(10, len(sorted_by_pnl)):]

# Use MFE as proxy for signal strength
best_mfe = [t.get("max_favorable_excursion", 0) / t.get("atr_at_entry", 1)
            for t in best_10 if t.get("atr_at_entry", 0) > 0]
worst_mfe = [t.get("max_favorable_excursion", 0) / t.get("atr_at_entry", 1)
             for t in worst_10 if t.get("atr_at_entry", 0) > 0]

avg_best_mfe = np.mean(best_mfe) if best_mfe else 0
avg_worst_mfe = np.mean(worst_mfe) if worst_mfe else 0
mfe_diff = avg_best_mfe - avg_worst_mfe

# ── Print diagnostic output ──────────────────────────────
w = 49
print()
print("+" + "=" * w + "+")
print("|  ORB BACKTEST RESULTS" + " " * (w - 21) + "|")
print("+" + "=" * w + "+")

print("|  VOLUME" + " " * (w - 8) + "|")
line = f"  Total trades      : {total_trades}"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Trades per session: {trades_per_session:.1f}"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  DIRECTION" + " " * (w - 11) + "|")
line = f"  Direction accuracy: {dir_acc:.1f}%"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  ENTRY QUALITY" + " " * (w - 15) + "|")
atr_pct = atr_reach.get("reached_1_atr_pct", 0)
line = f"  Reached +1 ATR    : {atr_pct}%  (target: >40%)"
print(f"|{line}{' ' * (w - len(line))}|")
dead3 = early_exit.get("pct_dead_3_bars", 0)
line = f"  Died in <=3 bars  : {dead3}%  (target: <30%)"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  HOLD TIME" + " " * (w - 11) + "|")
line = f"  Avg winners       : {hold_bars['avg_hold_winners_bars']} bars"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Avg losers        : {hold_bars['avg_hold_losers_bars']} bars"
print(f"|{line}{' ' * (w - len(line))}|")
whl = "YES" if hold_bars["winners_hold_longer"] else "NO"
line = f"  Winners longer?   : {whl}"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  EXIT BREAKDOWN" + " " * (w - 16) + "|")
for reason in ["take_profit", "stop_loss", "trailing_stop", "time_stop", "rsi_exit", "force_exit", "end_of_backtest"]:
    pct = exit_pct(reason)
    if pct > 0:
        line = f"  {reason:16s}: {pct:5.1f}%"
        print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  PERFORMANCE" + " " * (w - 13) + "|")
line = f"  Profit Factor : {p['profit_factor']:.4f}  (target: >1.3)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Win Rate      : {p['win_rate']*100:.1f}%  (target: >37.5%)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Sharpe        : {r['sharpe_ratio']:.4f}  (target: >1.0)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Max Drawdown  : {r['max_drawdown_pct']*100:.2f}%  (target: <20%)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Net P&L       : INR{p['total_pnl']:,.2f}"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  AUDIT 5 -- Signal discrimination:" + " " * (w - 36) + "|")
line = f"  Best trades avg MFE/ATR  : {avg_best_mfe:.2f}"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Worst trades avg MFE/ATR : {avg_worst_mfe:.2f}"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Difference (need >0.5)   : {mfe_diff:.2f}"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

# Verdict
good = (
    p["profit_factor"] > 1.3
    and p["win_rate"] > 0.375
    and total_trades > 30
    and dead3 < 40
    and atr_pct > 40
    and hold_bars["winners_hold_longer"]
    and mfe_diff > 0.5
)
marginal = p["profit_factor"] > 0.8 and total_trades > 20
verdict = "PASS" if good else ("MARGINAL" if marginal else "FAIL")

line = f"  VERDICT: {verdict}"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "=" * w + "+")

# Per-symbol summary
print(f"\n  {'Symbol':18s} | {'Trades':>6s} | {'WR%':>5s} | {'PF':>6s} | {'P&L':>10s}")
print(f"  {'-' * 52}")
for sym, sm in sym_metrics.items():
    pf_str = f"{sm['profit_factor']:.2f}" if sm["profit_factor"] != float("inf") else "inf"
    print(f"  {sym:18s} | {sm['trades']:6d} | {sm['win_rate']*100:5.1f} | {pf_str:>6s} | INR{sm['pnl']:>9,.2f}")

print()

# Debug: P&L distribution
wins = [t for t in trades if t["pnl_currency"] > 0]
losses = [t for t in trades if t["pnl_currency"] <= 0]
gross_profit = sum(t["pnl_currency"] for t in wins)
gross_loss = sum(t["pnl_currency"] for t in losses)
print(f"  DEBUG — Gross profit: INR{gross_profit:,.2f} from {len(wins)} wins")
print(f"  DEBUG — Gross loss:   INR{gross_loss:,.2f} from {len(losses)} losses")
if wins:
    print(f"  DEBUG — Avg win:  INR{gross_profit/len(wins):,.2f}")
if losses:
    print(f"  DEBUG — Avg loss: INR{gross_loss/len(losses):,.2f}")
print(f"  DEBUG — Top 5 wins:  {[round(t['pnl_currency'],2) for t in sorted(wins, key=lambda x: x['pnl_currency'], reverse=True)[:5]]}")
print(f"  DEBUG — Top 5 losses:{[round(t['pnl_currency'],2) for t in sorted(losses, key=lambda x: x['pnl_currency'])[:5]]}")
# Show a sample trade for sanity
t0 = trades[0]
print(f"  DEBUG — Sample trade: {t0['symbol']} {t0['direction']} entry={t0['entry_price']:.2f} exit={t0['exit_price']:.2f} "
      f"shares={t0['shares']} gross={t0['gross_pnl']:.2f} cost={t0['cost']:.2f} net={t0['pnl_currency']:.2f} reason={t0['exit_reason']}")

if result["errors"]:
    print(f"  Errors: {result['errors']}")
