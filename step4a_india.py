"""Step 4A — India 15-min backtest with full diagnostics."""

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

from collections import defaultdict

from core import settings
from core.strategies.ema_crossover import EmaCrossover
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

# ── Use last 6 months ─────────────────────────────────────
end_date = datetime.now().strftime("%Y-%m-%d")
start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

# Temporarily override backtest period for 15-min intraday
settings.BACKTEST_START = start_date
settings.BACKTEST_END = end_date

print()
print("=" * 55)
print("  STEP 4A -- INDIA 15-MIN EMA CROSSOVER")
print("=" * 55)
print(f"  Mode:       {settings.DATA_MODE}")
print(f"  Timeframe:  {settings.BACKTEST_TIMEFRAME}")
print(f"  Period:     {start_date} to {end_date}")
print(f"  Symbols:    {india_config.SYMBOLS}")
print(f"  Capital:    INR {india_config.INITIAL_CAPITAL:,.0f}")
print(f"  ATR: stop={settings.ATR_STOP_MULTIPLIER} trail={settings.ATR_TRAIL_MULTIPLIER} "
      f"tp={settings.ATR_TARGET_MULTIPLIER} be={settings.BREAKEVEN_TRIGGER_MULT}")
print(f"  Entry:      {'signal close' if settings.ENTRY_ON_SIGNAL_CLOSE else 'next bar open'}")
print(f"  Filters:    green_candle={settings.REQUIRE_GREEN_CANDLE} "
      f"ema_rising={settings.REQUIRE_EMA_RISING} "
      f"adx_falling={settings.ADX_MUST_BE_FALLING}")
print("=" * 55)

# ── Run backtest ─────────────────────────────────────────
regime_filter.clear_cache()
strategy = EmaCrossover(india_config)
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

# Count sessions from equity curve
unique_sessions = len(set(
    (e[0].date() if hasattr(e[0], 'date') else e[0])
    for e in result.get("equity_curve", [])
))
halt_rate = calculate_daily_halt_rate(trades, unique_sessions)

p = metrics["performance"]
r = metrics["risk"]
ts = metrics["trade_stats"]
eb = metrics["exit_breakdown"]

# Direction accuracy
correct = sum(
    1 for t in trades
    if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
    or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
)
dir_acc = correct / total_trades * 100

long_trades = [t for t in trades if t["direction"] == "long"]
short_trades = [t for t in trades if t["direction"] == "short"]
long_correct = sum(1 for t in long_trades if t["exit_price"] > t["entry_price"])
short_correct = sum(1 for t in short_trades if t["exit_price"] < t["entry_price"])
long_acc = long_correct / len(long_trades) * 100 if long_trades else 0
short_acc = short_correct / len(short_trades) * 100 if short_trades else 0

trades_per_session = total_trades / unique_sessions if unique_sessions > 0 else 0

# Force exit count
force_exits = sum(1 for t in trades if t["exit_reason"] in ("force_exit", "end_of_backtest"))

# Exit breakdown percentages
def exit_pct(reason):
    e = eb.get(reason, {})
    return e.get("pct", 0.0)

# ── Print diagnostic output ──────────────────────────────
w = 49
print()
print("+" + "=" * w + "+")
print("|  STEP 4A -- EMA CROSSOVER DIAGNOSTICS" + " " * (w - 39) + "|")
print("+" + "=" * w + "+")

print("|  VOLUME" + " " * (w - 8) + "|")
line = f"  Total trades      : {total_trades}  (daily was 52)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Trades per session: {trades_per_session:.1f}  (target: 1-3/day)"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  DIRECTION" + " " * (w - 11) + "|")
line = f"  Direction accuracy: {dir_acc:.1f}% (daily was 34.6%)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Long accuracy     : {long_acc:.1f}%"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Short accuracy    : {short_acc:.1f}%"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  ENTRY QUALITY" + " " * (w - 15) + "|")
atr_pct = atr_reach.get("reached_1_atr_pct", 0)
line = f"  Reached +1 ATR    : {atr_pct}% (target: >40%)"
print(f"|{line}{' ' * (w - len(line))}|")
dead3 = early_exit.get("pct_dead_3_bars", 0)
line = f"  Died in <=3 bars  : {dead3}% (target: <30%)"
print(f"|{line}{' ' * (w - len(line))}|")
dead1 = early_exit.get("died_within_1_bar", 0)
dead1_pct = dead1 / total_trades * 100 if total_trades > 0 else 0
line = f"  Died in <=1 bar   : {dead1_pct:.1f}%"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  HOLD TIME" + " " * (w - 11) + "|")
line = f"  Avg hold all      : {hold_bars['avg_hold_all_bars']} bars"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Avg hold winners  : {hold_bars['avg_hold_winners_bars']} bars"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Avg hold losers   : {hold_bars['avg_hold_losers_bars']} bars"
print(f"|{line}{' ' * (w - len(line))}|")
whl = "YES" if hold_bars["winners_hold_longer"] else "NO"
line = f"  Winners hold longer: {whl}"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  EXIT BREAKDOWN" + " " * (w - 16) + "|")
for reason, daily_pct in [("trailing_stop", "56%"), ("take_profit", "22%"),
                            ("stop_loss", "17%"), ("time_stop", "6%"),
                            ("rsi_exit", ""), ("force_exit", ""),
                            ("end_of_backtest", "")]:
    pct = exit_pct(reason)
    if pct > 0 or reason in ("trailing_stop", "take_profit", "stop_loss", "time_stop"):
        daily_ref = f" (daily was {daily_pct})" if daily_pct else ""
        line = f"  {reason:16s}: {pct:5.1f}%{daily_ref}"
        print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  RISK EVENTS" + " " * (w - 13) + "|")
line = f"  Daily halt rate   : {halt_rate['daily_halt_pct']}% (target: <10%)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Force exits       : {force_exits}  count"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

print("|  HEADLINE NUMBERS" + " " * (w - 18) + "|")
line = f"  Profit Factor     : {p['profit_factor']:.4f}  (daily was 0.62)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Win Rate          : {p['win_rate']*100:.1f}% (daily was 32.7%)"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Sharpe Ratio      : {r['sharpe_ratio']:.4f}"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Net P&L           : INR{p['total_pnl']:,.2f}"
print(f"|{line}{' ' * (w - len(line))}|")
line = f"  Max Drawdown      : {r['max_drawdown_pct']*100:.2f}%"
print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

# ── VERDICT ───────────────────────────────────────────────
good = (
    total_trades > 52
    and dir_acc > 40
    and dead3 < 30
    and atr_pct > 40
    and exit_pct("take_profit") > 15
    and p["profit_factor"] > 1.0
)

fail_reasons = []
if dead3 > 50:
    fail_reasons.append(f"Died <=3 bars {dead3}% > 50%")
if atr_pct < 20:
    fail_reasons.append(f"Reached +1 ATR {atr_pct}% < 20%")
if halt_rate["daily_halt_pct"] > 20:
    fail_reasons.append(f"Daily halt {halt_rate['daily_halt_pct']}% > 20%")
if dir_acc < 35:
    fail_reasons.append(f"Direction acc {dir_acc:.1f}% < 35%")

if good:
    verdict = "GOOD OUTCOME -- proceed to Step 5"
elif fail_reasons:
    verdict = "FAILURE MODE -- share diagnostics before changes"
else:
    verdict = "MARGINAL -- run grid test on ATR multipliers"

print("|  VERDICT:" + " " * (w - 10) + "|")
# Split verdict into lines that fit
line = f"  {verdict}"
print(f"|{line}{' ' * (w - len(line))}|")
if fail_reasons:
    for fr in fail_reasons:
        line = f"    {fr}"
        print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "=" * w + "+")

# ── Per-symbol summary ───────────────────────────────────
print(f"\n  {'Symbol':18s} | {'Trades':>6s} | {'WR%':>5s} | {'PF':>6s} | {'P&L':>10s}")
print(f"  {'-' * 52}")
for sym, sm in sym_metrics.items():
    pf_str = f"{sm['profit_factor']:.2f}" if sm["profit_factor"] != float("inf") else "inf"
    print(f"  {sym:18s} | {sm['trades']:6d} | {sm['win_rate']*100:5.1f} | {pf_str:>6s} | INR{sm['pnl']:>9,.2f}")

print()
if result["errors"]:
    print(f"  Errors: {result['errors']}")
