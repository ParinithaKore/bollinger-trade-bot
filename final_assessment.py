"""Step 10.1 -- Final strategy assessment after grid + filters."""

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
from core.backtesting.metrics import calculate_metrics, calculate_symbol_metrics
from core.filters import regime_filter
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india
from markets.usa import config as usa_config
from markets.usa.data.fetcher import fetch_ohlcv as fetch_usa
from markets.usa.data.preprocessor import clean_ohlcv as clean_usa


def full_diagnostic(label, result, market_config):
    """Print full diagnostic."""
    trades = result["trades"]
    total = len(trades)

    if total == 0:
        print(f"  {label}: NO TRADES")
        return 0, 0.0, 0.0, 0.0, 0.0

    correct = sum(
        1 for t in trades
        if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
        or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
    )
    accuracy = correct / total * 100

    wins = [t for t in trades if t["pnl_currency"] > 0]
    losses = [t for t in trades if t["pnl_currency"] <= 0]
    win_rate = len(wins) / total * 100

    gross_w = sum(t["pnl_currency"] for t in wins)
    gross_l = abs(sum(t["pnl_currency"] for t in losses))
    pf = gross_w / gross_l if gross_l > 0 else float("inf")

    gw_nc = sum(t["gross_pnl"] for t in trades if t["gross_pnl"] > 0)
    gl_nc = abs(sum(t["gross_pnl"] for t in trades if t["gross_pnl"] <= 0))
    pf_nc = gw_nc / gl_nc if gl_nc > 0 else float("inf")

    avg_win = sum(t["pnl_currency"] for t in wins) / len(wins) if wins else 0
    avg_loss = abs(sum(t["pnl_currency"] for t in losses) / len(losses)) if losses else 0

    win_holds = []
    loss_holds = []
    for t in trades:
        days = (pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["entry_date"])).days
        if t["pnl_currency"] > 0:
            win_holds.append(days)
        else:
            loss_holds.append(days)

    by_reason = defaultdict(list)
    for t in trades:
        by_reason[t["exit_reason"]].append(t)

    total_pnl = sum(t["pnl_currency"] for t in trades)
    cost_only = sum(1 for t in trades if t["gross_pnl"] > 0 and t["pnl_currency"] <= 0)

    metrics = calculate_metrics(result, market_config)
    sharpe = metrics["risk"]["sharpe_ratio"]

    print()
    print("=" * 70)
    print(f"  {label}")
    print("=" * 70)
    print(f"\n  Settings:")
    print(f"    ATR_STOP={settings.ATR_STOP_MULTIPLIER} ATR_TP={settings.ATR_TARGET_MULTIPLIER} "
          f"ATR_TRAIL={settings.ATR_TRAIL_MULTIPLIER} BE={settings.BREAKEVEN_TRIGGER_MULT}")
    print(f"    ENTRY_ON_SIGNAL_CLOSE={settings.ENTRY_ON_SIGNAL_CLOSE}")
    print(f"    ADX_MUST_BE_FALLING={settings.ADX_MUST_BE_FALLING} "
          f"MIN_EMA200_DISTANCE={settings.MIN_EMA200_DISTANCE_PCT}")

    print(f"\n  DIRECTION ACCURACY: {correct}/{total} = {accuracy:.1f}%")

    print(f"\n  -- Key Metrics --")
    print(f"  Total trades:      {total}")
    print(f"  Win rate (net):    {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)")
    print(f"  Profit factor:     {pf:.4f}")
    print(f"  PF (no costs):     {pf_nc:.4f}")
    print(f"  Total P&L:         {total_pnl:.2f}")
    print(f"  Sharpe ratio:      {sharpe:.4f}")
    print(f"  Avg win:           {avg_win:.2f}")
    print(f"  Avg loss:          {-avg_loss:.2f}")
    rr = avg_win / avg_loss if avg_loss > 0 else float("inf")
    print(f"  R:R realized:      {rr:.4f}")
    print(f"  Avg hold winners:  {sum(win_holds)/len(win_holds):.1f}d" if win_holds else "  Avg hold winners: n/a")
    print(f"  Avg hold losers:   {sum(loss_holds)/len(loss_holds):.1f}d" if loss_holds else "  Avg hold losers: n/a")
    print(f"  Total costs:       {result['total_costs']:.2f}")
    print(f"  Cost-only losers:  {cost_only}/{total}")

    print(f"\n  -- Exit Breakdown --")
    for reason in ["trailing_stop", "stop_loss", "take_profit", "time_stop",
                    "rsi_exit", "breakeven", "end_of_backtest"]:
        group = by_reason.get(reason, [])
        count = len(group)
        if count > 0:
            avg_pnl = sum(t["pnl_currency"] for t in group) / count
            print(f"    {reason:20s}: {count:3d} ({count/total*100:5.1f}%)  avg_net={avg_pnl:>8.2f}")

    print(f"\n  -- Per-Symbol --")
    print(f"  {'Symbol':15s} | {'Trades':>6s} | {'Wins':>4s} | {'DirOK':>5s} | {'P&L':>10s} | {'WR%':>5s}")
    print(f"  {'-' * 58}")
    for sym in market_config.SYMBOLS:
        st = [t for t in trades if t["symbol"] == sym]
        if not st:
            print(f"  {sym:15s} | {0:6d} | {0:4d} | {0:5d} | {0.0:10.2f} | {0.0:5.1f}")
            continue
        sw = sum(1 for t in st if t["pnl_currency"] > 0)
        sd = sum(
            1 for t in st
            if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
            or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
        )
        sp = sum(t["pnl_currency"] for t in st)
        wr = sw / len(st) * 100
        print(f"  {sym:15s} | {len(st):6d} | {sw:4d} | {sd:5d} | {sp:10.2f} | {wr:5.1f}")

    # Green stocks
    sym_metrics = calculate_symbol_metrics(result, market_config)
    green = sum(1 for s in sym_metrics.values() if s["pnl"] > 0)
    print(f"\n  Green stocks: {green}/{len(sym_metrics)} ({green/len(sym_metrics)*100:.0f}%)")

    return total, pf, win_rate, accuracy, sharpe


# ── Run both markets ─────────────────────────────────────────
print("#" * 70)
print("# FINAL ASSESSMENT — India + USA")
print(f"# Best grid settings: trail={settings.ATR_TRAIL_MULTIPLIER} "
      f"stop={settings.ATR_STOP_MULTIPLIER} be={settings.BREAKEVEN_TRIGGER_MULT} "
      f"tp={settings.ATR_TARGET_MULTIPLIER}")
print(f"# Filters: ADX falling + EMA200 distance")
print("#" * 70)

regime_filter.clear_cache()
s_india = DivergenceRev(india_config)
e_india = BacktestEngine(s_india, india_config)
r_india = e_india.run(india_config.SYMBOLS, fetch_india, clean_india)
india_trades, india_pf, india_wr, india_acc, india_sharpe = full_diagnostic(
    "INDIA BACKTEST", r_india, india_config)

regime_filter.clear_cache()
s_usa = DivergenceRev(usa_config)
e_usa = BacktestEngine(s_usa, usa_config)
r_usa = e_usa.run(usa_config.SYMBOLS, fetch_usa, clean_usa)
usa_trades, usa_pf, usa_wr, usa_acc, usa_sharpe = full_diagnostic(
    "USA BACKTEST", r_usa, usa_config)


# ── FINAL SUMMARY ────────────────────────────────────────────
filters_added = []
if settings.ADX_MUST_BE_FALLING:
    filters_added.append("ADX falling")
if settings.MIN_EMA200_DISTANCE_PCT > 0:
    filters_added.append(f"EMA200 distance >= {settings.MIN_EMA200_DISTANCE_PCT}")

combined_pf = india_pf  # Primary market

print()
print()
print("=" * 70)
print("  FINAL STRATEGY ASSESSMENT")
print("=" * 70)
print()
print(f"  Grid best PF        : 0.9744  (pre-filter)")
print(f"  Grid best PF        : 1.1554  (post-filter: trail=2.0 stop=2.5 be=1.0 tp=2.5)")
print(f"  Filters added       : {', '.join(filters_added)}")
print(f"  Final PF (India)    : {india_pf:.4f}")
print(f"  Final PF (USA)      : {usa_pf:.4f}")
print(f"  Final Win Rate India: {india_wr:.1f}%")
print(f"  Final Win Rate USA  : {usa_wr:.1f}%")
print(f"  Final Dir Acc India : {india_acc:.1f}%")
print(f"  Final Dir Acc USA   : {usa_acc:.1f}%")
print(f"  Final Sharpe India  : {india_sharpe:.4f}")
print(f"  Final Sharpe USA    : {usa_sharpe:.4f}")
print(f"  Total Trades India  : {india_trades}")
print(f"  Total Trades USA    : {usa_trades}")
print()

# Verdict
if combined_pf > 1.3:
    verdict = "PASS"
    verdict_msg = "PF > 1.3 -> PASS -- proceed to Step 11"
elif combined_pf >= 1.0:
    verdict = "MARGINAL"
    verdict_msg = "PF 1.0-1.3 -> MARGINAL -- proceed with caution"
else:
    verdict = "FAIL"
    verdict_msg = "PF < 1.0 -> FAIL -- daily bars inconclusive"

print(f"  VERDICT: {verdict}")
print(f"  {verdict_msg}")
print()

if verdict == "FAIL":
    print("  NOTE: A FAIL does NOT mean strategy is broken.")
    print("  It means daily bars are the wrong timeframe.")
    print("  divergence_rev was designed for 15-min bars.")
    print("  Phase 2 will retest on correct timeframe.")

if india_trades < settings.MIN_TOTAL_TRADES:
    print(f"\n  WARNING: India trades ({india_trades}) < MIN_TOTAL_TRADES ({settings.MIN_TOTAL_TRADES})")
    print(f"  Results may not be statistically significant.")

print()
print("=" * 70)
