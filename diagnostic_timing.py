"""Diagnostic: test entry timing changes on India backtest."""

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
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india


def run_diagnostic(label):
    """Run backtest and print full diagnostic."""
    print()
    print("=" * 70)
    print(f"  {label}")
    print(f"  ENTRY_ON_SIGNAL_CLOSE = {settings.ENTRY_ON_SIGNAL_CLOSE}")
    print(f"  DIV_LOOKBACK_CANDLES  = {settings.DIV_LOOKBACK_CANDLES}")
    print("=" * 70)

    # Clear regime cache between runs
    from core.filters import regime_filter
    regime_filter.clear_cache()

    strategy = DivergenceRev(india_config)
    engine = BacktestEngine(strategy, india_config)
    result = engine.run(india_config.SYMBOLS, fetch_india, clean_india)
    trades = result["trades"]

    if not trades:
        print("  NO TRADES generated.")
        return

    # Direction accuracy
    correct = sum(
        1 for t in trades
        if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
        or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
    )
    total = len(trades)
    accuracy = correct / total * 100

    # Win rate (net of costs)
    wins = [t for t in trades if t["pnl_currency"] > 0]
    losses = [t for t in trades if t["pnl_currency"] <= 0]
    win_rate = len(wins) / total * 100

    # Profit factor
    gross_w = sum(t["pnl_currency"] for t in wins)
    gross_l = abs(sum(t["pnl_currency"] for t in losses))
    pf = gross_w / gross_l if gross_l > 0 else float("inf")

    # PF without costs
    gw_nocost = sum(t["gross_pnl"] for t in trades if t["gross_pnl"] > 0)
    gl_nocost = abs(sum(t["gross_pnl"] for t in trades if t["gross_pnl"] <= 0))
    pf_nocost = gw_nocost / gl_nocost if gl_nocost > 0 else float("inf")

    # Avg win/loss
    avg_win = sum(t["pnl_currency"] for t in wins) / len(wins) if wins else 0
    avg_loss = abs(sum(t["pnl_currency"] for t in losses) / len(losses)) if losses else 0

    # Hold days
    win_holds = []
    loss_holds = []
    for t in trades:
        days = (pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["entry_date"])).days
        if t["pnl_currency"] > 0:
            win_holds.append(days)
        else:
            loss_holds.append(days)

    # Exit breakdown
    by_reason = defaultdict(int)
    for t in trades:
        by_reason[t["exit_reason"]] += 1

    # Total P&L
    total_pnl = sum(t["pnl_currency"] for t in trades)

    print(f"\n  DIRECTION ACCURACY: {correct}/{total} = {accuracy:.1f}%", end="")
    if accuracy > 50:
        print("  << ABOVE 50% TARGET")
    elif accuracy > 40:
        print("  << ABOVE 40% THRESHOLD")
    else:
        print("  << BELOW 40%")

    print(f"\n  -- Key Metrics --")
    print(f"  Total trades:      {total}")
    print(f"  Win rate (net):    {win_rate:.1f}%")
    print(f"  Profit factor:     {pf:.4f}")
    print(f"  PF (no costs):     {pf_nocost:.4f}")
    print(f"  Total P&L:         {total_pnl:.2f}")
    print(f"  Avg win:           {avg_win:.2f}")
    print(f"  Avg loss:          {-avg_loss:.2f}")
    print(f"  R:R realized:      {avg_win/avg_loss:.4f}" if avg_loss > 0 else "  R:R realized: inf")
    print(f"  Avg hold winners:  {sum(win_holds)/len(win_holds):.1f}d" if win_holds else "  Avg hold winners: n/a")
    print(f"  Avg hold losers:   {sum(loss_holds)/len(loss_holds):.1f}d" if loss_holds else "  Avg hold losers: n/a")
    print(f"  Total costs:       {result['total_costs']:.2f}")

    print(f"\n  -- Exit Breakdown --")
    for reason in ["trailing_stop", "stop_loss", "take_profit", "time_stop",
                    "rsi_exit", "end_of_backtest", "breakeven"]:
        count = by_reason.get(reason, 0)
        if count > 0:
            reason_trades = [t for t in trades if t["exit_reason"] == reason]
            reason_pnl = sum(t["pnl_currency"] for t in reason_trades) / count
            print(f"    {reason:20s}: {count:3d}  avg_pnl={reason_pnl:>8.2f}")

    print(f"\n  -- Per-Symbol --")
    print(f"  {'Symbol':15s} | {'Trades':>6s} | {'Wins':>4s} | {'DirOK':>5s} | {'P&L':>10s}")
    print(f"  {'-' * 52}")
    for sym in india_config.SYMBOLS:
        st = [t for t in trades if t["symbol"] == sym]
        sw = sum(1 for t in st if t["pnl_currency"] > 0)
        sd = sum(
            1 for t in st
            if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
            or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
        )
        sp = sum(t["pnl_currency"] for t in st)
        print(f"  {sym:15s} | {len(st):6d} | {sw:4d} | {sd:5d} | {sp:10.2f}")

    return accuracy


# ──────────────────────────────────────────────────────────
# BASELINE: current settings (ENTRY_ON_SIGNAL_CLOSE=True already set)
# ──────────────────────────────────────────────────────────
print("\n" + "#" * 70)
print("# CHANGE 1: Same-bar entry (fill at bar[i] close)")
print("#" * 70)

accuracy1 = run_diagnostic("CHANGE 1: ENTRY_ON_SIGNAL_CLOSE = True")

# ──────────────────────────────────────────────────────────
# CHANGE 2: Only if accuracy1 < 40%
# ──────────────────────────────────────────────────────────
if accuracy1 is not None and accuracy1 <= 40:
    print("\n\n" + "#" * 70)
    print("# CHANGE 1 below 40% -- testing CHANGE 2: DIV_LOOKBACK_CANDLES = 3")
    print("#" * 70)

    settings.DIV_LOOKBACK_CANDLES = 3
    accuracy2 = run_diagnostic("CHANGE 1 + CHANGE 2: LOOKBACK = 3")

    print("\n\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    print(f"  CHANGE 1 alone (close entry, lookback=5): {accuracy1:.1f}%")
    print(f"  CHANGE 1 + 2   (close entry, lookback=3): {accuracy2:.1f}%")
    print("=" * 70)
else:
    print("\n\n" + "=" * 70)
    print(f"CHANGE 1 direction accuracy = {accuracy1:.1f}% -- ABOVE 40% threshold")
    print("No need for CHANGE 2.")
    print("=" * 70)
