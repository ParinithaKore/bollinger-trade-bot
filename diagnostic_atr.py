"""Diagnostic: ATR multiplier changes on India backtest."""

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


def run_full_diagnostic(label, result, market_config):
    """Print full diagnostic for a backtest result."""
    trades = result["trades"]

    if not trades:
        print(f"  {label}: NO TRADES")
        return

    total = len(trades)

    # Direction accuracy
    correct = sum(
        1 for t in trades
        if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
        or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
    )
    accuracy = correct / total * 100

    # Win rate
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

    # Hold days by outcome
    win_holds = []
    loss_holds = []
    for t in trades:
        days = (pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["entry_date"])).days
        if t["pnl_currency"] > 0:
            win_holds.append(days)
        else:
            loss_holds.append(days)

    # Exit breakdown
    by_reason = defaultdict(list)
    for t in trades:
        by_reason[t["exit_reason"]].append(t)

    # Total P&L
    total_pnl = sum(t["pnl_currency"] for t in trades)

    # Cost-only losers
    cost_only = sum(1 for t in trades if t["gross_pnl"] > 0 and t["pnl_currency"] <= 0)

    print()
    print("=" * 70)
    print(f"  {label}")
    print("=" * 70)
    print(f"\n  Active ATR Settings:")
    print(f"    ATR_STOP_MULTIPLIER    = {settings.ATR_STOP_MULTIPLIER}")
    print(f"    ATR_TARGET_MULTIPLIER  = {settings.ATR_TARGET_MULTIPLIER}")
    print(f"    ATR_TRAIL_MULTIPLIER   = {settings.ATR_TRAIL_MULTIPLIER}")
    print(f"    BREAKEVEN_TRIGGER_MULT = {settings.BREAKEVEN_TRIGGER_MULT}")
    print(f"    ENTRY_ON_SIGNAL_CLOSE  = {settings.ENTRY_ON_SIGNAL_CLOSE}")

    print(f"\n  DIRECTION ACCURACY: {correct}/{total} = {accuracy:.1f}%")

    print(f"\n  -- Key Metrics --")
    print(f"  Total trades:      {total}")
    print(f"  Win rate (net):    {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)")
    print(f"  Profit factor:     {pf:.4f}")
    print(f"  PF (no costs):     {pf_nocost:.4f}")
    print(f"  Total P&L:         {total_pnl:.2f}")
    print(f"  Avg win:           {avg_win:.2f}")
    print(f"  Avg loss:          {-avg_loss:.2f}")
    rr = avg_win / avg_loss if avg_loss > 0 else float("inf")
    print(f"  R:R realized:      {rr:.4f}")
    print(f"  Avg hold winners:  {sum(win_holds)/len(win_holds):.1f}d (n={len(win_holds)})" if win_holds else "  Avg hold winners:  n/a")
    print(f"  Avg hold losers:   {sum(loss_holds)/len(loss_holds):.1f}d (n={len(loss_holds)})" if loss_holds else "  Avg hold losers:   n/a")
    print(f"  Total costs:       {result['total_costs']:.2f}")
    print(f"  Avg cost/trade:    {result['total_costs']/total:.2f}")
    print(f"  Cost-only losers:  {cost_only}/{total}")

    print(f"\n  -- Exit Breakdown --")
    for reason in ["trailing_stop", "stop_loss", "take_profit", "time_stop",
                    "rsi_exit", "breakeven", "end_of_backtest"]:
        group = by_reason.get(reason, [])
        count = len(group)
        if count > 0:
            avg_pnl = sum(t["pnl_currency"] for t in group) / count
            avg_gross = sum(t["gross_pnl"] for t in group) / count
            avg_hold = sum(
                (pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["entry_date"])).days
                for t in group
            ) / count
            print(f"    {reason:20s}: {count:3d} ({count/total*100:5.1f}%)  "
                  f"avg_net={avg_pnl:>8.2f}  avg_gross={avg_gross:>8.2f}  avg_hold={avg_hold:.1f}d")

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


# ── Run India ────────────────────────────────────────────────
print("#" * 70)
print("# POST-ATR CHANGE: Full India Backtest")
print("#" * 70)

regime_filter.clear_cache()
strategy_india = DivergenceRev(india_config)
engine_india = BacktestEngine(strategy_india, india_config)
result_india = engine_india.run(india_config.SYMBOLS, fetch_india, clean_india)

run_full_diagnostic("INDIA BACKTEST", result_india, india_config)

# ── Run USA ──────────────────────────────────────────────────
print()
print("#" * 70)
print("# POST-ATR CHANGE: Full USA Backtest")
print("#" * 70)

regime_filter.clear_cache()
strategy_usa = DivergenceRev(usa_config)
engine_usa = BacktestEngine(strategy_usa, usa_config)
result_usa = engine_usa.run(usa_config.SYMBOLS, fetch_usa, clean_usa)

run_full_diagnostic("USA BACKTEST", result_usa, usa_config)


# ── Comparison table ─────────────────────────────────────────
print()
print("=" * 70)
print("BEFORE vs AFTER COMPARISON (India)")
print("=" * 70)
print(f"  {'Metric':25s} | {'Before (old ATR)':>16s} | {'After (new ATR)':>16s}")
print(f"  {'-' * 62}")
print(f"  {'ATR_STOP_MULT':25s} | {'1.5':>16s} | {str(settings.ATR_STOP_MULTIPLIER):>16s}")
print(f"  {'ATR_TARGET_MULT':25s} | {'2.5':>16s} | {str(settings.ATR_TARGET_MULTIPLIER):>16s}")
print(f"  {'ATR_TRAIL_MULT':25s} | {'1.0':>16s} | {str(settings.ATR_TRAIL_MULTIPLIER):>16s}")
print(f"  {'BREAKEVEN_TRIGGER':25s} | {'1.0':>16s} | {str(settings.BREAKEVEN_TRIGGER_MULT):>16s}")

india_trades = result_india["trades"]
i_total = len(india_trades)
i_wins = [t for t in india_trades if t["pnl_currency"] > 0]
i_losses = [t for t in india_trades if t["pnl_currency"] <= 0]
i_correct = sum(
    1 for t in india_trades
    if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
    or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
)
i_pnl = sum(t["pnl_currency"] for t in india_trades)
i_gw = sum(t["pnl_currency"] for t in i_wins)
i_gl = abs(sum(t["pnl_currency"] for t in i_losses))
i_pf = i_gw / i_gl if i_gl > 0 else float("inf")
i_gw_nc = sum(t["gross_pnl"] for t in india_trades if t["gross_pnl"] > 0)
i_gl_nc = abs(sum(t["gross_pnl"] for t in india_trades if t["gross_pnl"] <= 0))
i_pf_nc = i_gw_nc / i_gl_nc if i_gl_nc > 0 else float("inf")

print(f"  {'Direction accuracy':25s} | {'40.0%':>16s} | {i_correct/i_total*100:>15.1f}%")
print(f"  {'Win rate':25s} | {'32.5%':>16s} | {len(i_wins)/i_total*100:>15.1f}%")
print(f"  {'Profit factor':25s} | {'0.6576':>16s} | {i_pf:>16.4f}")
print(f"  {'PF (no costs)':25s} | {'1.4057':>16s} | {i_pf_nc:>16.4f}")
print(f"  {'Total P&L':25s} | {'-2516.25':>16s} | {i_pnl:>16.2f}")
print(f"  {'Total costs':25s} | {'4372.24':>16s} | {result_india['total_costs']:>16.2f}")
print(f"  {'Trades':25s} | {'40':>16s} | {i_total:>16d}")
print("=" * 70)
