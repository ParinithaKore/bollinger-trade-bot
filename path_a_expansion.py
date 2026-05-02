"""Path A — Expanded universe backtest (India 20 + USA 10 symbols)."""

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


# ═══════════════════════════════════════
# STEP 2 — Data Quality Verification
# ═══════════════════════════════════════

def verify_data(symbols, fetch_fn, clean_fn, market_config, label):
    """Verify data quality for each symbol. Return list of valid symbols."""
    print()
    print("=" * 70)
    print(f"  DATA QUALITY CHECK — {label}")
    print("=" * 70)
    print(f"  {'Symbol':18s} | {'Rows':>5s} | {'NaN':>4s} | {'MaxGap':>6s} | {'OHLC':>4s} | {'Status'}")
    print(f"  {'-' * 65}")

    valid_symbols = []

    for sym in symbols:
        try:
            raw = fetch_fn(sym, "divergence_rev",
                           settings.BACKTEST_START, settings.BACKTEST_END,
                           market_config)
            df = clean_fn(raw, market_config)

            rows = len(df)
            nan_count = df[["open", "high", "low", "close", "volume"]].isna().sum().sum()

            # Max gap in trading days
            if len(df) > 1:
                gaps = pd.Series(df.index).diff().dt.days.dropna()
                max_gap = int(gaps.max()) if len(gaps) > 0 else 0
            else:
                max_gap = 0

            # OHLC integrity: high >= low, high >= open/close, low <= open/close
            ohlc_ok = True
            if rows > 0:
                h_ge_l = (df["high"] >= df["low"]).all()
                h_ge_o = (df["high"] >= df["open"]).all()
                h_ge_c = (df["high"] >= df["close"]).all()
                l_le_o = (df["low"] <= df["open"]).all()
                l_le_c = (df["low"] <= df["close"]).all()
                ohlc_ok = h_ge_l and h_ge_o and h_ge_c and l_le_o and l_le_c

            # Decision
            pass_rows = rows >= settings.MIN_REQUIRED_ROWS
            pass_nan = nan_count == 0
            pass_gap = max_gap <= settings.MAX_GAP_DAYS
            pass_ohlc = ohlc_ok
            passed = pass_rows and pass_nan and pass_gap and pass_ohlc

            status = "OK" if passed else "SKIP"
            reasons = []
            if not pass_rows:
                reasons.append(f"rows={rows}<{settings.MIN_REQUIRED_ROWS}")
            if not pass_nan:
                reasons.append(f"nan={nan_count}")
            if not pass_gap:
                reasons.append(f"gap={max_gap}>{settings.MAX_GAP_DAYS}")
            if not pass_ohlc:
                reasons.append("ohlc_fail")

            reason_str = "; ".join(reasons) if reasons else ""

            print(f"  {sym:18s} | {rows:5d} | {nan_count:4d} | {max_gap:6d} | "
                  f"{'OK' if ohlc_ok else 'FAIL':>4s} | {status} {reason_str}")

            if passed:
                valid_symbols.append(sym)

        except Exception as e:
            print(f"  {sym:18s} | {'ERROR':>5s} |  n/a |    n/a |  n/a | SKIP {e}")

    print(f"\n  Valid symbols: {len(valid_symbols)}/{len(symbols)}")
    skipped = [s for s in symbols if s not in valid_symbols]
    if skipped:
        print(f"  Skipped: {skipped}")

    return valid_symbols


def run_diagnostic(label, result, market_config, symbols_list):
    """Print full diagnostic for a backtest result."""
    trades = result["trades"]
    total = len(trades)

    if total == 0:
        print(f"\n  {label}: NO TRADES")
        return {"trades": 0, "pf": 0.0, "wr": 0.0, "acc": 0.0, "pnl": 0.0,
                "sharpe": 0.0, "green": 0, "total_sym": len(symbols_list)}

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

    total_pnl = sum(t["pnl_currency"] for t in trades)

    metrics = calculate_metrics(result, market_config)
    sharpe = metrics["risk"]["sharpe_ratio"]

    by_reason = defaultdict(list)
    for t in trades:
        by_reason[t["exit_reason"]].append(t)

    print()
    print("=" * 70)
    print(f"  {label}")
    print("=" * 70)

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
    print(f"  Total costs:       {result['total_costs']:.2f}")

    print(f"\n  -- Exit Breakdown --")
    for reason in ["trailing_stop", "stop_loss", "take_profit", "time_stop",
                    "rsi_exit", "breakeven", "end_of_backtest"]:
        group = by_reason.get(reason, [])
        count = len(group)
        if count > 0:
            avg_pnl = sum(t["pnl_currency"] for t in group) / count
            print(f"    {reason:20s}: {count:3d} ({count/total*100:5.1f}%)  avg_net={avg_pnl:>8.2f}")

    print(f"\n  -- Per-Symbol Results --")
    print(f"  {'Symbol':18s} | {'Trades':>6s} | {'Wins':>4s} | {'WR%':>5s} | {'PF':>8s} | {'P&L':>10s} | {'Status'}")
    print(f"  {'-' * 72}")

    sym_metrics = calculate_symbol_metrics(result, market_config)
    green_count = 0
    zero_trade_symbols = []

    for sym in symbols_list:
        if sym in sym_metrics:
            sm = sym_metrics[sym]
            pf_str = f"{sm['profit_factor']:.2f}" if sm['profit_factor'] != float("inf") else "inf"
            status = "GREEN" if sm["pnl"] > 0 else "RED"
            if sm["pnl"] > 0:
                green_count += 1
            print(f"  {sym:18s} | {sm['trades']:6d} | {sm['wins']:4d} | "
                  f"{sm['win_rate']*100:5.1f} | {pf_str:>8s} | {sm['pnl']:10.2f} | {status}")
        else:
            zero_trade_symbols.append(sym)
            print(f"  {sym:18s} | {0:6d} | {0:4d} | {0.0:5.1f} | {'n/a':>8s} | {0.0:10.2f} | ZERO")

    total_syms = len(symbols_list)
    print(f"\n  Green symbols: {green_count}/{total_syms} ({green_count/total_syms*100:.0f}%)")

    if zero_trade_symbols:
        print(f"  Zero-trade symbols: {zero_trade_symbols}")

    return {
        "trades": total, "pf": pf, "wr": win_rate, "acc": accuracy,
        "pnl": total_pnl, "sharpe": sharpe, "green": green_count,
        "total_sym": total_syms,
    }


# ═══════════════════════════════════════
# RUN
# ═══════════════════════════════════════

# Verify India data
valid_india = verify_data(india_config.SYMBOLS, fetch_india, clean_india,
                          india_config, "INDIA (20 symbols)")

# Verify USA data
valid_usa = verify_data(usa_config.SYMBOLS, fetch_usa, clean_usa,
                        usa_config, "USA (10 symbols)")

# Run India backtest
print("\n\nRunning India backtest on", len(valid_india), "symbols...")
regime_filter.clear_cache()
s_india = DivergenceRev(india_config)
e_india = BacktestEngine(s_india, india_config)
r_india = e_india.run(valid_india, fetch_india, clean_india)
india_stats = run_diagnostic("INDIA BACKTEST (EXPANDED)", r_india, india_config, valid_india)

# Run USA backtest
print("\n\nRunning USA backtest on", len(valid_usa), "symbols...")
regime_filter.clear_cache()
s_usa = DivergenceRev(usa_config)
e_usa = BacktestEngine(s_usa, usa_config)
r_usa = e_usa.run(valid_usa, fetch_usa, clean_usa)
usa_stats = run_diagnostic("USA BACKTEST (INDIVIDUAL STOCKS)", r_usa, usa_config, valid_usa)


# ═══════════════════════════════════════
# STEP 4 — Statistical Credibility
# ═══════════════════════════════════════

print()
print()
print("+" + "=" * 54 + "+")
print("|   PATH A RESULTS -- EXPANDED UNIVERSE              |")
print("+" + "=" * 54 + "+")
print(f"| INDIA ({india_stats['total_sym']} symbols){' ' * (38 - len(str(india_stats['total_sym'])))}|")
print(f"|   Total Trades    : {india_stats['trades']:<5d} (was 18)              |")
print(f"|   Profit Factor   : {india_stats['pf']:<5.2f} (was 1.15)             |")
print(f"|   Win Rate        : {india_stats['wr']:<5.1f}% (was 44.4%)           |")
print(f"|   Direction Acc   : {india_stats['acc']:<5.1f}% (was 44.4%)           |")
print(f"|   Green Symbols   : {india_stats['green']}/{india_stats['total_sym']}" +
      " " * (33 - len(f"{india_stats['green']}/{india_stats['total_sym']}")) + "|")
print(f"|   Net P&L         : {india_stats['pnl']:>10.2f}" +
      " " * (23 - len(f"{india_stats['pnl']:>10.2f}")) + "|")
print("+" + "-" * 54 + "+")
print(f"| USA ({usa_stats['total_sym']} individual stocks)" +
      " " * (33 - len(f"{usa_stats['total_sym']} individual stocks)")) + "|")
print(f"|   Total Trades    : {usa_stats['trades']:<5d} (was 23)              |")
print(f"|   Profit Factor   : {usa_stats['pf']:<5.2f} (was 0.16)             |")
print(f"|   Direction Acc   : {usa_stats['acc']:<5.1f}% (was 13%)             |")
print(f"|   Net P&L         : {usa_stats['pnl']:>10.2f}" +
      " " * (23 - len(f"{usa_stats['pnl']:>10.2f}")) + "|")
print("+" + "-" * 54 + "+")

# Statistical verdict
india_t = india_stats["trades"]
india_pf = india_stats["pf"]

if india_t >= 60 and india_pf >= 1.1:
    stat_verdict = "Edge credible -- statistically meaningful"
elif india_t >= 60 and india_pf >= 1.0:
    stat_verdict = "Edge marginal -- proceed to Phase 2 for confirmation"
elif india_t >= 60 and india_pf < 1.0:
    stat_verdict = "Edge lost at scale -- filters may be overfit to 5 stocks"
elif india_t < 60:
    stat_verdict = f"Insufficient trades ({india_t} < 60)"
else:
    stat_verdict = "Unknown"

print(f"| STATISTICAL VERDICT:                                |")
print(f"|   {stat_verdict:<52s}|")
print("+" + "-" * 54 + "+")

# Phase 1 conclusion
if india_pf >= 1.0 and india_t >= 30:
    phase1 = "Ready for Step 11"
elif india_pf >= 0.8:
    phase1 = "Marginal -- proceed with caution"
else:
    phase1 = "Needs more work"

print(f"| PHASE 1 CONCLUSION:                                |")
print(f"|   {phase1:<52s}|")
print("+" + "=" * 54 + "+")

# If insufficient trades, explain why
if india_t < 60:
    print(f"\n  NOTE: Only {india_t} trades generated from {india_stats['total_sym']} symbols.")
    print(f"  This strategy is highly selective with current filters:")
    print(f"    - Divergence detection (lookback={settings.DIV_LOOKBACK_CANDLES})")
    print(f"    - Volume > {settings.DIV_VOLUME_MULTIPLIER}x average")
    print(f"    - RSI {settings.DIV_RSI_LONG_MIN}-{settings.DIV_RSI_LONG_MAX} (long)")
    print(f"    - ADX must be falling")
    print(f"    - EMA200 distance >= {settings.MIN_EMA200_DISTANCE_PCT*100:.0f}%")
    print(f"    - Bull regime only (for longs)")
    print(f"  On daily bars, these conditions rarely align = few signals.")
    print(f"  15-min bars in Phase 2 will generate 10-20x more opportunities.")
