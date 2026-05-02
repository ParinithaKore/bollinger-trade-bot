"""Deep verification audit of backtesting engine — 7 audits."""

import sys
import types
import copy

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

import pandas as pd
import numpy as np

from core import settings
from core.strategies.divergence_rev import DivergenceRev
from core.backtesting.engine import BacktestEngine
from core.backtesting.metrics import calculate_metrics, calculate_atr_reach_rate
from core.filters import regime_filter
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.india.data.preprocessor import clean_ohlcv as clean_india
from core.indicators.technical import (
    calculate_rsi, calculate_ema, calculate_atr,
    calculate_volume_ma, detect_bullish_divergence,
    detect_bearish_divergence, calculate_adx,
)

# ── Save original settings ──────────────────────────────
ORIG = {k: getattr(settings, k) for k in dir(settings) if k.isupper()}

def reset_settings():
    for k, v in ORIG.items():
        setattr(settings, k, v)

audit_results = {}

# ═══════════════════════════════════════════════════════════
# Run baseline backtest first — collect trades + data
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  RUNNING BASELINE BACKTEST FOR AUDIT")
print("=" * 55)

settings.DATA_MODE = "backtest"
settings.BACKTEST_TIMEFRAME = "1d"
settings.BACKTEST_START = "2023-01-01"
settings.BACKTEST_END = "2026-01-01"
settings.REQUIRE_GREEN_CANDLE = False
settings.REQUIRE_EMA_RISING = False
settings.ADX_MUST_BE_FALLING = False
settings.MIN_EMA200_DISTANCE_PCT = 0.0
settings.ATR_STOP_MULTIPLIER = 1.5
settings.ATR_TARGET_MULTIPLIER = 2.5
settings.ATR_TRAIL_MULTIPLIER = 1.0
settings.BREAKEVEN_TRIGGER_MULT = 1.0

regime_filter.clear_cache()
strategy = DivergenceRev(india_config)
engine = BacktestEngine(strategy, india_config)

# We need access to symbol_data, so replicate engine.run partially
# First, fetch and prepare data
symbol_data = {}
errors = []
for sym in india_config.SYMBOLS:
    try:
        raw = fetch_india(sym, strategy.name, settings.BACKTEST_START, settings.BACKTEST_END, india_config)
        df = clean_india(raw, india_config)
        df = engine._add_indicators(df)
        symbol_data[sym] = df
    except Exception as e:
        errors.append(f"{sym}: {e}")

# Run actual backtest
regime_filter.clear_cache()
result = engine.run(india_config.SYMBOLS, fetch_india, clean_india)
trades = result["trades"]
print(f"  Baseline: {len(trades)} trades generated")

if len(trades) == 0:
    print("  NO TRADES — cannot audit. Check data/settings.")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════
# AUDIT 1 — Lookahead Bias Detection
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  AUDIT 1 — LOOKAHEAD BIAS DETECTION")
print("=" * 55)

lookahead_violations = 0
total_checked_1 = 0

for t in trades:
    sym = t["symbol"]
    if sym not in symbol_data:
        continue
    df = symbol_data[sym]

    entry_date = t["entry_date"]
    # Find bar index of entry
    if entry_date not in df.index:
        continue

    entry_idx = df.index.get_loc(entry_date)
    total_checked_1 += 1

    # The signal must have fired on a PREVIOUS bar.
    # With ENTRY_ON_SIGNAL_CLOSE=False, signal fires at bar[i],
    # entry fills at bar[i+1] open. So entry_idx should be > 0
    # and the signal bar should be entry_idx - 1.
    #
    # Check: can we reproduce the signal on bar[entry_idx - 1]?
    if entry_idx == 0:
        # Entry on first bar — no prior bar for signal
        lookahead_violations += 1
        print(f"  VIOLATION: {sym} entry on first bar (idx=0) at {entry_date}")
        continue

    signal_idx = entry_idx - 1
    signal = strategy.entry_signal(df, signal_idx)

    # Check fill price matches the open of entry bar
    actual_open = df["open"].iloc[entry_idx]

    # Signal should match trade direction (or at least not be "none")
    if signal == "none":
        # Signal might have fired earlier in the window,
        # or pending queue had it from a prior bar — not necessarily a violation.
        # But if ENTRY_ON_SIGNAL_CLOSE is False, signal MUST have fired at entry_idx-1.
        # Check a few bars back in case of pending delays
        found_signal = False
        for lookback in range(1, 4):
            check_idx = entry_idx - lookback
            if check_idx < 0:
                break
            sig = strategy.entry_signal(df, check_idx)
            if sig == t["direction"]:
                found_signal = True
                break
        if not found_signal:
            lookahead_violations += 1
            print(f"  VIOLATION: {sym} @ {entry_date} — no signal found on prior bars")

print(f"\n  Total trades checked : {total_checked_1}")
print(f"  Lookahead violations : {lookahead_violations}")
print(f"  Expected             : ZERO violations")
audit_results["audit1"] = "PASS" if lookahead_violations == 0 else "FAIL"


# ═══════════════════════════════════════════════════════════
# AUDIT 2 — Fill Price Accuracy
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  AUDIT 2 — FILL PRICE ACCURACY")
print("=" * 55)

price_mismatches = 0
max_deviation = 0.0
total_checked_2 = 0

for t in trades:
    sym = t["symbol"]
    if sym not in symbol_data:
        continue
    df = symbol_data[sym]

    entry_date = t["entry_date"]
    if entry_date not in df.index:
        continue

    entry_idx = df.index.get_loc(entry_date)
    actual_open = df["open"].iloc[entry_idx]
    trade_entry = t["entry_price"]

    # Entry price should be open ± slippage
    # Long: entry = open * (1 + SLIPPAGE_PCT)
    # Short: entry = open * (1 - SLIPPAGE_PCT)
    if t["direction"] == "long":
        expected_entry = actual_open * (1 + india_config.SLIPPAGE_PCT)
    else:
        expected_entry = actual_open * (1 - india_config.SLIPPAGE_PCT)

    diff = abs(trade_entry - expected_entry)
    pct_diff = (diff / actual_open) * 100 if actual_open > 0 else 0

    total_checked_2 += 1
    if pct_diff > max_deviation:
        max_deviation = pct_diff

    if pct_diff > 0.01:  # > 0.01% tolerance for floating point
        price_mismatches += 1
        print(f"  MISMATCH: {sym} @ {entry_date} | open={actual_open:.2f} "
              f"expected_entry={expected_entry:.2f} actual_entry={trade_entry:.2f} "
              f"diff={pct_diff:.4f}%")

print(f"\n  Total checked        : {total_checked_2}")
print(f"  Price mismatches     : {price_mismatches}")
print(f"  Max deviation found  : {max_deviation:.6f}%")
print(f"  Expected             : ZERO mismatches")
audit_results["audit2"] = "PASS" if price_mismatches == 0 else "FAIL"


# ═══════════════════════════════════════════════════════════
# AUDIT 3 — Indicator Isolation Test
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  AUDIT 3 — INDICATOR ISOLATION TEST")
print("=" * 55)

# Find first long trade
first_long = None
for t in trades:
    if t["direction"] == "long":
        first_long = t
        break

audit3_pass = True

if first_long:
    sym = first_long["symbol"]
    df = symbol_data[sym]
    entry_date = first_long["entry_date"]
    entry_idx = df.index.get_loc(entry_date)
    signal_idx = entry_idx - 1  # Signal bar

    bar = df.iloc[signal_idx]
    bar_date = df.index[signal_idx]

    print(f"\n  Analyzing signal bar for {sym}")
    print(f"  Bar date   : {bar_date}")
    print(f"  Close      : {bar['close']:.2f}")
    print(f"  RSI(14)    : {bar['rsi']:.2f}")
    print(f"  EMA(9)     : {bar['ema_fast']:.2f}")
    print(f"  EMA(21)    : {bar['ema_slow']:.2f}")
    print(f"  EMA(200)   : {bar['ema_macro']:.2f}")
    print(f"  ATR(14)    : {bar['atr']:.2f}")
    print(f"  Volume     : {bar['volume']:.0f}")
    print(f"  Volume MA  : {bar['volume_ma']:.0f}")
    print(f"  Bull Div   : {bar['bullish_div']}")

    # Check divergence window
    window_start = max(0, signal_idx - settings.DIV_SIGNAL_WINDOW + 1)
    bullish_in_window = df["bullish_div"].iloc[window_start:signal_idx + 1].any()
    print(f"  Bull Div (window): {bullish_in_window}")

    # Verify each condition
    print(f"\n  Entry condition verification:")

    # RSI in range
    rsi_ok = settings.DIV_RSI_LONG_MIN < bar["rsi"] < settings.DIV_RSI_LONG_MAX
    print(f"  RSI in range ({settings.DIV_RSI_LONG_MIN}-{settings.DIV_RSI_LONG_MAX})? "
          f"{'YES' if rsi_ok else 'NO'} (RSI={bar['rsi']:.2f})")

    # Volume
    vol_ratio = bar["volume"] / bar["volume_ma"] if bar["volume_ma"] > 0 else 0
    vol_ok = bar["volume"] > bar["volume_ma"] * settings.DIV_VOLUME_MULTIPLIER
    print(f"  Volume > {settings.DIV_VOLUME_MULTIPLIER}x avg? "
          f"{'YES' if vol_ok else 'NO'} (ratio={vol_ratio:.2f})")

    # Divergence
    div_ok = bullish_in_window
    print(f"  Divergence detected?   {'YES' if div_ok else 'NO'}")

    # Regime
    regime = regime_filter.get_regime(india_config, date=bar_date)
    regime_ok = regime == "bull"
    print(f"  Regime bullish?        {'YES' if regime_ok else 'NO'} (regime={regime})")

    # Reproduce signal
    reproduced = strategy.entry_signal(df, signal_idx)
    print(f"\n  Reproduced signal: {reproduced} (expected: long)")

    all_ok = rsi_ok and vol_ok and div_ok and regime_ok
    if not all_ok:
        print("  WARNING: Not all conditions are YES — signal may have fired")
        print("           due to window effect or filter bypass")
    if reproduced != "long":
        print("  MISMATCH: Cannot reproduce signal at signal bar!")
        audit3_pass = False
    else:
        print("  Signal successfully reproduced at signal bar")
else:
    print("  No long trades found — checking first trade of any direction")
    if trades:
        t = trades[0]
        print(f"  First trade: {t['symbol']} {t['direction']} @ {t['entry_date']}")
    audit3_pass = True  # Can't verify without long trade

audit_results["audit3"] = "PASS" if audit3_pass else "FAIL"


# ═══════════════════════════════════════════════════════════
# AUDIT 4 — Cost Verification
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  AUDIT 4 — COST VERIFICATION")
print("=" * 55)

# Pick 5 trades (first 5 or random sample)
sample_trades = trades[:5] if len(trades) >= 5 else trades
cost_mismatches = 0

print(f"\n  {'#':>3s} | {'Gross':>10s} | {'Calc Cost':>10s} | {'Log Cost':>10s} | {'Calc Net':>10s} | {'Log Net':>10s} | Match?")
print(f"  {'-' * 75}")

for i, t in enumerate(sample_trades):
    entry_price = t["entry_price"]
    exit_price = t["exit_price"]
    shares = t["shares"]
    direction = t["direction"]

    # Gross P&L
    if direction == "long":
        calc_gross = (exit_price - entry_price) * shares
    else:
        calc_gross = (entry_price - exit_price) * shares

    # Transaction costs on round trip
    entry_value = entry_price * shares
    exit_value = exit_price * shares
    calc_cost = (entry_value + exit_value) * india_config.TRANSACTION_COST_PCT

    # Note: slippage is already embedded in entry_price and exit_price
    # (applied during fill and close), so we don't add it separately.
    calc_net = calc_gross - calc_cost

    log_gross = t["gross_pnl"]
    log_cost = t["cost"]
    log_net = t["pnl_currency"]

    # Check match (tolerance: Rs. 1)
    gross_match = abs(calc_gross - log_gross) < 1.0
    cost_match = abs(calc_cost - log_cost) < 1.0
    net_match = abs(calc_net - log_net) < 1.0

    match = "YES" if (gross_match and cost_match and net_match) else "NO"
    if match == "NO":
        cost_mismatches += 1

    print(f"  {i+1:3d} | {calc_gross:10.2f} | {calc_cost:10.2f} | {log_cost:10.2f} | "
          f"{calc_net:10.2f} | {log_net:10.2f} | {match}")

print(f"\n  Cost mismatches: {cost_mismatches} / {len(sample_trades)}")
audit_results["audit4"] = "PASS" if cost_mismatches == 0 else "FAIL"


# ═══════════════════════════════════════════════════════════
# AUDIT 5 — Best vs Worst Trade Analysis
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  AUDIT 5 — BEST vs WORST TRADE ANALYSIS")
print("=" * 55)

sorted_by_pnl = sorted(trades, key=lambda t: t["pnl_pct"], reverse=True)

def print_trade_details(trade_list, label):
    print(f"\n  {label}:")
    print(f"  {'Entry Date':>22s} | {'Sym':>12s} | {'Dir':>5s} | {'RSI':>6s} | "
          f"{'EMA9>21':>7s} | {'P>E200':>7s} | {'Exit':>15s} | {'P&L%':>8s}")
    print(f"  {'-' * 95}")

    for t in trade_list:
        sym = t["symbol"]
        if sym not in symbol_data:
            continue
        df = symbol_data[sym]
        entry_date = t["entry_date"]
        if entry_date not in df.index:
            continue

        entry_idx = df.index.get_loc(entry_date)
        signal_idx = entry_idx - 1 if entry_idx > 0 else entry_idx
        bar = df.iloc[signal_idx]

        rsi_val = f"{bar['rsi']:.1f}" if pd.notna(bar['rsi']) else "N/A"
        ema9_gt_21 = "YES" if bar['ema_fast'] > bar['ema_slow'] else "NO"
        price_gt_200 = "YES" if bar['close'] > bar['ema_macro'] else "NO"

        print(f"  {str(entry_date):>22s} | {sym:>12s} | {t['direction']:>5s} | "
              f"{rsi_val:>6s} | {ema9_gt_21:>7s} | {price_gt_200:>7s} | "
              f"{t['exit_reason']:>15s} | {t['pnl_pct']*100:>7.2f}%")

best_10 = sorted_by_pnl[:10]
worst_10 = sorted_by_pnl[-10:]

print_trade_details(best_10, "TOP 10 TRADES (best P&L)")
print_trade_details(worst_10, "BOTTOM 10 TRADES (worst P&L)")

# Analyze signal quality difference
best_rsis = []
worst_rsis = []
for t in best_10:
    sym = t["symbol"]
    if sym in symbol_data:
        df = symbol_data[sym]
        if t["entry_date"] in df.index:
            idx = df.index.get_loc(t["entry_date"])
            sig_idx = idx - 1 if idx > 0 else idx
            r = df["rsi"].iloc[sig_idx]
            if pd.notna(r):
                best_rsis.append(r)

for t in worst_10:
    sym = t["symbol"]
    if sym in symbol_data:
        df = symbol_data[sym]
        if t["entry_date"] in df.index:
            idx = df.index.get_loc(t["entry_date"])
            sig_idx = idx - 1 if idx > 0 else idx
            r = df["rsi"].iloc[sig_idx]
            if pd.notna(r):
                worst_rsis.append(r)

avg_best_rsi = np.mean(best_rsis) if best_rsis else 0
avg_worst_rsi = np.mean(worst_rsis) if worst_rsis else 0

print(f"\n  Avg RSI at entry (best 10) : {avg_best_rsi:.1f}")
print(f"  Avg RSI at entry (worst 10): {avg_worst_rsi:.1f}")

rsi_diff = abs(avg_best_rsi - avg_worst_rsi)
if rsi_diff < 3:
    print(f"  RSI difference: {rsi_diff:.1f} — NO discriminating power")
    print(f"  -> Signal is essentially random entry")
    audit_results["audit5"] = "FAIL"
else:
    print(f"  RSI difference: {rsi_diff:.1f} -- signal has some discrimination")
    audit_results["audit5"] = "PASS"


# ═══════════════════════════════════════════════════════════
# AUDIT 6 — Walk Forward Sanity Check
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  AUDIT 6 — WALK FORWARD SANITY CHECK")
print("=" * 55)

periods = [
    ("Period 1", "2023-01-01", "2023-12-31"),
    ("Period 2", "2024-01-01", "2024-12-31"),
    ("Period 3", "2025-01-01", "2025-12-31"),
]

period_pfs = []

for label, start, end in periods:
    settings.BACKTEST_START = start
    settings.BACKTEST_END = end
    settings.DATA_MODE = "backtest"
    settings.BACKTEST_TIMEFRAME = "1d"
    settings.REQUIRE_GREEN_CANDLE = False
    settings.REQUIRE_EMA_RISING = False
    settings.ADX_MUST_BE_FALLING = False
    settings.MIN_EMA200_DISTANCE_PCT = 0.0

    regime_filter.clear_cache()
    strat = DivergenceRev(india_config)
    eng = BacktestEngine(strat, india_config)
    res = eng.run(india_config.SYMBOLS, fetch_india, clean_india)

    n_trades = len(res["trades"])
    if n_trades > 0:
        m = calculate_metrics(res, india_config)
        pf = m["performance"]["profit_factor"]
        wr = m["performance"]["win_rate"]
    else:
        pf = 0.0
        wr = 0.0

    period_pfs.append(pf)
    print(f"  {label} ({start} to {end}): {n_trades:3d} trades | WR={wr*100:.1f}% | PF={pf:.4f}")

# Check consistency
if len(period_pfs) == 3 and all(pf > 0 for pf in period_pfs):
    max_pf = max(period_pfs)
    min_pf = min(period_pfs)
    ratio = max_pf / min_pf if min_pf > 0 else float("inf")
    consistent = ratio < 5.0  # Within 5x of each other
else:
    consistent = False

print(f"\n  Period 1 PF : {period_pfs[0]:.4f}")
print(f"  Period 2 PF : {period_pfs[1]:.4f}")
print(f"  Period 3 PF : {period_pfs[2]:.4f}")
print(f"  Consistent? : {'YES' if consistent else 'NO'}")
audit_results["audit6"] = "PASS" if consistent else "FAIL"


# ═══════════════════════════════════════════════════════════
# AUDIT 7 — Zero Trade Sanity Check
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  AUDIT 7 — ZERO TRADE SANITY CHECK")
print("=" * 55)

# Test A: Maximum possible signals (widest filters)
settings.BACKTEST_START = "2023-01-01"
settings.BACKTEST_END = "2026-01-01"
settings.DATA_MODE = "backtest"
settings.BACKTEST_TIMEFRAME = "1d"
settings.DIV_RSI_LONG_MIN = 0
settings.DIV_RSI_LONG_MAX = 100
settings.DIV_RSI_SHORT_MIN = 0
settings.DIV_RSI_SHORT_MAX = 100
settings.DIV_VOLUME_MULTIPLIER = 0.0
settings.ADX_MUST_BE_FALLING = False
settings.MIN_EMA200_DISTANCE_PCT = 0.0
settings.REQUIRE_GREEN_CANDLE = False
settings.REQUIRE_EMA_RISING = False

regime_filter.clear_cache()
strat_max = DivergenceRev(india_config)
eng_max = BacktestEngine(strat_max, india_config)
res_max = eng_max.run(india_config.SYMBOLS, fetch_india, clean_india)
max_trades = len(res_max["trades"])

print(f"\n  Test A — Maximum signals (all filters off):")
print(f"    Trades generated: {max_trades}")
print(f"    Expected: much higher than normal ({len(trades)})")

# Test B: Impossible strict conditions (RSI must be exactly 50±1)
reset_settings()
settings.BACKTEST_START = "2023-01-01"
settings.BACKTEST_END = "2026-01-01"
settings.DATA_MODE = "backtest"
settings.BACKTEST_TIMEFRAME = "1d"
settings.DIV_RSI_LONG_MIN = 49
settings.DIV_RSI_LONG_MAX = 51
settings.DIV_RSI_SHORT_MIN = 49
settings.DIV_RSI_SHORT_MAX = 51
settings.REQUIRE_GREEN_CANDLE = False
settings.REQUIRE_EMA_RISING = False
settings.ADX_MUST_BE_FALLING = False
settings.MIN_EMA200_DISTANCE_PCT = 0.0

regime_filter.clear_cache()
strat_zero = DivergenceRev(india_config)
eng_zero = BacktestEngine(strat_zero, india_config)
res_zero = eng_zero.run(india_config.SYMBOLS, fetch_india, clean_india)
zero_trades = len(res_zero["trades"])

print(f"\n  Test B — Impossible strict (RSI must be 49-51):")
print(f"    Trades generated: {zero_trades}")
print(f"    Expected: ZERO or very few")

audit7_pass = (max_trades > len(trades)) and (zero_trades <= 5)
if max_trades <= len(trades):
    print(f"    PROBLEM: Max signals ({max_trades}) not higher than normal ({len(trades)})")
if zero_trades > 5:
    print(f"    PROBLEM: Strict filter still generated {zero_trades} trades")

audit_results["audit7"] = "PASS" if audit7_pass else "FAIL"


# ═══════════════════════════════════════════════════════════
# FINAL AUDIT REPORT
# ═══════════════════════════════════════════════════════════
reset_settings()

print("\n")
print("╔" + "═" * 41 + "╗")
print("║  DEEP AUDIT RESULTS                    ║")
print("╠" + "═" * 41 + "╣")
print(f"║  AUDIT 1 Lookahead    : {audit_results.get('audit1', '???'):>4s}            ║")
print(f"║  AUDIT 2 Fill prices  : {audit_results.get('audit2', '???'):>4s}            ║")
print(f"║  AUDIT 3 Signal logic : {audit_results.get('audit3', '???'):>4s}            ║")
print(f"║  AUDIT 4 Costs        : {audit_results.get('audit4', '???'):>4s}            ║")
print(f"║  AUDIT 5 Best/Worst   : {audit_results.get('audit5', '???'):>4s}            ║")
print(f"║  AUDIT 6 Walk forward : {audit_results.get('audit6', '???'):>4s}            ║")
print(f"║  AUDIT 7 Zero trades  : {audit_results.get('audit7', '???'):>4s}            ║")
print("╠" + "═" * 41 + "╣")

all_pass = all(v == "PASS" for v in audit_results.values())
engine_ok = audit_results.get("audit1") == "PASS" and audit_results.get("audit2") == "PASS" and audit_results.get("audit4") == "PASS"
strategy_edge = audit_results.get("audit5") == "PASS" and audit_results.get("audit6") == "PASS"

print(f"║  Engine trustworthy?  : {'YES' if engine_ok else 'NO'}               ║")
print(f"║  Strategy has edge?   : {'YES' if strategy_edge else 'NO'}               ║")
print("╚" + "═" * 41 + "╝")
print()
