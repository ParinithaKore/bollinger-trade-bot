"""Pre-flight verification 3/5 — Risk manager functions."""

import sys
import types

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(level=logging.WARNING)

from core import settings
from core.risk.manager import (
    calculate_stop_loss,
    calculate_take_profit,
    calculate_trailing_stop,
    should_move_to_breakeven,
    calculate_position_size,
    check_daily_loss_limit,
)

checks = {}

print("=" * 65)
print("VERIFY_RISK — Risk Manager Functions")
print("=" * 65)

# ── SL/TP Math for Long ─────────────────────────────────────
entry = 100.0
atr = 2.0

sl_long = calculate_stop_loss(entry, atr, "long")
tp_long = calculate_take_profit(entry, atr, "long")
expected_sl_long = entry - (atr * settings.ATR_STOP_MULTIPLIER)  # 100 - 3.0 = 97.0
expected_tp_long = entry + (atr * settings.ATR_TARGET_MULTIPLIER)  # 100 + 5.0 = 105.0

checks["SL long correct"] = abs(sl_long - expected_sl_long) < 0.001
checks["TP long correct"] = abs(tp_long - expected_tp_long) < 0.001

print(f"\n  Long: entry={entry} atr={atr}")
print(f"    SL = {sl_long:.2f} (expected {expected_sl_long:.2f}) -> {'PASS' if checks['SL long correct'] else 'FAIL'}")
print(f"    TP = {tp_long:.2f} (expected {expected_tp_long:.2f}) -> {'PASS' if checks['TP long correct'] else 'FAIL'}")

# ── SL/TP Math for Short ────────────────────────────────────
sl_short = calculate_stop_loss(entry, atr, "short")
tp_short = calculate_take_profit(entry, atr, "short")
expected_sl_short = entry + (atr * settings.ATR_STOP_MULTIPLIER)  # 100 + 3.0 = 103.0
expected_tp_short = entry - (atr * settings.ATR_TARGET_MULTIPLIER)  # 100 - 5.0 = 95.0

checks["SL short correct"] = abs(sl_short - expected_sl_short) < 0.001
checks["TP short correct"] = abs(tp_short - expected_tp_short) < 0.001

print(f"\n  Short: entry={entry} atr={atr}")
print(f"    SL = {sl_short:.2f} (expected {expected_sl_short:.2f}) -> {'PASS' if checks['SL short correct'] else 'FAIL'}")
print(f"    TP = {tp_short:.2f} (expected {expected_tp_short:.2f}) -> {'PASS' if checks['TP short correct'] else 'FAIL'}")

# ── R:R Ratio ────────────────────────────────────────────────
risk = abs(entry - sl_long)
reward = abs(tp_long - entry)
rr_ratio = reward / risk
expected_rr = settings.ATR_TARGET_MULTIPLIER / settings.ATR_STOP_MULTIPLIER

checks["R:R ratio correct"] = abs(rr_ratio - expected_rr) < 0.01

print(f"\n  Risk:Reward Ratio")
print(f"    Risk   = {risk:.2f}")
print(f"    Reward = {reward:.2f}")
print(f"    R:R    = {rr_ratio:.2f} (expected {expected_rr:.2f}) -> {'PASS' if checks['R:R ratio correct'] else 'FAIL'}")

# ── Position Sizing ──────────────────────────────────────────
capital = 100000.0
pos_entry = 500.0
pos_sl = 490.0
risk_per_share = abs(pos_entry - pos_sl)  # 10.0
risk_amount = capital * settings.MAX_RISK_PER_TRADE_PCT  # 1000
expected_shares_risk = int(risk_amount / risk_per_share)  # 100

# Cap check: capital / MAX_OPEN_POSITIONS / entry = 100000/3/500 = 66
max_per_pos = capital / settings.MAX_OPEN_POSITIONS
max_shares_cap = int(max_per_pos / pos_entry)
expected_shares = min(expected_shares_risk, max_shares_cap)

shares = calculate_position_size(capital, pos_entry, pos_sl)

checks["position size correct"] = shares == expected_shares

print(f"\n  Position Sizing: capital={capital:.0f} entry={pos_entry:.0f} sl={pos_sl:.0f}")
print(f"    Risk per share  = {risk_per_share:.2f}")
print(f"    Risk amount     = {risk_amount:.2f}")
print(f"    Shares by risk  = {expected_shares_risk}")
print(f"    Shares by cap   = {max_shares_cap}")
print(f"    Final shares    = {shares} (expected {expected_shares}) -> {'PASS' if checks['position size correct'] else 'FAIL'}")

# ── Zero Risk Edge Case ─────────────────────────────────────
zero_shares = calculate_position_size(capital, 100.0, 100.0)
checks["zero risk returns 0"] = zero_shares == 0

print(f"\n  Zero Risk Edge Case")
print(f"    entry=100 sl=100 -> shares={zero_shares} -> {'PASS' if checks['zero risk returns 0'] else 'FAIL'}")

# ── Daily Loss Limit ────────────────────────────────────────
starting = 100000.0
# -2% loss (below threshold of 3%)
loss_2pct = check_daily_loss_limit(starting, starting * 0.98)
# -3% loss (at threshold)
loss_3pct = check_daily_loss_limit(starting, starting * 0.97)
# -4% loss (above threshold)
loss_4pct = check_daily_loss_limit(starting, starting * 0.96)

checks["daily loss -2% = no halt"] = loss_2pct is False
checks["daily loss -3% = halt"] = loss_3pct is True
checks["daily loss -4% = halt"] = loss_4pct is True

print(f"\n  Daily Loss Limit (threshold={settings.MAX_DAILY_LOSS_PCT*100:.0f}%)")
print(f"    -2% loss -> halt={loss_2pct} -> {'PASS' if not loss_2pct else 'FAIL'}")
print(f"    -3% loss -> halt={loss_3pct} -> {'PASS' if loss_3pct else 'FAIL'}")
print(f"    -4% loss -> halt={loss_4pct} -> {'PASS' if loss_4pct else 'FAIL'}")

# ── Trailing Stop Never Goes Backward ────────────────────────
print(f"\n  Trailing Stop (long)")
trail_atr = 2.0
# Start: stop at 95, peak at 100
ts1 = calculate_trailing_stop(95.0, 100.0, trail_atr, "long")
# Peak rises to 105 -> new stop should be higher
ts2 = calculate_trailing_stop(ts1, 105.0, trail_atr, "long")
# Peak drops to 102 -> stop must NOT go backward
ts3 = calculate_trailing_stop(ts2, 102.0, trail_atr, "long")

trail_never_back_long = ts2 >= ts1 and ts3 >= ts2
checks["trailing stop long never backward"] = trail_never_back_long

print(f"    peak=100 -> ts={ts1:.2f}")
print(f"    peak=105 -> ts={ts2:.2f} (>= {ts1:.2f}? {ts2 >= ts1})")
print(f"    peak=102 -> ts={ts3:.2f} (>= {ts2:.2f}? {ts3 >= ts2})")
print(f"    Never backward: {'PASS' if trail_never_back_long else 'FAIL'}")

print(f"\n  Trailing Stop (short)")
# Start: stop at 105, trough at 100
ts1s = calculate_trailing_stop(105.0, 100.0, trail_atr, "short")
# Trough drops to 95 -> stop should be lower
ts2s = calculate_trailing_stop(ts1s, 95.0, trail_atr, "short")
# Trough rises to 98 -> stop must NOT go up
ts3s = calculate_trailing_stop(ts2s, 98.0, trail_atr, "short")

trail_never_back_short = ts2s <= ts1s and ts3s <= ts2s
checks["trailing stop short never backward"] = trail_never_back_short

print(f"    trough=100 -> ts={ts1s:.2f}")
print(f"    trough=95  -> ts={ts2s:.2f} (<= {ts1s:.2f}? {ts2s <= ts1s})")
print(f"    trough=98  -> ts={ts3s:.2f} (<= {ts2s:.2f}? {ts3s <= ts2s})")
print(f"    Never backward: {'PASS' if trail_never_back_short else 'FAIL'}")

# ── Breakeven Trigger ────────────────────────────────────────
be_yes = should_move_to_breakeven(100.0, 102.5, 2.0, "long")  # profit 2.5 >= 2.0*1.0
be_no = should_move_to_breakeven(100.0, 101.0, 2.0, "long")   # profit 1.0 < 2.0*1.0

checks["breakeven triggers correctly"] = be_yes is True
checks["breakeven no false trigger"] = be_no is False

print(f"\n  Breakeven Trigger (ATR*{settings.BREAKEVEN_TRIGGER_MULT})")
print(f"    profit=2.5 (>= 2.0) -> triggered={be_yes} -> {'PASS' if be_yes else 'FAIL'}")
print(f"    profit=1.0 (< 2.0)  -> triggered={be_no}  -> {'PASS' if not be_no else 'FAIL'}")

# ── Summary ──────────────────────────────────────────────────
print()
print("=" * 65)
overall = all(checks.values())
for name, passed in checks.items():
    print(f"  {name:40s} : {'PASS' if passed else 'FAIL'}")
print(f"\n  VERIFY_RISK OVERALL: {'PASS' if overall else 'FAIL'}")
print("=" * 65)
