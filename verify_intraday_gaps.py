"""
Intraday Gap Integrity Check — verify 15-min data quality for all symbols.

Runs 5 checks per symbol:
  1. Bar count per session
  2. First bar time
  3. Last bar time
  4. Intra-session gaps (> 15 min)
  5. Overnight bars

Fetches India (Upstox v3) and USA (Alpaca) data.
"""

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

from datetime import datetime, timedelta, time as dt_time
from collections import defaultdict

import pandas as pd

from core import settings
from markets.india import config as india_config
from markets.india.data.fetcher import fetch_ohlcv as fetch_india
from markets.usa import config as usa_config
from markets.usa.data.fetcher import fetch_ohlcv as fetch_usa


# ── Market-specific expectations ──────────────────────────────

MARKET_SPECS = {
    "india": {
        "config": india_config,
        "fetch_fn": fetch_india,
        "symbols": india_config.SYMBOLS,
        "expected_first": dt_time(9, 15),    # Upstox first bar is 09:15
        "expected_last": dt_time(15, 15),
        "min_bars": 23,
        "max_bars": 26,
        "session_start_hour": 9,
        "session_start_minute": 14,
        "session_end_hour": 15,
        "session_end_minute": 30,
        "early_close_days": getattr(settings, "SPECIAL_SESSION_DAYS_INDIA", []),
        "tz_label": "IST",
    },
    "usa": {
        "config": usa_config,
        "fetch_fn": fetch_usa,
        "symbols": usa_config.SYMBOLS,
        "expected_first": dt_time(9, 30),    # Alpaca first bar is 09:30
        "expected_last": dt_time(16, 0),     # Alpaca includes 16:00 close bar
        "min_bars": 23,
        "max_bars": 27,
        "session_start_hour": 9,
        "session_start_minute": 29,
        "session_end_hour": 16,
        "session_end_minute": 0,
        "early_close_days": settings.EARLY_CLOSE_DAYS_USA,
        "tz_label": "EST",
    },
}


def _group_by_session(df: pd.DataFrame) -> dict:
    """Group bars by trading date. Returns {date: DataFrame}."""
    sessions = defaultdict(list)
    for idx in df.index:
        sessions[idx.date()].append(idx)
    return {d: df.loc[timestamps] for d, timestamps in sessions.items()}


def _check_partial_bar(bar, avg_volume: float) -> bool:
    """Return True if bar looks like a partial bar (volume < 10% avg)."""
    if avg_volume <= 0:
        return False
    return bar["volume"] < avg_volume * 0.10


def run_checks(symbol: str, df: pd.DataFrame, spec: dict) -> dict:
    """
    Run all 5 integrity checks on a symbol's 15-min data.

    Returns dict with results for each check.
    """
    sessions = _group_by_session(df)
    avg_volume = df["volume"].mean()

    early_close_set = set(
        datetime.strptime(d, "%Y-%m-%d").date()
        for d in spec["early_close_days"]
    )

    total_sessions = len(sessions)
    issues = {
        "wrong_bar_count": [],      # (date, count)
        "wrong_first_bar": [],      # (date, actual_time)
        "wrong_last_bar": [],       # (date, actual_time)
        "intra_gaps": [],           # (date, from_time, to_time, gap_minutes)
        "overnight_bars": [],       # (datetime,)
        "partial_first": [],        # (date, volume, avg)
        "sessions_total": total_sessions,
    }

    for session_date, session_df in sorted(sessions.items()):
        times = session_df.index.sort_values()
        bar_count = len(times)
        is_early_close = session_date in early_close_set

        # CHECK 1 — Bar count
        if not is_early_close:
            if bar_count < spec["min_bars"] or bar_count > spec["max_bars"]:
                issues["wrong_bar_count"].append((session_date, bar_count))

        # CHECK 2 — First bar time
        first_time = times[0].time()
        if first_time != spec["expected_first"]:
            issues["wrong_first_bar"].append((session_date, first_time))

        # CHECK 3 — Last bar time
        last_time = times[-1].time()
        # Allow some flexibility for last bar (exact match or within range)
        if not is_early_close:
            expected_last = spec["expected_last"]
            if last_time != expected_last:
                issues["wrong_last_bar"].append((session_date, last_time))

        # CHECK 4 — Intra-session gaps
        for j in range(1, len(times)):
            gap = (times[j] - times[j - 1]).total_seconds() / 60
            if gap > 15:
                issues["intra_gaps"].append((
                    session_date,
                    times[j - 1].strftime("%H:%M"),
                    times[j].strftime("%H:%M"),
                    int(gap),
                ))

        # CHECK 5 — Overnight bars
        for t in times:
            h, m = t.hour, t.minute
            # Before session start or after session end
            if (h < spec["session_start_hour"] or
                (h == spec["session_start_hour"] and m < spec["session_start_minute"])):
                issues["overnight_bars"].append(t)
            if (h > spec["session_end_hour"] or
                (h == spec["session_end_hour"] and m > spec["session_end_minute"])):
                issues["overnight_bars"].append(t)

        # Partial bar check
        if len(session_df) > 0:
            first_bar = session_df.iloc[0]
            if _check_partial_bar(first_bar, avg_volume):
                issues["partial_first"].append((
                    session_date,
                    int(first_bar["volume"]),
                    int(avg_volume),
                ))

    return issues


def print_symbol_report(symbol: str, issues: dict):
    """Print detailed report for one symbol."""
    total = issues["sessions_total"]
    problem_dates = set()
    for d, _ in issues["wrong_bar_count"]:
        problem_dates.add(d)
    for d, _ in issues["wrong_first_bar"]:
        problem_dates.add(d)
    for d, _ in issues["wrong_last_bar"]:
        problem_dates.add(d)
    for d, *_ in issues["intra_gaps"]:
        problem_dates.add(d)

    perfect = total - len(problem_dates)
    pct_perfect = perfect / total * 100 if total > 0 else 0

    print(f"\nSymbol: {symbol}")
    print("-" * 50)
    print(f"Total sessions     : {total}")
    print(f"Perfect sessions   : {perfect}  ({pct_perfect:.1f}%)")
    print(f"Sessions with issues: {len(problem_dates)}   ({100 - pct_perfect:.1f}%)")

    # CHECK 1
    print(f"\nCHECK 1 -- Wrong bar count:")
    if issues["wrong_bar_count"]:
        for d, count in issues["wrong_bar_count"][:10]:
            print(f"  {d}: {count} bars")
        if len(issues["wrong_bar_count"]) > 10:
            print(f"  ... and {len(issues['wrong_bar_count']) - 10} more")
    else:
        print("  NONE")

    # CHECK 2
    print(f"\nCHECK 2 -- Wrong first bar:")
    if issues["wrong_first_bar"]:
        for d, t in issues["wrong_first_bar"][:10]:
            print(f"  {d}: first bar = {t}")
        if len(issues["wrong_first_bar"]) > 10:
            print(f"  ... and {len(issues['wrong_first_bar']) - 10} more")
    else:
        print("  NONE")

    # CHECK 3
    print(f"\nCHECK 3 -- Wrong last bar:")
    if issues["wrong_last_bar"]:
        for d, t in issues["wrong_last_bar"][:10]:
            print(f"  {d}: last bar = {t}")
        if len(issues["wrong_last_bar"]) > 10:
            print(f"  ... and {len(issues['wrong_last_bar']) - 10} more")
    else:
        print("  NONE")

    # CHECK 4
    print(f"\nCHECK 4 -- Intra-session gaps:")
    if issues["intra_gaps"]:
        for d, fr, to, gap_min in issues["intra_gaps"][:10]:
            label = "CRITICAL" if gap_min > 15 else "minor"
            print(f"  {d} {fr}->{to}: {gap_min}min gap <- {label}")
        if len(issues["intra_gaps"]) > 10:
            print(f"  ... and {len(issues['intra_gaps']) - 10} more")
    else:
        print("  NONE")

    # CHECK 5
    print(f"\nCHECK 5 -- Overnight bars:")
    if issues["overnight_bars"]:
        for t in issues["overnight_bars"][:10]:
            print(f"  {t}")
        if len(issues["overnight_bars"]) > 10:
            print(f"  ... and {len(issues['overnight_bars']) - 10} more")
    else:
        print("  NONE")

    # Partial bars
    if issues["partial_first"]:
        print(f"\nPARTIAL BAR WARNING:")
        for d, vol, avg in issues["partial_first"][:5]:
            print(f"  {d}: first bar vol={vol} (avg={avg}, {vol/avg*100:.1f}%)")

    # Verdict
    critical_gaps = len(issues["intra_gaps"])
    if critical_gaps == 0 and not issues["overnight_bars"]:
        print(f"\nVERDICT: CLEAN")
    elif critical_gaps > 0:
        print(f"\nVERDICT: WARNING -- {critical_gaps} intra-session gaps found")
        print("         These will corrupt ATR calculation on those days.")
    elif issues["overnight_bars"]:
        print(f"\nVERDICT: WARNING -- {len(issues['overnight_bars'])} overnight bars found")

    print("-" * 50)

    return {
        "symbol": symbol,
        "sessions": total,
        "gaps": critical_gaps,
        "overnight": len(issues["overnight_bars"]),
        "wrong_count": len(issues["wrong_bar_count"]),
        "wrong_first": len(issues["wrong_first_bar"]),
        "wrong_last": len(issues["wrong_last_bar"]),
    }


# ═══════════════════════════════════════
# MAIN
# ═══════════════════════════════════════

end_date = datetime.now().strftime("%Y-%m-%d")
start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

print()
print("=" * 55)
print("  INTRADAY GAP INTEGRITY CHECK")
print(f"  Period: {start_date} to {end_date}")
print(f"  Mode: {settings.DATA_MODE} | Timeframe: 15m")
print("=" * 55)

all_summaries = {"india": [], "usa": []}
total_critical = {"india": 0, "usa": 0}

# ── INDIA ─────────────────────────────────────────────────
print(f"\n{'=' * 55}")
print(f"  INDIA -- {len(india_config.SYMBOLS)} symbols via Upstox v3")
print(f"{'=' * 55}")

spec_india = MARKET_SPECS["india"]
for sym in spec_india["symbols"]:
    print(f"\n  Fetching {sym}...", end=" ", flush=True)
    df = spec_india["fetch_fn"](sym, "divergence_rev", start_date, end_date, spec_india["config"])
    if df.empty:
        print(f"NO DATA")
        all_summaries["india"].append({"symbol": sym, "sessions": 0, "gaps": 0,
                                        "overnight": 0, "wrong_count": 0,
                                        "wrong_first": 0, "wrong_last": 0})
        continue
    print(f"{len(df)} rows")

    issues = run_checks(sym, df, spec_india)
    summary = print_symbol_report(sym, issues)
    all_summaries["india"].append(summary)
    total_critical["india"] += summary["gaps"]

# ── USA ───────────────────────────────────────────────────
print(f"\n{'=' * 55}")
print(f"  USA -- {len(usa_config.SYMBOLS)} symbols via Alpaca")
print(f"{'=' * 55}")

spec_usa = MARKET_SPECS["usa"]
for sym in spec_usa["symbols"]:
    print(f"\n  Fetching {sym}...", end=" ", flush=True)
    df = spec_usa["fetch_fn"](sym, "divergence_rev", start_date, end_date, spec_usa["config"])
    if df.empty:
        print(f"NO DATA")
        all_summaries["usa"].append({"symbol": sym, "sessions": 0, "gaps": 0,
                                      "overnight": 0, "wrong_count": 0,
                                      "wrong_first": 0, "wrong_last": 0})
        continue
    print(f"{len(df)} rows")

    issues = run_checks(sym, df, spec_usa)
    summary = print_symbol_report(sym, issues)
    all_summaries["usa"].append(summary)
    total_critical["usa"] += summary["gaps"]


# ═══════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════

print()
print()
w = 47
print("+" + "=" * w + "+")
print("|  INTRADAY GAP INTEGRITY SUMMARY" + " " * (w - 33) + "|")
print("+" + "=" * w + "+")
print("|  INDIA" + " " * (w - 7) + "|")
for s in all_summaries["india"]:
    line = f"  {s['symbol']:18s}: {s['sessions']:3d} sessions, {s['gaps']:2d} gaps"
    print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")
print("|  USA" + " " * (w - 5) + "|")
for s in all_summaries["usa"]:
    line = f"  {s['symbol']:18s}: {s['sessions']:3d} sessions, {s['gaps']:2d} gaps"
    print(f"|{line}{' ' * (w - len(line))}|")
print("+" + "-" * w + "+")

line_i = f"  India : {total_critical['india']} total"
line_u = f"  USA   : {total_critical['usa']} total"
print(f"|  Critical gaps (>15min inside session):" + " " * (w - 41) + "|")
print(f"|{line_i}{' ' * (w - len(line_i))}|")
print(f"|{line_u}{' ' * (w - len(line_u))}|")
print("+" + "-" * w + "+")

total_gaps = total_critical["india"] + total_critical["usa"]
print("|  VERDICT:" + " " * (w - 10) + "|")
if total_gaps == 0:
    verdict = "  CLEAN -- proceed to Step 4"
else:
    verdict = f"  GAPS FOUND ({total_gaps}) -- fix before Step 4"
print(f"|{verdict}{' ' * (w - len(verdict))}|")
print("+" + "=" * w + "+")
print()

if total_gaps == 0:
    print("Gap integrity verified -- ready for Step 4")
else:
    print(f"WARNING: {total_gaps} critical intra-session gaps found.")
    print("Auto-fix will be applied in preprocessor before Step 4.")
