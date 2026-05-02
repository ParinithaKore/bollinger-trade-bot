"""
TradingBot v2.0 — entry point.

Usage:
    python main.py --mode backtest --market india      # Phase 1 backtest
    python main.py --mode backtest --market usa
    python main.py --mode backtest --market both
    python main.py --mode paper --market both          # Phase 2 paper trading
    python main.py --mode paper --market india
"""

import sys
import types
import argparse
import signal
import threading
import time

if "numba" not in sys.modules:
    m = types.ModuleType("numba")
    m.njit = lambda f=None, **kw: (lambda fn: fn) if f is None else f
    sys.modules["numba"] = m

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("main")

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from core import settings


# ═══════════════════════════════════════════════════════════
#  CONFIG INTEGRITY — runs before any bot starts
# ═══════════════════════════════════════════════════════════

def verify_config_integrity():
    """
    Compare live settings to approved research config.
    Halts if drift detected.

    Approved config produced: PF 1.82 (India), PF 1.73 (USA).
    Any deviation from these values means the live bot is not
    running the same logic that was validated in research.
    """
    approved = {
        "MOM_EMA_FAST":          9,
        "MOM_EMA_SLOW":          21,
        "MOM_EMA_MACRO":         200,
        "ATR_STOP_MULTIPLIER":   1.5,
        "ATR_TARGET_MULTIPLIER": 4.0,
        "ATR_TRAIL_MULTIPLIER":  2.5,
        "MOM_ADX_MIN":           0,       # disabled
        "BREAKEVEN_TRIGGER_MULT": 0,      # disabled
        "MOM_VOLUME_MULT":       1.2,
    }

    drift_found = False
    for key, expected in approved.items():
        actual = getattr(settings, key)
        if actual != expected:
            logger.error(
                "CONFIG DRIFT: %s expected=%s actual=%s",
                key, expected, actual,
            )
            drift_found = True

    if drift_found:
        logger.error(
            "CONFIG DRIFT DETECTED — halting bot. "
            "Fix settings.py to match approved research config."
        )
        sys.exit(1)
    else:
        logger.info(
            "Config integrity verified — live config matches research."
        )


# ═══════════════════════════════════════════════════════════
#  PHASE 1 — BACKTEST MODE
# ═══════════════════════════════════════════════════════════

def run_backtest(market_name: str):
    """Run Phase 1 backtest using momentum_daily strategy."""
    verify_config_integrity()

    from core.strategies.momentum_daily import MomentumDaily
    from core.backtesting.engine import BacktestEngine
    from core.backtesting.metrics import calculate_metrics, calculate_symbol_metrics
    from core.backtesting.report import generate_report, generate_combined_report
    from core.filters import regime_filter

    # Override settings for momentum_daily backtest
    settings.DATA_MODE = "backtest"
    settings.BACKTEST_TIMEFRAME = "1d"
    settings.MIN_REQUIRED_ROWS = 100
    settings.TREND_EMA_FAST = settings.MOM_EMA_FAST
    settings.TREND_EMA_SLOW = settings.MOM_EMA_SLOW

    def _run_market(name):
        if name == "india":
            from markets.india import config as mc
            from markets.india.data.fetcher import fetch_ohlcv as fetch_fn
            from markets.india.data.preprocessor import clean_ohlcv as clean_fn
        else:
            from markets.usa import config as mc
            from markets.usa.data.fetcher import fetch_ohlcv as fetch_fn
            from markets.usa.data.preprocessor import clean_ohlcv as clean_fn

        regime_filter.clear_cache()

        print(f"\n{'=' * 65}")
        print(f"  BACKTEST: {mc.EXCHANGE} ({mc.CURRENCY})")
        print(f"  Strategy: momentum_daily")
        print(f"  Symbols: {len(mc.SYMBOLS)}")
        print(f"  Period: {settings.BACKTEST_START} to {settings.BACKTEST_END}")
        print(f"{'=' * 65}")

        strategy = MomentumDaily(mc)
        engine = BacktestEngine(strategy, mc)
        result = engine.run(mc.SYMBOLS, fetch_fn, clean_fn)

        trades = result["trades"]
        if not trades:
            print("  No trades generated.")
            return result, mc

        metrics = calculate_metrics(result, mc)
        sym_metrics = calculate_symbol_metrics(result, mc)
        p = metrics["performance"]
        r = metrics["risk"]

        print(f"\n  Total Trades: {len(trades)}")
        print(f"  Profit Factor: {p['profit_factor']:.2f}")
        print(f"  Win Rate: {p['win_rate']*100:.1f}%")
        print(f"  Sharpe: {r['sharpe_ratio']:.2f}")
        print(f"  Max Drawdown: {r['max_drawdown_pct']*100:.2f}%")
        print(f"  Net P&L: {mc.CURRENCY_SYMBOL}{p['total_pnl']:,.2f}")

        print(f"\n  {'Symbol':12s} | {'Trades':>6s} | {'PF':>6s} | {'P&L':>10s}")
        print(f"  {'-' * 40}")
        for sym, sm in sym_metrics.items():
            pf_str = f"{sm['profit_factor']:.2f}" if sm["profit_factor"] != float("inf") else "inf"
            print(f"  {sym:12s} | {sm['trades']:6d} | {pf_str:>6s} | {mc.CURRENCY_SYMBOL}{sm['pnl']:>9,.2f}")

        pf = p["profit_factor"]
        verdict = "PASS" if pf > 1.3 else ("MARGINAL" if pf >= 1.0 else "FAIL")
        print(f"\n  VERDICT: {verdict} (PF={pf:.2f})")

        return result, mc

    print()
    print("=" * 65)
    print("  TradingBot v2.0 — Backtest")
    print(f"  Strategy: momentum_daily (EMA 9/21 + EMA200)")
    print(f"  ATR: stop=1.5 trail=2.5 tp=4.0 be=disabled")
    print(f"  Period: {settings.BACKTEST_START} to {settings.BACKTEST_END}")
    print("=" * 65)

    if market_name == "both":
        _run_market("india")
        _run_market("usa")
    else:
        _run_market(market_name)


# ═══════════════════════════════════════════════════════════
#  PHASE 2 — PAPER TRADING MODE
# ═══════════════════════════════════════════════════════════

def run_paper(market_name: str):
    """
    Run Phase 2 paper trading with all bots.

    Starts: data_bot, signal_bot, execution_bot, risk_bot,
            portfolio_bot, monitor_bot, alert_bot, dashboard_bot.
    """
    verify_config_integrity()

    from core.shared_state import state
    from bots.signal_bot import SignalBot
    from bots.execution_bot import ExecutionBot
    from bots.risk_bot import RiskBot
    from bots.portfolio_bot import PortfolioBot
    from bots.data_bot import DataBot
    from bots.monitor_bot import MonitorBot
    from bots.alert_bot import AlertBot
    from bots.dashboard_bot import DashboardBot

    settings.DATA_MODE = "paper"
    settings.TREND_EMA_FAST = settings.MOM_EMA_FAST
    settings.TREND_EMA_SLOW = settings.MOM_EMA_SLOW

    markets = [market_name] if market_name != "both" else ["india", "usa"]

    print()
    print("=" * 65)
    print("  TradingBot v2.0 — Paper Trading")
    print(f"  Strategy: momentum_daily (ACTIVE)")
    print(f"  Markets: {', '.join(m.upper() for m in markets)}")
    print(f"  Mode: paper (simulated orders)")
    print("=" * 65)

    # Start state snapshots
    state.start_snapshots()

    # Start dashboard (always)
    dashboard = DashboardBot(port=8080)
    dashboard.start()
    print(f"  Dashboard: http://localhost:8080")

    # Start alert bot
    alert = AlertBot()
    threading.Thread(target=alert.run_loop, args=(5,), daemon=True, name="alert-bot").start()

    # Start portfolio bot
    portfolio = PortfolioBot()
    threading.Thread(target=portfolio.run_loop, args=(60,), daemon=True, name="portfolio-bot").start()

    # Start monitor bot
    monitor = MonitorBot()
    threading.Thread(target=monitor.run_loop, args=(60,), daemon=True, name="monitor-bot").start()

    # Start per-market bots
    for market in markets:
        # Data bot — fetches live prices
        data_bot = DataBot(market)
        threading.Thread(
            target=data_bot.run_loop, args=(30,), daemon=True, name=f"data-{market}",
        ).start()

        # Execution bot — places orders
        exec_bot = ExecutionBot(market)
        threading.Thread(
            target=exec_bot.run_loop, args=(10,), daemon=True, name=f"exec-{market}",
        ).start()

        # Risk bot — monitors positions
        risk_bot = RiskBot(market)
        threading.Thread(
            target=risk_bot.run_loop, args=(30,), daemon=True, name=f"risk-{market}",
        ).start()

        # Signal bot — scans for signals (daily = longer interval)
        sig_bot = SignalBot(market)
        threading.Thread(
            target=sig_bot.run_loop, args=(300,), daemon=True, name=f"signal-{market}",
        ).start()

        print(f"  {market.upper()} bots started: data, signal, execution, risk")

    state.add_alert("info", f"Paper trading started — markets: {', '.join(markets)}", "main")
    print()
    print(f"  All bots running. Press Ctrl+C to stop.")
    print(f"  Dashboard: http://localhost:8080")
    print("=" * 65)

    # Block main thread until Ctrl+C
    shutdown = threading.Event()

    def handle_shutdown(signum, frame):
        print("\n  Shutting down...")
        state.add_alert("info", "Paper trading stopped", "main")
        state.stop_snapshots()
        dashboard.stop()
        shutdown.set()

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    shutdown.wait()
    print("  Shutdown complete.")


# ═══════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════

def run_upstox_auth():
    """Run Upstox OAuth flow to get a fresh access token."""
    from markets.india.broker.upstox_auth import run_auth_flow
    run_auth_flow()


def main():
    parser = argparse.ArgumentParser(description="TradingBot v2.0")
    parser.add_argument(
        "--mode", default="backtest", choices=["backtest", "paper", "auth"],
        help="Running mode: backtest (Phase 1), paper (Phase 2), or auth (Upstox login)",
    )
    parser.add_argument(
        "--market", default="both", choices=["india", "usa", "both"],
        help="Market(s) to trade: india, usa, or both",
    )
    args = parser.parse_args()

    if args.mode == "auth":
        run_upstox_auth()
    elif args.mode == "backtest":
        run_backtest(args.market)
    elif args.mode == "paper":
        run_paper(args.market)


if __name__ == "__main__":
    main()
