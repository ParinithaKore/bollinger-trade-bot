"""
Backtesting metrics — calculates performance, risk, and trade statistics.

Takes the result dict from BacktestEngine.run() and produces a comprehensive
metrics dict. All thresholds from core.settings — ZERO hardcoded numbers.
"""

import logging
from collections import defaultdict

import pandas as pd
import numpy as np

from core import settings

logger = logging.getLogger(__name__)


def calculate_metrics(result: dict, market_config) -> dict:
    """
    Calculate full metrics from a backtest result.

    Args:
        result: Dict returned by BacktestEngine.run().
        market_config: Market configuration module.

    Returns:
        Dict with keys: performance, risk, trade_stats, exit_breakdown,
        monthly, thresholds.
    """
    trades = result["trades"]
    equity_curve = result.get("equity_curve", [])
    initial_capital = market_config.INITIAL_CAPITAL

    # ── Performance Metrics ──────────────────────────────────
    total_trades = len(trades)
    wins = [t for t in trades if t["pnl_currency"] > 0]
    losses = [t for t in trades if t["pnl_currency"] <= 0]
    win_count = len(wins)
    loss_count = len(losses)

    total_pnl = sum(t["pnl_currency"] for t in trades)
    total_pnl_pct = total_pnl / initial_capital if initial_capital > 0 else 0.0

    win_rate = win_count / total_trades if total_trades > 0 else 0.0

    gross_wins = sum(t["pnl_currency"] for t in wins)
    gross_losses = abs(sum(t["pnl_currency"] for t in losses))
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")

    avg_win = gross_wins / win_count if win_count > 0 else 0.0
    avg_loss = gross_losses / loss_count if loss_count > 0 else 0.0
    avg_rr_realized = avg_win / avg_loss if avg_loss > 0 else float("inf")

    performance = {
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "avg_rr_realized": avg_rr_realized,
        "gross_wins": gross_wins,
        "gross_losses": gross_losses,
        "total_costs": result.get("total_costs", 0.0),
    }

    # ── Risk Metrics ─────────────────────────────────────────
    max_dd_pct, max_dd_duration, dd_start, dd_end = _calculate_drawdown(
        equity_curve, initial_capital,
    )

    sharpe = _calculate_sharpe(equity_curve, initial_capital)
    sortino = _calculate_sortino(equity_curve, initial_capital)

    risk = {
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_duration": max_dd_duration,
        "drawdown_start": dd_start,
        "drawdown_end": dd_end,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
    }

    # ── Trade Statistics ─────────────────────────────────────
    long_trades = [t for t in trades if t["direction"] == "long"]
    short_trades = [t for t in trades if t["direction"] == "short"]

    hold_days = []
    for t in trades:
        entry = pd.Timestamp(t["entry_date"])
        exit_ = pd.Timestamp(t["exit_date"])
        hold_days.append((exit_ - entry).days)

    avg_hold = sum(hold_days) / len(hold_days) if hold_days else 0.0

    pnl_list = [t["pnl_currency"] for t in trades]
    best_trade = max(pnl_list) if pnl_list else 0.0
    worst_trade = min(pnl_list) if pnl_list else 0.0

    consec_wins, consec_losses = _consecutive_streaks(trades)

    trade_stats = {
        "total_trades": total_trades,
        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "winning_trades": win_count,
        "losing_trades": loss_count,
        "avg_hold_days": avg_hold,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "consecutive_wins": consec_wins,
        "consecutive_losses": consec_losses,
    }

    # ── Exit Breakdown ───────────────────────────────────────
    exit_counts = defaultdict(int)
    for t in trades:
        exit_counts[t["exit_reason"]] += 1

    exit_breakdown = {}
    for reason, count in sorted(exit_counts.items()):
        exit_breakdown[reason] = {
            "count": count,
            "pct": count / total_trades * 100 if total_trades > 0 else 0.0,
        }

    # ── Monthly Breakdown ────────────────────────────────────
    monthly = _calculate_monthly(trades)

    # ── Threshold Pass/Fail ──────────────────────────────────
    thresholds = _check_thresholds(performance, risk, trade_stats)

    return {
        "performance": performance,
        "risk": risk,
        "trade_stats": trade_stats,
        "exit_breakdown": exit_breakdown,
        "monthly": monthly,
        "thresholds": thresholds,
    }


def calculate_symbol_metrics(result: dict, market_config) -> dict:
    """
    Calculate per-symbol metrics.

    Args:
        result: Dict returned by BacktestEngine.run().
        market_config: Market configuration module.

    Returns:
        Dict keyed by symbol, each value a dict with:
          trades, wins, losses, pnl, win_rate, profit_factor, avg_hold_days.
    """
    trades = result["trades"]
    symbols = sorted(set(t["symbol"] for t in trades))

    symbol_metrics = {}
    for sym in symbols:
        sym_trades = [t for t in trades if t["symbol"] == sym]
        total = len(sym_trades)
        wins = [t for t in sym_trades if t["pnl_currency"] > 0]
        losses = [t for t in sym_trades if t["pnl_currency"] <= 0]
        pnl = sum(t["pnl_currency"] for t in sym_trades)

        gross_w = sum(t["pnl_currency"] for t in wins)
        gross_l = abs(sum(t["pnl_currency"] for t in losses))

        hold_days = []
        for t in sym_trades:
            entry = pd.Timestamp(t["entry_date"])
            exit_ = pd.Timestamp(t["exit_date"])
            hold_days.append((exit_ - entry).days)

        symbol_metrics[sym] = {
            "trades": total,
            "wins": len(wins),
            "losses": len(losses),
            "pnl": pnl,
            "win_rate": len(wins) / total if total > 0 else 0.0,
            "profit_factor": gross_w / gross_l if gross_l > 0 else float("inf"),
            "avg_hold_days": sum(hold_days) / len(hold_days) if hold_days else 0.0,
        }

    return symbol_metrics


# ── Diagnostic Functions ─────────────────────────────────────


def calculate_early_exit_rate(trades: list) -> dict:
    """
    What % of trades die within first 3 bars?
    High early exit = intraday noise sensitivity.
    Target: < 30% dying in first 3 bars.
    """
    total = len(trades)
    if total == 0:
        return {}

    died_bar_1 = sum(1 for t in trades if t["candles_held"] <= 1)
    died_bar_2 = sum(1 for t in trades if t["candles_held"] <= 2)
    died_bar_3 = sum(1 for t in trades if t["candles_held"] <= 3)

    return {
        "died_within_1_bar": died_bar_1,
        "died_within_2_bars": died_bar_2,
        "died_within_3_bars": died_bar_3,
        "pct_dead_3_bars": round(died_bar_3 / total * 100, 1),
    }


def calculate_atr_reach_rate(trades: list) -> dict:
    """
    What % of trades reached +1 ATR profit before any adverse exit?

    Low reach rate = entries are wrong direction.
    High reach rate = entries correct, exit geometry matters.
    Target: > 40% reaching +1 ATR.
    """
    total = len(trades)
    if total == 0:
        return {}

    reached_1_atr = sum(
        1 for t in trades
        if t.get("max_favorable_excursion", 0)
        >= t.get("atr_at_entry", float("inf"))
    )

    return {
        "reached_1_atr_count": reached_1_atr,
        "reached_1_atr_pct": round(reached_1_atr / total * 100, 1),
    }


def calculate_avg_hold_bars(trades: list) -> dict:
    """
    Average hold time in bars — winners vs losers.

    winners_hold >> losers_hold = good (let winners run)
    losers_hold  >= winners_hold = bad  (cutting winners)
    """
    winners = [t for t in trades if t["pnl_currency"] > 0]
    losers = [t for t in trades if t["pnl_currency"] <= 0]

    avg_all = sum(t["candles_held"] for t in trades) / len(trades) if trades else 0
    avg_winners = sum(t["candles_held"] for t in winners) / len(winners) if winners else 0
    avg_losers = sum(t["candles_held"] for t in losers) / len(losers) if losers else 0

    return {
        "avg_hold_all_bars": round(avg_all, 1),
        "avg_hold_winners_bars": round(avg_winners, 1),
        "avg_hold_losers_bars": round(avg_losers, 1),
        "winners_hold_longer": avg_winners > avg_losers,
    }


def calculate_daily_halt_rate(trades: list, total_sessions: int) -> dict:
    """
    How often does daily loss limit trigger?

    Target: < 10% of sessions hitting daily halt.
    If > 20% = strategy too aggressive for intraday.
    """
    halt_days = len(set(
        pd.Timestamp(t["entry_date"]).date()
        for t in trades
        if t.get("exit_reason") == "daily_halt"
    ))

    return {
        "daily_halt_sessions": halt_days,
        "daily_halt_pct": round(halt_days / total_sessions * 100, 1)
        if total_sessions > 0 else 0,
    }


# ── Internal helpers ─────────────────────────────────────────


def _calculate_drawdown(
    equity_curve: list,
    initial_capital: float,
) -> tuple:
    """
    Calculate max drawdown percentage and duration from equity curve.

    Returns:
        (max_dd_pct, max_dd_duration_days, dd_start_date, dd_end_date)
    """
    if not equity_curve:
        return 0.0, 0, None, None

    dates = [e[0] for e in equity_curve]
    values = [e[1] for e in equity_curve]

    peak = values[0]
    max_dd = 0.0
    dd_start = dates[0]
    dd_end = dates[0]
    current_peak_date = dates[0]
    worst_start = dates[0]
    worst_end = dates[0]

    for i in range(len(values)):
        if values[i] >= peak:
            peak = values[i]
            current_peak_date = dates[i]

        dd = (peak - values[i]) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
            worst_start = current_peak_date
            worst_end = dates[i]

    if worst_start and worst_end:
        duration = (pd.Timestamp(worst_end) - pd.Timestamp(worst_start)).days
    else:
        duration = 0

    return max_dd, duration, worst_start, worst_end


def _calculate_sharpe(
    equity_curve: list,
    initial_capital: float,
) -> float:
    """
    Calculate annualized Sharpe ratio from equity curve daily returns.

    Sharpe = (mean_daily_return - rf_daily) / std_daily_return * sqrt(252)
    """
    if len(equity_curve) < 2:
        return 0.0

    values = [e[1] for e in equity_curve]
    returns = []
    for i in range(1, len(values)):
        if values[i - 1] > 0:
            returns.append((values[i] - values[i - 1]) / values[i - 1])

    if not returns or len(returns) < 2:
        return 0.0

    mean_ret = np.mean(returns)
    std_ret = np.std(returns, ddof=1)

    if std_ret == 0:
        return 0.0

    rf_daily = settings.RISK_FREE_RATE / settings.ANNUALIZATION_FACTOR
    sharpe = (mean_ret - rf_daily) / std_ret * np.sqrt(settings.ANNUALIZATION_FACTOR)

    return float(sharpe)


def _calculate_sortino(
    equity_curve: list,
    initial_capital: float,
) -> float:
    """
    Calculate annualized Sortino ratio from equity curve daily returns.

    Sortino = (mean_daily_return - rf_daily) / downside_std * sqrt(252)
    Only negative returns count toward downside deviation.
    """
    if len(equity_curve) < 2:
        return 0.0

    values = [e[1] for e in equity_curve]
    returns = []
    for i in range(1, len(values)):
        if values[i - 1] > 0:
            returns.append((values[i] - values[i - 1]) / values[i - 1])

    if not returns or len(returns) < 2:
        return 0.0

    mean_ret = np.mean(returns)
    rf_daily = settings.RISK_FREE_RATE / settings.ANNUALIZATION_FACTOR
    negative_returns = [r for r in returns if r < 0]

    if not negative_returns:
        return float("inf") if mean_ret > rf_daily else 0.0

    downside_std = np.std(negative_returns, ddof=1)
    if downside_std == 0:
        return 0.0

    sortino = (mean_ret - rf_daily) / downside_std * np.sqrt(settings.ANNUALIZATION_FACTOR)

    return float(sortino)


def _consecutive_streaks(trades: list) -> tuple:
    """
    Calculate max consecutive wins and losses.

    Returns:
        (max_consecutive_wins, max_consecutive_losses)
    """
    if not trades:
        return 0, 0

    max_wins = 0
    max_losses = 0
    current_wins = 0
    current_losses = 0

    for t in trades:
        if t["pnl_currency"] > 0:
            current_wins += 1
            current_losses = 0
            max_wins = max(max_wins, current_wins)
        else:
            current_losses += 1
            current_wins = 0
            max_losses = max(max_losses, current_losses)

    return max_wins, max_losses


def _calculate_monthly(trades: list) -> dict:
    """
    Calculate monthly P&L breakdown.

    Initializes all months from BACKTEST_START to BACKTEST_END to 0.0,
    then fills in actual P&L from trades (based on exit_date month).

    Returns:
        Dict with keys: months (dict of YYYY-MM -> pnl),
        green_count, red_count, flat_count.
    """
    # Initialize all months to 0.0
    start = pd.Timestamp(settings.BACKTEST_START)
    end = pd.Timestamp(settings.BACKTEST_END)
    months = {}
    current = start.replace(day=1)
    while current < end:
        key = current.strftime("%Y-%m")
        months[key] = 0.0
        current += pd.DateOffset(months=1)

    # Fill in actual P&L
    for t in trades:
        exit_date = pd.Timestamp(t["exit_date"])
        key = exit_date.strftime("%Y-%m")
        if key in months:
            months[key] += t["pnl_currency"]

    green = sum(1 for v in months.values() if v > 0)
    red = sum(1 for v in months.values() if v < 0)
    flat = sum(1 for v in months.values() if v == 0)

    return {
        "months": months,
        "green_count": green,
        "red_count": red,
        "flat_count": flat,
    }


def _check_thresholds(
    performance: dict,
    risk: dict,
    trade_stats: dict,
) -> dict:
    """
    Check metrics against pass/fail thresholds from settings.

    Returns:
        Dict with threshold name -> {value, threshold, passed}.
    """
    checks = {}

    checks["win_rate"] = {
        "value": performance["win_rate"],
        "threshold": settings.MIN_WIN_RATE,
        "passed": performance["win_rate"] >= settings.MIN_WIN_RATE,
    }

    pf = performance["profit_factor"]
    checks["profit_factor"] = {
        "value": pf,
        "threshold": settings.MIN_PROFIT_FACTOR,
        "passed": pf >= settings.MIN_PROFIT_FACTOR,
    }

    checks["max_drawdown"] = {
        "value": risk["max_drawdown_pct"],
        "threshold": settings.MAX_ALLOWED_DRAWDOWN,
        "passed": risk["max_drawdown_pct"] <= settings.MAX_ALLOWED_DRAWDOWN,
    }

    checks["sharpe_ratio"] = {
        "value": risk["sharpe_ratio"],
        "threshold": settings.MIN_SHARPE_RATIO,
        "passed": risk["sharpe_ratio"] >= settings.MIN_SHARPE_RATIO,
    }

    checks["total_trades"] = {
        "value": trade_stats["total_trades"],
        "threshold": settings.MIN_TOTAL_TRADES,
        "passed": trade_stats["total_trades"] >= settings.MIN_TOTAL_TRADES,
    }

    return checks
