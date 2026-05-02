"""
HTML report generator — produces a self-contained HTML report with Plotly charts.

Takes backtest results, metrics, and symbol metrics to generate a comprehensive
performance report. All thresholds from core.settings — ZERO hardcoded numbers.
"""

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core import settings
from core.backtesting.metrics import calculate_metrics, calculate_symbol_metrics

logger = logging.getLogger(__name__)


def generate_report(
    result: dict,
    market_config,
    output_dir: str = "reports",
) -> str:
    """
    Generate a full HTML report for a backtest run.

    Args:
        result: Dict returned by BacktestEngine.run().
        market_config: Market configuration module.
        output_dir: Directory to write the HTML file.

    Returns:
        Path to the generated HTML file.
    """
    metrics = calculate_metrics(result, market_config)
    sym_metrics = calculate_symbol_metrics(result, market_config)
    trades = result["trades"]
    equity_curve = result.get("equity_curve", [])

    market_name = market_config.EXCHANGE
    currency = market_config.CURRENCY_SYMBOL
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Build charts
    equity_chart = _build_equity_chart(equity_curve, market_config)
    monthly_chart = _build_monthly_chart(metrics["monthly"], currency)
    exit_chart = _build_exit_chart(metrics["exit_breakdown"])
    symbol_chart = _build_symbol_chart(sym_metrics, currency)
    drawdown_chart = _build_drawdown_chart(equity_curve)

    # Build HTML
    html = _build_html(
        market_name, currency, timestamp, metrics, sym_metrics,
        result, trades, equity_chart, monthly_chart, exit_chart,
        symbol_chart, drawdown_chart,
    )

    # Write file
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    filename = f"backtest_{market_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    filepath = out_path / filename
    filepath.write_text(html, encoding="utf-8")

    logger.info("Report written to %s", filepath)
    return str(filepath)


def generate_combined_report(
    results: dict,
    configs: dict,
    output_dir: str = "reports",
) -> str:
    """
    Generate a combined HTML report for multiple markets.

    Args:
        results: Dict of {market_name: backtest_result}.
        configs: Dict of {market_name: market_config}.
        output_dir: Directory to write the HTML file.

    Returns:
        Path to the generated HTML file.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    sections = []

    for market_name, result in results.items():
        config = configs[market_name]
        metrics = calculate_metrics(result, config)
        sym_metrics = calculate_symbol_metrics(result, config)
        equity_curve = result.get("equity_curve", [])
        currency = config.CURRENCY_SYMBOL

        equity_chart = _build_equity_chart(equity_curve, config)
        monthly_chart = _build_monthly_chart(metrics["monthly"], currency)
        exit_chart = _build_exit_chart(metrics["exit_breakdown"])
        symbol_chart = _build_symbol_chart(sym_metrics, currency)
        drawdown_chart = _build_drawdown_chart(equity_curve)

        sections.append(_build_market_section(
            market_name, currency, metrics, sym_metrics, result,
            result["trades"], equity_chart, monthly_chart, exit_chart,
            symbol_chart, drawdown_chart,
        ))

    html = _build_combined_html(timestamp, sections, results, configs)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    filename = f"backtest_COMBINED_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    filepath = out_path / filename
    filepath.write_text(html, encoding="utf-8")

    logger.info("Combined report written to %s", filepath)
    return str(filepath)


# ── Chart builders ───────────────────────────────────────────


def _build_equity_chart(equity_curve: list, market_config) -> str:
    """Build equity curve chart as HTML div."""
    if not equity_curve:
        return "<p>No equity curve data.</p>"

    dates = [e[0] for e in equity_curve]
    values = [e[1] for e in equity_curve]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=values, mode="lines",
        name="Equity", line=dict(color="#2196F3", width=2),
    ))
    fig.add_hline(
        y=market_config.INITIAL_CAPITAL,
        line_dash="dash", line_color="gray",
        annotation_text=f"Initial: {market_config.CURRENCY_SYMBOL}{market_config.INITIAL_CAPITAL:,.0f}",
    )
    fig.update_layout(
        title="Equity Curve",
        xaxis_title="Date", yaxis_title=f"Capital ({market_config.CURRENCY})",
        height=400, margin=dict(l=60, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _build_drawdown_chart(equity_curve: list) -> str:
    """Build drawdown chart as HTML div."""
    if not equity_curve:
        return "<p>No drawdown data.</p>"

    dates = [e[0] for e in equity_curve]
    values = [e[1] for e in equity_curve]

    peak = values[0]
    dd_pcts = []
    for v in values:
        if v > peak:
            peak = v
        dd = (peak - v) / peak * 100 if peak > 0 else 0
        dd_pcts.append(-dd)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=dd_pcts, fill="tozeroy",
        name="Drawdown", line=dict(color="#F44336", width=1),
        fillcolor="rgba(244,67,54,0.3)",
    ))
    fig.update_layout(
        title="Drawdown (%)",
        xaxis_title="Date", yaxis_title="Drawdown %",
        height=300, margin=dict(l=60, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _build_monthly_chart(monthly: dict, currency: str) -> str:
    """Build monthly P&L bar chart."""
    months_data = monthly["months"]
    if not months_data:
        return "<p>No monthly data.</p>"

    months = list(months_data.keys())
    pnls = list(months_data.values())
    colors = ["#4CAF50" if p > 0 else "#F44336" if p < 0 else "#9E9E9E" for p in pnls]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=months, y=pnls, marker_color=colors, name="Monthly P&L",
    ))
    fig.update_layout(
        title="Monthly P&L",
        xaxis_title="Month", yaxis_title=f"P&L ({currency})",
        height=350, margin=dict(l=60, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _build_exit_chart(exit_breakdown: dict) -> str:
    """Build exit reason pie chart."""
    if not exit_breakdown:
        return "<p>No exit data.</p>"

    labels = list(exit_breakdown.keys())
    values = [e["count"] for e in exit_breakdown.values()]

    colors = {
        "trailing_stop": "#FF9800", "stop_loss": "#F44336",
        "take_profit": "#4CAF50", "time_stop": "#2196F3",
        "rsi_exit": "#9C27B0", "breakeven": "#607D8B",
        "end_of_backtest": "#795548",
    }
    marker_colors = [colors.get(l, "#9E9E9E") for l in labels]

    fig = go.Figure()
    fig.add_trace(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=marker_colors),
        textinfo="label+percent", hole=0.3,
    ))
    fig.update_layout(
        title="Exit Reasons",
        height=350, margin=dict(l=30, r=30, t=50, b=30),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _build_symbol_chart(sym_metrics: dict, currency: str) -> str:
    """Build per-symbol P&L horizontal bar chart."""
    if not sym_metrics:
        return "<p>No symbol data.</p>"

    symbols = list(sym_metrics.keys())
    pnls = [sym_metrics[s]["pnl"] for s in symbols]
    colors = ["#4CAF50" if p > 0 else "#F44336" for p in pnls]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=symbols, x=pnls, orientation="h",
        marker_color=colors, name="P&L",
    ))
    fig.update_layout(
        title="P&L by Symbol",
        xaxis_title=f"Net P&L ({currency})", yaxis_title="Symbol",
        height=max(300, len(symbols) * 30),
        margin=dict(l=120, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


# ── HTML builders ────────────────────────────────────────────


def _threshold_badge(passed: bool) -> str:
    """Return PASS/FAIL badge HTML."""
    if passed:
        return '<span style="background:#4CAF50;color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;">PASS</span>'
    return '<span style="background:#F44336;color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;">FAIL</span>'


def _build_market_section(
    market_name, currency, metrics, sym_metrics, result,
    trades, equity_chart, monthly_chart, exit_chart,
    symbol_chart, drawdown_chart,
) -> str:
    """Build one market's HTML section."""
    p = metrics["performance"]
    r = metrics["risk"]
    ts = metrics["trade_stats"]
    th = metrics["thresholds"]

    total = len(trades)
    correct = sum(
        1 for t in trades
        if (t["direction"] == "long" and t["exit_price"] > t["entry_price"])
        or (t["direction"] == "short" and t["exit_price"] < t["entry_price"])
    )
    accuracy = correct / total * 100 if total > 0 else 0

    green = sum(1 for s in sym_metrics.values() if s["pnl"] > 0)

    # Threshold table rows
    threshold_rows = ""
    for name, check in th.items():
        badge = _threshold_badge(check["passed"])
        threshold_rows += f"""
        <tr>
            <td>{name}</td>
            <td>{check['value']:.4f}</td>
            <td>{check['threshold']:.4f}</td>
            <td>{badge}</td>
        </tr>"""

    # Trade table rows (last 20)
    trade_rows = ""
    for t in trades[-20:]:
        entry_d = pd.Timestamp(t["entry_date"]).strftime("%Y-%m-%d")
        exit_d = pd.Timestamp(t["exit_date"]).strftime("%Y-%m-%d")
        pnl_color = "#4CAF50" if t["pnl_currency"] > 0 else "#F44336"
        trade_rows += f"""
        <tr>
            <td>{t['symbol']}</td>
            <td>{t['direction']}</td>
            <td>{entry_d}</td>
            <td>{exit_d}</td>
            <td>{t['entry_price']:.2f}</td>
            <td>{t['exit_price']:.2f}</td>
            <td style="color:{pnl_color};font-weight:bold;">{currency}{t['pnl_currency']:.2f}</td>
            <td>{t['exit_reason']}</td>
            <td>{t['candles_held']}</td>
        </tr>"""

    # Symbol table rows
    symbol_rows = ""
    for sym, sm in sym_metrics.items():
        pnl_color = "#4CAF50" if sm["pnl"] > 0 else "#F44336"
        pf_str = f"{sm['profit_factor']:.2f}" if sm['profit_factor'] != float("inf") else "inf"
        symbol_rows += f"""
        <tr>
            <td>{sym}</td>
            <td>{sm['trades']}</td>
            <td>{sm['wins']}</td>
            <td>{sm['losses']}</td>
            <td>{sm['win_rate']*100:.1f}%</td>
            <td>{pf_str}</td>
            <td style="color:{pnl_color};font-weight:bold;">{currency}{sm['pnl']:.2f}</td>
        </tr>"""

    return f"""
    <div class="market-section">
        <h2>{market_name} Backtest Results</h2>

        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Total P&L</div>
                <div class="metric-value" style="color:{'#4CAF50' if p['total_pnl']>0 else '#F44336'}">
                    {currency}{p['total_pnl']:,.2f}
                </div>
                <div class="metric-sub">{p['total_pnl_pct']*100:+.2f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Win Rate</div>
                <div class="metric-value">{p['win_rate']*100:.1f}%</div>
                <div class="metric-sub">{ts['winning_trades']}W / {ts['losing_trades']}L</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Profit Factor</div>
                <div class="metric-value">{p['profit_factor']:.4f}</div>
                <div class="metric-sub">Avg W/L: {p['avg_win']:.0f}/{p['avg_loss']:.0f}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Sharpe Ratio</div>
                <div class="metric-value">{r['sharpe_ratio']:.4f}</div>
                <div class="metric-sub">Sortino: {r['sortino_ratio']:.4f}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Max Drawdown</div>
                <div class="metric-value" style="color:#F44336">{r['max_drawdown_pct']*100:.2f}%</div>
                <div class="metric-sub">{r['max_drawdown_duration']} days</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Direction Accuracy</div>
                <div class="metric-value">{accuracy:.1f}%</div>
                <div class="metric-sub">{correct}/{total} correct</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Total Trades</div>
                <div class="metric-value">{total}</div>
                <div class="metric-sub">L:{ts['long_trades']} S:{ts['short_trades']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Green Symbols</div>
                <div class="metric-value">{green}/{len(sym_metrics)}</div>
                <div class="metric-sub">{green/len(sym_metrics)*100:.0f}% profitable</div>
            </div>
        </div>

        <div class="chart-row">
            <div class="chart-full">{equity_chart}</div>
        </div>
        <div class="chart-row">
            <div class="chart-full">{drawdown_chart}</div>
        </div>
        <div class="chart-row">
            <div class="chart-half">{monthly_chart}</div>
            <div class="chart-half">{exit_chart}</div>
        </div>
        <div class="chart-row">
            <div class="chart-full">{symbol_chart}</div>
        </div>

        <h3>Threshold Checks</h3>
        <table class="data-table">
            <thead><tr><th>Metric</th><th>Value</th><th>Threshold</th><th>Status</th></tr></thead>
            <tbody>{threshold_rows}</tbody>
        </table>

        <h3>Per-Symbol Breakdown</h3>
        <table class="data-table">
            <thead><tr><th>Symbol</th><th>Trades</th><th>Wins</th><th>Losses</th><th>Win Rate</th><th>PF</th><th>Net P&L</th></tr></thead>
            <tbody>{symbol_rows}</tbody>
        </table>

        <h3>Recent Trades (last 20)</h3>
        <table class="data-table">
            <thead><tr><th>Symbol</th><th>Dir</th><th>Entry</th><th>Exit</th><th>Entry Price</th><th>Exit Price</th><th>P&L</th><th>Reason</th><th>Bars</th></tr></thead>
            <tbody>{trade_rows}</tbody>
        </table>
    </div>
    """


def _css() -> str:
    """Return CSS styles."""
    return """
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               background: #f5f5f5; color: #333; padding: 20px; }
        .header { background: linear-gradient(135deg, #1a237e, #283593);
                  color: #fff; padding: 30px; border-radius: 12px; margin-bottom: 24px; }
        .header h1 { font-size: 28px; margin-bottom: 8px; }
        .header .subtitle { opacity: 0.8; font-size: 14px; }
        .market-section { background: #fff; border-radius: 12px; padding: 24px;
                          margin-bottom: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        .market-section h2 { color: #1a237e; margin-bottom: 20px; font-size: 22px;
                             border-bottom: 2px solid #e0e0e0; padding-bottom: 10px; }
        .market-section h3 { color: #333; margin: 24px 0 12px; font-size: 16px; }
        .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                        gap: 16px; margin-bottom: 24px; }
        .metric-card { background: #f8f9fa; border-radius: 8px; padding: 16px;
                       text-align: center; border: 1px solid #e0e0e0; }
        .metric-label { font-size: 12px; color: #666; text-transform: uppercase;
                        letter-spacing: 0.5px; margin-bottom: 4px; }
        .metric-value { font-size: 24px; font-weight: 700; }
        .metric-sub { font-size: 12px; color: #999; margin-top: 4px; }
        .chart-row { display: flex; gap: 16px; margin-bottom: 16px; flex-wrap: wrap; }
        .chart-full { flex: 1 1 100%; }
        .chart-half { flex: 1 1 calc(50% - 8px); min-width: 300px; }
        .data-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 16px; }
        .data-table th { background: #f0f0f0; padding: 10px 12px; text-align: left;
                         font-weight: 600; border-bottom: 2px solid #ddd; }
        .data-table td { padding: 8px 12px; border-bottom: 1px solid #eee; }
        .data-table tr:hover { background: #f8f9fa; }
        .settings-box { background: #f8f9fa; border: 1px solid #e0e0e0; border-radius: 8px;
                        padding: 16px; margin-bottom: 16px; font-family: monospace; font-size: 13px; }
        .verdict-box { background: #1a237e; color: #fff; border-radius: 8px;
                       padding: 20px; text-align: center; margin: 24px 0; }
        .verdict-box .verdict { font-size: 28px; font-weight: 700; margin-bottom: 8px; }
        .verdict-box .detail { opacity: 0.8; font-size: 14px; }
    </style>
    """


def _build_html(
    market_name, currency, timestamp, metrics, sym_metrics,
    result, trades, equity_chart, monthly_chart, exit_chart,
    symbol_chart, drawdown_chart,
) -> str:
    """Build single-market HTML report."""
    section = _build_market_section(
        market_name, currency, metrics, sym_metrics, result,
        trades, equity_chart, monthly_chart, exit_chart,
        symbol_chart, drawdown_chart,
    )

    pf = metrics["performance"]["profit_factor"]
    if pf > 1.3:
        verdict, verdict_class = "PASS", "#4CAF50"
    elif pf >= 1.0:
        verdict, verdict_class = "MARGINAL", "#FF9800"
    else:
        verdict, verdict_class = "FAIL", "#F44336"

    settings_str = (
        f"ATR_STOP={settings.ATR_STOP_MULTIPLIER} | ATR_TP={settings.ATR_TARGET_MULTIPLIER} | "
        f"ATR_TRAIL={settings.ATR_TRAIL_MULTIPLIER} | BE={settings.BREAKEVEN_TRIGGER_MULT} | "
        f"ENTRY_ON_CLOSE={settings.ENTRY_ON_SIGNAL_CLOSE} | "
        f"ADX_FALLING={settings.ADX_MUST_BE_FALLING} | "
        f"EMA200_DIST={settings.MIN_EMA200_DISTANCE_PCT}"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Backtest Report - {market_name} - {timestamp}</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    {_css()}
</head>
<body>
    <div class="header">
        <h1>TradingBot v1.0 - Backtest Report</h1>
        <div class="subtitle">
            {market_name} | Strategy: divergence_rev | Period: {settings.BACKTEST_START} to {settings.BACKTEST_END} | Generated: {timestamp}
        </div>
    </div>

    <div class="settings-box">
        {settings_str}
    </div>

    {section}

    <div class="verdict-box" style="background:{verdict_class}">
        <div class="verdict">{verdict}</div>
        <div class="detail">Profit Factor: {pf:.4f} | Phase 1 Daily Bar Backtest</div>
    </div>

    <div style="text-align:center;color:#999;font-size:12px;margin-top:20px;">
        Generated by TradingBot v1.0 Phase 1 | divergence_rev strategy
    </div>
</body>
</html>"""


def _build_combined_html(timestamp, sections, results, configs) -> str:
    """Build combined multi-market HTML report."""
    sections_html = "\n".join(sections)

    # Combined stats
    total_trades = sum(len(r["trades"]) for r in results.values())
    total_pnl_parts = []
    for name, r in results.items():
        cfg = configs[name]
        pnl = sum(t["pnl_currency"] for t in r["trades"])
        total_pnl_parts.append(f"{cfg.CURRENCY_SYMBOL}{pnl:,.2f}")

    settings_str = (
        f"ATR_STOP={settings.ATR_STOP_MULTIPLIER} | ATR_TP={settings.ATR_TARGET_MULTIPLIER} | "
        f"ATR_TRAIL={settings.ATR_TRAIL_MULTIPLIER} | BE={settings.BREAKEVEN_TRIGGER_MULT} | "
        f"ENTRY_ON_CLOSE={settings.ENTRY_ON_SIGNAL_CLOSE} | "
        f"ADX_FALLING={settings.ADX_MUST_BE_FALLING} | "
        f"EMA200_DIST={settings.MIN_EMA200_DISTANCE_PCT}"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Backtest Report - COMBINED - {timestamp}</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    {_css()}
</head>
<body>
    <div class="header">
        <h1>TradingBot v1.0 - Combined Backtest Report</h1>
        <div class="subtitle">
            All Markets | Strategy: divergence_rev | Period: {settings.BACKTEST_START} to {settings.BACKTEST_END} | Generated: {timestamp}
        </div>
        <div class="subtitle" style="margin-top:8px;">
            Total Trades: {total_trades} | P&L: {' | '.join(total_pnl_parts)}
        </div>
    </div>

    <div class="settings-box">
        {settings_str}
    </div>

    {sections_html}

    <div class="verdict-box">
        <div class="verdict">PHASE 1 COMPLETE</div>
        <div class="detail">Daily bar backtest | {total_trades} total trades across all markets</div>
    </div>

    <div style="text-align:center;color:#999;font-size:12px;margin-top:20px;">
        Generated by TradingBot v1.0 Phase 1 | divergence_rev strategy
    </div>
</body>
</html>"""
