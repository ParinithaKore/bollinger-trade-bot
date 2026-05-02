"""
Dashboard bot — serves a REST API for the web dashboard.

Endpoints:
  GET /api/status     — Full system status (bots, positions, P&L)
  GET /api/positions  — Open positions for all markets
  GET /api/trades     — Recent trade history
  GET /api/portfolio  — Portfolio summary
  GET /api/prices     — Latest prices
  POST /api/halt      — Emergency halt
  POST /api/resume    — Resume trading

Uses Python's built-in http.server (no external dependencies).
"""

import json
import logging
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.shared_state import state
from bots.portfolio_bot import PortfolioBot

logger = logging.getLogger(__name__)

DASHBOARD_PORT = 8080


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler for dashboard API."""

    portfolio_bot = PortfolioBot()

    def do_GET(self):
        """Handle GET requests."""
        path = urlparse(self.path).path

        routes = {
            "/api/status": self._get_status,
            "/api/positions": self._get_positions,
            "/api/trades": self._get_trades,
            "/api/portfolio": self._get_portfolio,
            "/api/prices": self._get_prices,
            "/api/alerts": self._get_alerts,
            "/": self._get_dashboard,
        }

        handler = routes.get(path)
        if handler:
            handler()
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        """Handle POST requests."""
        path = urlparse(self.path).path

        if path == "/api/halt":
            state.halt("Dashboard manual halt")
            self._send_json({"status": "halted"})
        elif path == "/api/resume":
            state.resume()
            self._send_json({"status": "resumed"})
        elif path == "/api/reset-daily":
            self.portfolio_bot.daily_reset()
            self._send_json({"status": "reset"})
        else:
            self._send_json({"error": "Not found"}, 404)

    def _get_status(self):
        """Full system status."""
        full_state = state.get_full_state()
        self._send_json(full_state)

    def _get_positions(self):
        """Open positions."""
        result = {}
        for market in ("india", "usa"):
            result[market] = state.get_all_positions(market)
        self._send_json(result)

    def _get_trades(self):
        """Recent trade history."""
        full = state.get_full_state()
        self._send_json({"trades": full.get("orders", [])})

    def _get_portfolio(self):
        """Portfolio summary."""
        summary = self.portfolio_bot.get_portfolio_summary()
        self._send_json(summary)

    def _get_prices(self):
        """Latest prices."""
        self._send_json(state.get_all_prices())

    def _get_alerts(self):
        """Recent alerts."""
        full = state.get_full_state()
        # Return last 50 alerts
        alerts = full.get("alerts", [])[-50:]
        self._send_json({"alerts": alerts})

    def _get_dashboard(self):
        """Serve the HTML dashboard."""
        html_path = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
        if html_path.exists():
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html_path.read_bytes())
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<h1>TradingBot v2.0 Dashboard</h1>"
                             b"<p>Dashboard frontend not installed. Use /api/status for JSON API.</p>")

    def _send_json(self, data: dict | list, status: int = 200):
        """Send a JSON response with CORS headers."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, default=str).encode())

    def log_message(self, format, *args):
        """Suppress default access logs — use our logger instead."""
        logger.debug("Dashboard: %s", format % args)


class DashboardBot:
    """
    Runs the dashboard HTTP server.
    """

    def __init__(self, port: int = DASHBOARD_PORT):
        self.port = port
        self.bot_name = "dashboard"
        self.server = None
        logger.info("DashboardBot initialized (port=%d)", port)

    def start(self):
        """Start the dashboard server in a background thread."""
        self.server = HTTPServer(("0.0.0.0", self.port), DashboardHandler)
        thread = threading.Thread(
            target=self.server.serve_forever, daemon=True, name="dashboard-server",
        )
        thread.start()
        state.heartbeat(self.bot_name, f"serving on port {self.port}")
        logger.info("Dashboard server started on http://localhost:%d", self.port)

    def stop(self):
        """Stop the dashboard server."""
        if self.server:
            self.server.shutdown()
            logger.info("Dashboard server stopped")
