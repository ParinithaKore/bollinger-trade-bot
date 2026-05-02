"""
Upstox OAuth2 token fetcher — run once daily to get a fresh access token.

Flow:
  1. Opens browser to Upstox login page
  2. Catches redirect callback on localhost with auth code
  3. Exchanges code for access token
  4. Saves UPSTOX_ACCESS_TOKEN to .env file

Usage:
    python -m markets.india.broker.upstox_auth

Upstox tokens expire daily, so run this before each trading session.
"""

import logging
import os
import sys
import threading
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import requests
from dotenv import load_dotenv, set_key

# Load env from project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRADING_BOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

logger = logging.getLogger(__name__)

UPSTOX_AUTH_URL = "https://api.upstox.com/v2/login/authorization/dialog"
UPSTOX_TOKEN_URL = "https://api.upstox.com/v2/login/authorization/token"


class _CallbackHandler(BaseHTTPRequestHandler):
    """HTTP handler to capture the OAuth redirect with auth code."""

    auth_code = None

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if "code" in params:
            _CallbackHandler.auth_code = params["code"][0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<html><body style='font-family:monospace;background:#0a0e17;color:#00d4aa;"
                b"display:flex;justify-content:center;align-items:center;height:100vh'>"
                b"<div><h1>Upstox Auth Success</h1>"
                b"<p>Token received. You can close this tab.</p>"
                b"<p>TradingBot v2.0 is ready.</p></div>"
                b"</body></html>"
            )
            # Shutdown server after response
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        else:
            error = params.get("error", ["unknown"])[0]
            self.send_response(400)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(f"<h1>Auth Failed: {error}</h1>".encode())
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    def log_message(self, format, *args):
        """Suppress access logs."""
        pass


def _parse_redirect_url(redirect_url: str) -> tuple:
    """Extract host and port from redirect URL."""
    parsed = urlparse(redirect_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 8000
    callback_path = parsed.path or "/callback"
    return host, port, callback_path


def get_auth_code(api_key: str, redirect_url: str) -> str | None:
    """
    Open browser for Upstox login and capture the auth code.

    Returns:
        Auth code string, or None if failed/timed out.
    """
    host, port, _ = _parse_redirect_url(redirect_url)

    # Build authorization URL
    auth_url = (
        f"{UPSTOX_AUTH_URL}"
        f"?client_id={api_key}"
        f"&redirect_uri={redirect_url}"
        f"&response_type=code"
    )

    # Start local server to catch callback
    _CallbackHandler.auth_code = None
    server = HTTPServer((host, port), _CallbackHandler)

    print(f"\n  Starting callback server on {host}:{port}")
    print(f"  Opening browser for Upstox login...")
    print(f"  (If browser doesn't open, visit this URL manually:)")
    print(f"  {auth_url}\n")

    # Open browser
    webbrowser.open(auth_url)

    # Wait for callback (timeout after 120 seconds)
    server.timeout = 120
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    # Wait for auth code
    start = time.time()
    while _CallbackHandler.auth_code is None and (time.time() - start) < 120:
        time.sleep(0.5)

    server.shutdown()

    if _CallbackHandler.auth_code:
        print(f"  Auth code received!")
        return _CallbackHandler.auth_code
    else:
        print(f"  Timed out waiting for auth callback.")
        return None


def exchange_code_for_token(
    code: str,
    api_key: str,
    api_secret: str,
    redirect_url: str,
) -> str | None:
    """
    Exchange auth code for access token via Upstox token endpoint.

    Returns:
        Access token string, or None if failed.
    """
    try:
        resp = requests.post(
            UPSTOX_TOKEN_URL,
            data={
                "code": code,
                "client_id": api_key,
                "client_secret": api_secret,
                "redirect_uri": redirect_url,
                "grant_type": "authorization_code",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=15,
        )

        data = resp.json()

        if resp.status_code == 200 and "access_token" in data:
            token = data["access_token"]
            print(f"  Access token received (expires: {data.get('expires_in', 'unknown')}s)")
            return token
        else:
            print(f"  Token exchange failed: {data}")
            return None

    except requests.RequestException as e:
        print(f"  Token request failed: {e}")
        return None


def save_token_to_env(token: str):
    """Save access token to the .env file."""
    # Use dotenv's set_key to update/add the key
    set_key(str(ENV_FILE), "UPSTOX_ACCESS_TOKEN", token)
    print(f"  Token saved to {ENV_FILE}")

    # Also set in current process
    os.environ["UPSTOX_ACCESS_TOKEN"] = token


def validate_token(token: str) -> bool:
    """Quick validation — call user profile endpoint."""
    try:
        resp = requests.get(
            "https://api.upstox.com/v2/user/profile",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            },
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("status") == "success":
                user = data.get("data", {})
                print(f"  Verified: {user.get('user_name', 'unknown')} ({user.get('user_id', 'unknown')})")
                return True
        print(f"  Token validation failed: {resp.status_code}")
        return False
    except requests.RequestException as e:
        print(f"  Validation request failed: {e}")
        return False


def run_auth_flow():
    """
    Full OAuth flow: login → code → token → save → validate.

    Call this once before each trading day.
    """
    api_key = os.getenv("UPSTOX_API_KEY", "")
    api_secret = os.getenv("UPSTOX_SECRET_KEY", "") or os.getenv("UPSTOX_API_SECRET", "")
    redirect_url = os.getenv("UPSTOX_REDIRECT_URL", "http://localhost:8000/callback")

    if not api_key or not api_secret:
        print("  ERROR: UPSTOX_API_KEY and UPSTOX_SECRET_KEY must be set in .env")
        return False

    print("=" * 55)
    print("  UPSTOX OAUTH TOKEN FETCHER")
    print("=" * 55)
    print(f"  API Key: {api_key[:8]}...")
    print(f"  Redirect: {redirect_url}")

    # Step 1: Get auth code via browser login
    code = get_auth_code(api_key, redirect_url)
    if not code:
        print("\n  FAILED: Could not get auth code.")
        return False

    # Step 2: Exchange code for token
    token = exchange_code_for_token(code, api_key, api_secret, redirect_url)
    if not token:
        print("\n  FAILED: Could not get access token.")
        return False

    # Step 3: Save to .env
    save_token_to_env(token)

    # Step 4: Validate
    print()
    valid = validate_token(token)

    print()
    print("=" * 55)
    if valid:
        print("  UPSTOX AUTH: SUCCESS")
        print("  Token saved. Ready for paper trading.")
    else:
        print("  UPSTOX AUTH: TOKEN SAVED BUT VALIDATION FAILED")
        print("  The token may still work — try running paper trading.")
    print("=" * 55)

    return valid


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_auth_flow()
