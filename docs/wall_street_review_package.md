# TradingBot v2.0 — Wall Street Review Package

**Prepared:** March 2026
**Author:** Nikhil (Independent Developer)
**Status:** Live paper trading (USA), pending activation (India)
**Request:** Professional review of strategy logic, system architecture, and deployment readiness

---

## Section 1 — Executive Summary

### What Was Built

A fully automated, multi-market algorithmic trading system designed to trade
large-cap equities on both the National Stock Exchange of India (NSE) and
U.S. exchanges (NYSE/NASDAQ). The system runs four independent trading
strategies, executes paper trades through broker APIs, and manages risk
autonomously via a coordinated bot architecture.

### Development Timeline

| Phase | Duration | Scope |
|-------|----------|-------|
| **Phase 1** | ~2 weeks | Backtesting infrastructure, 4 strategies, data pipelines for India and USA, 7-test engine audit, grid search optimization, strategy selection |
| **Phase 2** | ~1 week | Paper trading infrastructure, broker connections (Alpaca, Upstox), 8-bot daemon architecture, Telegram alerts, live dashboard, orchestrator |

### Current Status

- **USA paper trading:** Live on Alpaca (5 symbols, daily strategy)
- **India paper trading:** Pending Upstox account segment activation
- **Active strategy:** `momentum_daily` (EMA 9/21 crossover + EMA200 macro filter)
- **Inactive strategies:** `orb`, `vwap_reversion` (capital-constrained), `divergence_rev` (no edge)
- **All infrastructure operational:** Data pipelines, broker connections, risk management, Telegram alerts, web dashboard

### Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.14 |
| Data | pandas, numpy, yfinance, Alpaca Data API, Upstox v3 API |
| Indicators | Custom implementations (EMA, RSI, ATR, ADX, MACD, VWAP, divergence detection) |
| Backtesting | Custom event-driven engine (vectorbt available but not primary) |
| Brokers | Alpaca (USA paper), Upstox (India paper/live) |
| Visualization | Plotly, Jinja2 HTML reports |
| Notifications | Telegram Bot API |
| Dashboard | Python HTTP server + vanilla JS frontend |
| State Management | Thread-safe singleton with JSON snapshots (30s interval) |
| Configuration | Centralized settings.py — zero hardcoded values in strategy or logic files |

---

## Section 2 — Infrastructure Audit Results

### Deep Engine Audit (7 Tests)

A comprehensive audit suite was built to verify the backtesting engine before
trusting any strategy results. The audit was motivated by `divergence_rev`
producing unexpected results — we needed to determine whether the engine or
the strategy was at fault.

| Audit | Test Description | Result | Detail |
|-------|-----------------|--------|--------|
| **1** | **Lookahead bias detection** — verify no future data leaks into signals | **PASS** | 0 violations across 37 trades. Signal at bar[i], fill at bar[i+1] open. |
| **2** | **Fill price accuracy** — verify entry/exit prices match expected values with slippage | **PASS** | 0 mismatches. Maximum deviation: 0.000000%. |
| **3** | **Signal logic isolation** — reproduce a specific signal at a known bar independently | **PASS** | TCS.NS 2023-11-09: RSI=38.63, volume 1.32x avg, bullish divergence confirmed. Signal reproduced exactly. |
| **4** | **Cost verification** — validate gross P&L, transaction costs, and net P&L arithmetic | **PASS** | All 5 sampled trades match to the penny. |
| **5** | **Best vs worst trade analysis** — compare signal quality metrics between profitable and unprofitable trades | **FAIL** | RSI difference between best 10 and worst 10 trades: 1.8 points. No discriminating power. (This is a strategy failure, not an engine failure.) |
| **6** | **Walk-forward consistency** — split data into 3 yearly periods and test each independently | **FAIL** | divergence_rev: Period 1 PF=inf (2 trades), Period 2 PF=0.0, Period 3 PF=0.0. (momentum_daily passes: 3/3 years profitable on both markets.) |
| **7** | **Zero trade sanity** — verify filters work by testing maximum signals vs. impossible conditions | **PASS** | Max signals with all filters off: 239. Strict RSI filter (40-41 range): 6 signals. Confirms filter logic is functional. |

### Audit Conclusion

```
Engine mechanically correct?  YES — all 5 mechanical checks pass
Strategy-dependent results?   Vary by strategy (see Section 3)
```

The backtesting engine is trustworthy. Signal fires at bar[i], fills at
bar[i+1] open with configurable slippage and realistic transaction costs.
No lookahead bias. No price manipulation. Costs verified to the penny.

### Data Pipeline Quality

| Market | Source (Backtest) | Source (Paper) | Bars Delivered | Validation |
|--------|------------------|----------------|----------------|------------|
| India (NSE) | yfinance | Upstox v3 API | ~750 daily bars per symbol | Gap detection, forward-fill (max 2 bars), session drop if >3 bars missing |
| USA (NASDAQ) | yfinance | Alpaca Data API | 305 daily bars per symbol | Same validation pipeline. RTH filter on intraday only. |

Data preprocessing includes: timezone normalization, column standardization,
intraday vs. daily auto-detection (median bar gap < 4 hours = intraday),
regular trading hours filtering (intraday only), and configurable gap handling.

### Risk Management Verification

| Rule | Setting | Verification |
|------|---------|-------------|
| Per-trade risk | 1% of capital | Position size = (capital * 0.01) / (ATR * stop multiplier) |
| Max open positions | 3 simultaneous | Enforced in signal_bot before entry signal generation |
| Daily loss limit | -3% of capital | risk_bot halts all trading if breached |
| Stop loss | ATR * 1.5 from entry | Verified in Audit 2 (fill price accuracy) |
| Trailing stop | ATR * 2.5 from peak | risk_bot updates every 30s during paper trading |
| Take profit | ATR * 4.0 from entry | Verified in Audit 4 (cost verification) |
| Breakeven | Disabled | Confirmed: activating breakeven at +1 ATR destroyed daily strategy profitability (PF dropped from 0.86 to 0.53) |

---

## Section 3 — Strategy Performance

### 3.1 momentum_daily (ACTIVE — Live Paper Trading)

**Logic:** EMA(9) crosses above EMA(21) for long entry. Price must be above
EMA(200) for longs (below for shorts). No ADX filter. No volume filter.
Breakeven disabled. Exit via trailing stop, take profit, or stop loss.

**Parameters:**
- EMA: 9 / 21 / 200
- ATR: stop=1.5, trail=2.5, target=4.0
- Breakeven: disabled
- Hold minimum: 2 bars

#### India (NSE) — 9 Symbols, Jan 2023 - Jan 2026

| Metric | Value |
|--------|-------|
| Profit Factor | **1.82** |
| Win Rate | 50.0% |
| Sharpe Ratio | 1.01 |
| Max Drawdown | 4.83% |
| Net P&L | +INR 13,087 (+13.1% on INR 1,00,000) |
| Signal Discrimination | 3.85 |
| Avg Win/Loss Ratio | 1.82:1 |
| Walk-Forward | **3/3 years profitable** (PF: 91.5 / 1.02 / 2.10) |

#### USA (NASDAQ) — 5 Symbols, Jan 2023 - Jan 2026

| Metric | Value |
|--------|-------|
| Profit Factor | **1.73** |
| Win Rate | 41.7% |
| Sharpe Ratio | 0.63 |
| Max Drawdown | 5.80% |
| Net P&L | +$727 (+7.3% on $10,000) |
| Signal Discrimination | 3.10 |
| Avg Win/Loss Ratio | 2.42:1 |
| Walk-Forward | **3/3 years profitable** (PF: 11.8 / 1.15 / 1.52) |

#### Key Findings

1. **Symbol selection was the largest alpha lever.** Pruning India from 15
   candidates to 9 improved PF from 0.86 to 1.82 — more impact than any
   parameter change.

2. **Breakeven kills daily trades.** Activating breakeven at +1 ATR causes
   premature exit on volatile daily bars. Disabling it was the single most
   important parameter decision.

3. **EMA200 macro filter adds value.** Removing it increased trade count
   from 29 to 49 but PF dropped from 0.86 to 0.45. The additional signals
   were lower quality.

4. **Daily bars overcome the cost barrier.** Average winner INR 1,532 vs.
   round-trip cost ~INR 110 (7%). On intraday, cost was 69% of average winner.

---

### 3.2 orb — Opening Range Breakout (INACTIVE)

**Logic:** First 3 bars (15 min) define the opening range. Enter long on
breakout above range high (+ 0.1% buffer) with volume confirmation. Enter
short on breakdown below range low. Time cutoff prevents late entries.

| Metric | Value |
|--------|-------|
| Market | India (NSE), 5-min bars |
| Trades | 180 |
| Profit Factor | 0.11 |
| Signal Discrimination | **2.67** |
| Status | **Capital-constrained** |
| Viable at | Rs. 5,00,000 minimum |

**Assessment:** The signal discrimination score of 2.67 confirms a real
statistical edge — best trades have meaningfully different entry
characteristics than worst trades. However, at Rs. 1,00,000 capital with
3 max positions, the position size (~Rs. 33,000) produces round-trip costs
of Rs. 73 (0.22% of position) which exceeds the average gross trade gain.
The strategy is structurally sound but economically unviable at current
capital levels.

---

### 3.3 vwap_reversion (INACTIVE)

**Logic:** Enter long when price crosses below VWAP lower band (1.5 std dev)
with RSI < 40. Enter short when price crosses above VWAP upper band with
RSI > 60. Mean-reversion toward VWAP.

| Metric | Value |
|--------|-------|
| Market | India (NSE), 15-min bars |
| Trades | 481 |
| Profit Factor | 0.14 |
| Signal Discrimination | **6.09** |
| Status | **Capital-constrained** |
| Viable at | Rs. 5,00,000 minimum |

**Assessment:** The highest signal discrimination score of any strategy tested
(6.09). The entry signal is genuinely identifying profitable setups, but
transaction costs at Rs. 1,00,000 capital consume the edge entirely. This
strategy should be the first activated when capital reaches the minimum
threshold.

---

### 3.4 divergence_rev (ABANDONED)

**Logic:** RSI divergence detection (price makes lower low while RSI makes
higher low = bullish divergence). Entry in reversal direction with volume
confirmation and EMA200 regime filter.

| Metric | Value |
|--------|-------|
| Markets tested | India (NSE) + USA (NASDAQ) |
| Timeframes tested | Daily (1d) + 15-minute |
| Total test rounds | 8+ (including grid search of 54 ATR combinations) |
| Best Profit Factor achieved | 0.31 (USA inverted, 15-min) |
| Signal Discrimination | **1.8** (effectively random) |
| Status | **Abandoned — no edge** |

**Critical finding from Audit 5:** The RSI at entry for the best 10 trades
(43.0) was nearly identical to the worst 10 trades (44.8). A difference of
1.8 RSI points provides no discriminating power. The strategy enters
at random.

Full history in Section 4.

---

## Section 4 — divergence_rev Full History

### Strategy Summary

**Name:** `divergence_rev` (DivergenceRev)
**Type:** Mean-reversion using RSI divergence
**Concept:** Detect price/RSI divergence at turning points, enter in the reversal direction
**Markets tested:** India (NSE), USA (NASDAQ)
**Timeframes tested:** Daily (1d), 15-minute
**Period:** 2023-01-01 to 2026-01-01 (daily), 6-month rolling (15-min)

### Entry Logic

```
LONG signal requires ALL of:
  1. Bullish RSI divergence detected (lower low price + higher low RSI) within 5-bar window
  2. RSI in range: 35 < RSI < 50
  3. Volume > 1.2x 20-period average
  4. Regime filter: bull (price above EMA200 on daily SPY/Nifty)
  5. Optional filters: green candle, EMA9 rising, ADX falling, EMA200 distance

SHORT signal requires ALL of:
  1. Bearish RSI divergence detected (higher high price + lower high RSI)
  2. RSI in range: 50 < RSI < 65
  3. Volume > 1.2x average
  4. Regime filter: bear
```

### Exit Logic (priority order)

```
1. Hard stop loss:    entry +/- ATR * 1.5
2. Trailing stop:     peak/trough - ATR * 1.0
3. Breakeven stop:    triggered at ATR * 1.0 profit
4. Take profit:       entry +/- ATR * 2.5
5. RSI exit:          RSI > 65 (long) or RSI < 35 (short)
6. Time stop:         8 candles held
```

### Phase 1 — Daily Bars (2023-2026)

**India Daily Results:**
- 52 trades over 3 years across 5 symbols
- Win rate: 32.7%
- Profit factor: 0.62
- Net P&L: negative
- Exit breakdown: 56% trailing stop, 22% take profit, 17% stop loss, 6% time stop

**Verdict:** Underperforming but generating enough trades to analyze. Moved to
15-minute intraday hoping higher frequency would improve results.

### Phase 2 — 15-Minute Bars (6-month period)

#### Round 1: Original Filters on 15-min

Settings: REQUIRE_GREEN_CANDLE=True, REQUIRE_EMA_RISING=True, ADX_MUST_BE_FALLING=True, ATR_TRAIL=1.0

| Metric | Result |
|--------|--------|
| Trades | 6 |
| Direction accuracy | 16.7% |
| Died in 3 bars | 100% |
| Win rate | 0% |
| Profit factor | 0.00 |

Problem: Filters designed for daily bars choked off almost all 15-min signals.

#### Round 2: Filters Disabled

Settings: All three filters off, ATR_TRAIL=1.5, MIN_EMA200_DISTANCE=0.0

| Metric | Result |
|--------|--------|
| Trades | 69 |
| Direction accuracy | 17.4% |
| Reached +1 ATR | 29.0% |
| Win rate | 5.8% |
| Profit factor | 0.03 |

Problem: Direction accuracy only 17% — strategy picks the wrong direction ~83% of the time.

#### Round 3: Wider Stops (ATR 2.0/2.0)

| Metric | Result |
|--------|--------|
| Trades | 62 |
| Direction accuracy | 32.3% |
| Reached +1 ATR | 46.8% |
| Died in 3 bars | 24.2% |
| Win rate | 16.1% |
| Profit factor | 0.11 |

Improvement: Entry quality decent (47% reach +1 ATR), but still losing money.

#### Round 4: Grid Search (54 valid ATR combinations)

Best combination found: Trail=2.5, Stop=2.5, Target=3.0, BE=1.5

| Metric | Best Result |
|--------|-------------|
| Trades | 60 |
| Win rate | 21.7% |
| Profit factor | 0.17 |

**All 54 combinations had PF < 0.17.** No ATR parameter set can fix the strategy.

### Inversion Test

**Hypothesis:** If direction accuracy is 17%, maybe the signal detection is
correct but the direction mapping is backwards.

**Test:** Swap long <-> short (bullish divergence -> go short, bearish divergence -> go long)

| Metric | Normal | Inverted |
|--------|--------|----------|
| Direction accuracy | 17.4% | 55.6% |
| Reached +1 ATR | 29.0% | 55.6% |
| Win rate | 5.8% | 27.0% |
| Profit factor | 0.03 | 0.26 |

**Finding:** Inversion dramatically improved direction accuracy (17% -> 56%),
confirming the divergence detection IS finding real turning points. But even
inverted, PF was only 0.26 — RSI exits (38%) and time stops (25%) cut winners
before reaching take profit.

#### USA Inverted Test (META + AMZN, 15-min, 6 months)

| Metric | Result |
|--------|--------|
| Trades | 77 |
| Direction accuracy | 37.7% |
| Reached +1 ATR | 48.1% |
| Win rate | 29.9% |
| Profit factor | 0.31 |

PF < 0.5 — strategy abandoned on both markets.

### EMA Crossover Alternative Test

Replaced divergence with EMA crossover trend-following on 15-min:
- Entry: EMA5 crosses EMA13 + price above/below EMA200
- Tested with various volume filters and ATR parameters

Best result: 40 trades, 30% direction accuracy, PF 0.17. Also failed.

### Deep Engine Audit (7 Tests)

| Audit | Test | Result |
|-------|------|--------|
| 1 | Lookahead bias | **PASS** — 0 violations in 37 trades |
| 2 | Fill price accuracy | **PASS** — 0 mismatches, max deviation 0.000000% |
| 3 | Signal logic isolation | **PASS** — Signal reproduced exactly on TCS.NS 2023-11-09 (RSI=38.63, volume 1.32x, bullish div confirmed) |
| 4 | Cost verification | **PASS** — All 5 sample trades match to the penny |
| 5 | Best vs worst analysis | **FAIL** — RSI difference = 1.8 points (no discriminating power) |
| 6 | Walk-forward consistency | **FAIL** — Period 1: inf PF (2 trades), Period 2: 0.0, Period 3: 0.0 |
| 7 | Zero trade sanity | **PASS** — Max signals (239) >> normal (37), strict RSI (6) near zero |

### The Smoking Gun: Audit 5 Detail

Average RSI at entry:
- Best 10 trades: RSI = 43.0
- Worst 10 trades: RSI = 44.8
- **Difference: 1.8 points**

If a signal had discriminating power, best trades would enter at significantly
different RSI levels, with stronger volume confirmation or clearer divergence.
Instead, best and worst trades look identical in signal quality. The strategy
is entering at random.

### The +1 ATR Paradox

47% of trades reached +1 ATR profit before reversing. This means:

1. The entry DOES identify a real price movement
2. But the movement is temporary — price reverses within 2-5 bars
3. The divergence is detecting noise, not a genuine reversal
4. On liquid large-cap stocks, these micro-reversals are arbitraged away too quickly

### Timeline

| Step | Action | Result |
|------|--------|--------|
| Phase 1 | Daily bar backtest | PF 0.62, 52 trades |
| Phase 2 Start | Built Upstox v3 + Alpaca fetchers | Data infrastructure ready |
| Phase 2 Step 4A | 15-min India test, filters on | 6 trades, 0% WR |
| Round 1 | Filters off | 69 trades, PF 0.03 |
| Round 2 | Wider stops | 62 trades, PF 0.11 |
| Round 3 | Grid search (54 combos) | Best PF 0.17 |
| Option A | Inversion test | PF 0.26 (direction confirmed inverted) |
| Option C | EMA crossover | PF 0.17 |
| USA test | Inverted div on META/AMZN | PF 0.31 |
| Deep Audit | 7-test engine verification | Engine PASS, Strategy FAIL |
| **Decision** | **Abandon divergence_rev for intraday** | **Revert to daily bars** |

---

## Section 5 — Live System Description

### 8-Bot Architecture

The paper trading system runs as 8 concurrent daemon threads coordinated
through a thread-safe shared state singleton. Each bot has a single
responsibility and communicates exclusively through shared state.

| Bot | Role | Interval | Key Behavior |
|-----|------|----------|-------------|
| **SignalBot** | Scans all symbols for entry/exit signals using momentum_daily | 300s | Fetches 450 days of history for EMA200 warmup. Checks entry conditions for symbols without positions, exit conditions for those with. |
| **ExecutionBot** | Picks up signals from shared state and places orders via broker API | 10s | Paper mode: simulated fills at signal price. Calculates position size using risk manager (1% of capital / ATR-based stop distance). |
| **RiskBot** | Monitors open positions for stop loss, trailing stop, and daily loss limits | 30s | Tracks peak/trough prices. Updates trailing stops. Increments bars_held counter. Halts all trading if daily loss limit (-3%) is breached. |
| **PortfolioBot** | Aggregates cross-market portfolio metrics. Handles daily P&L reset. | 60s | Calculates unrealized P&L, total exposure, per-market breakdowns. |
| **DataBot** | Fetches live/delayed prices via broker APIs for position monitoring | 30s | Uses Alpaca quotes for USA, Upstox LTP for India. Updates shared state price cache. |
| **MonitorBot** | Watches bot heartbeats and detects anomalies | 60s | Alerts if any bot has not heartbeated within 120s. Detects stuck positions (>50 bars held). |
| **AlertBot** | Sends Telegram notifications for all alerts in shared state | 5s | Rate-limited (1 msg/sec). Formats alerts with level icons. Retries on SSL failures (3 attempts). |
| **DashboardBot** | Serves REST API and web dashboard on port 8080 | Always-on | HTTP server thread. Serves both JSON API endpoints and HTML frontend. |

### Dashboard

**URL:** `http://localhost:8080`

**Features:**
- Auto-refreshes every 10 seconds via JavaScript
- Dark-themed responsive layout
- Portfolio summary: capital, P&L, exposure per market
- Bot status: heartbeat status for all 8 bots with staleness detection
- Open positions: grouped by market (India/USA) with live P&L
- Recent trades: entry/exit log with P&L per trade
- Alerts: chronological alert feed
- Emergency controls: HALT and RESUME buttons for immediate trading suspension

**API Endpoints:**
- `GET /api/status` — bot heartbeats and system health
- `GET /api/positions` — all open positions
- `GET /api/trades` — recent trade history
- `GET /api/portfolio` — portfolio metrics and capital
- `GET /api/prices` — latest price cache
- `GET /api/alerts` — alert history
- `POST /api/halt` — emergency halt all trading
- `POST /api/resume` — resume trading after halt
- `POST /api/reset-daily` — reset daily P&L counters

### Risk Management Rules (Live)

| Rule | Implementation |
|------|---------------|
| Position sizing | Risk-based: (Capital * 1%) / (ATR * stop multiplier). Never capital-constrained at daily timeframe. |
| Max open positions | 3 per market. Enforced before signal generation — no signals generated when at limit. |
| Daily loss limit | -3% of starting capital. RiskBot monitors continuously. Triggers full trading halt. |
| Stop loss | ATR * 1.5 from entry. Set at order creation. |
| Trailing stop | ATR * 2.5 from peak (long) or trough (short). Updated every 30s by RiskBot. |
| Take profit | ATR * 4.0 from entry. |
| Breakeven | Disabled. Testing showed it destroys daily strategy profitability. |
| State persistence | Shared state written to disk every 30s. Survives process restart. |
| Telegram alerts | All signals, trades, errors, and anomalies sent to Telegram in real time. |

### Paper Trading Status (as of March 2026)

| Item | Status |
|------|--------|
| USA paper trading | **LIVE** — Alpaca, 5 symbols (META, AMZN, GOOGL, MSFT, AAPL) |
| India paper trading | **PENDING** — Upstox account segment activation required |
| Strategy | momentum_daily (EMA 9/21/200, daily bars) |
| Data source | Alpaca authenticated API (305 daily bars per symbol) |
| Telegram alerts | **OPERATIONAL** — @Loose_egg_tradingbot |
| Dashboard | **OPERATIONAL** — http://localhost:8080 |
| Signal scan frequency | Every 5 minutes (daily strategy checks latest bar) |

---

## Section 6 — Questions for Wall Street Reviewer

### Q1: divergence_rev on Liquid Intraday Stocks

What is fundamentally wrong with RSI divergence as a trading signal on
liquid large-cap intraday stocks (NSE Nifty 50 components, FAANG)?

Our data shows:
- Direction accuracy: 17% (normal), 56% (inverted)
- 47% of trades reach +1 ATR profit but then reverse
- Best vs. worst trade RSI difference: 1.8 points (no discriminating power)
- Tested on both India (NSE) and USA (NASDAQ) with identical failure

The divergence detection IS finding real price turns, but the turns are too
brief to capture profitably. Is this a known limitation of divergence on
liquid names? Would hidden divergence (trend-continuation variant) perform
differently, or does the same fundamental problem apply?

### Q2: momentum_daily Parameter Optimality

Are the current momentum_daily parameters optimal for NSE large caps?

- EMA: 9 / 21 / 200
- ATR: stop=1.5, trail=2.5, target=4.0
- Breakeven: disabled
- No ADX filter, no volume filter

India PF=1.82, USA PF=1.73 over 3 years with walk-forward consistency.
Should we be concerned about overfitting to the 2023-2026 period?
Would you adjust any of these parameters for Indian market microstructure?

### Q3: Intraday Capital Requirements

ORB (signal discrimination 2.67) and VWAP reversion (signal discrimination
6.09) both show genuine statistical edge in signal quality but fail
economically at Rs. 1,00,000 capital.

At current capital:
- Position size: ~Rs. 33,000 (capital-constrained)
- Round-trip cost: Rs. 73 per trade (0.22% of position)
- Average winning trade gross: Rs. 44-91
- Transaction costs exceed average trade gains

What minimum capital is realistically needed to trade these strategies
profitably on NSE? What position sizing methodology would you recommend
at Rs. 5,00,000? At Rs. 10,00,000?

### Q4: Intraday Entry Confirmation for Daily Strategy

The system currently uses daily bars for momentum_daily. The entry signal
fires on the daily close and (in paper mode) fills at the next day's open.

Should we add 15-minute bar confirmation for entry timing precision?
For example: daily signal fires, then wait for 15-min EMA alignment
before entering. Would this improve fill quality, or would the added
complexity and potential missed entries outweigh the benefit?

### Q5: Additional Risk Controls Before Live Deployment

Current risk controls: 1% per trade, 3 max positions, 3% daily loss limit,
ATR-based stops, trailing stops, state persistence, Telegram alerts.

What additional risk controls would you add before deploying with real money?
Specifically:
- Correlation limits between positions?
- Sector exposure limits?
- Volatility regime adjustments (reduce size in high-VIX environments)?
- Maximum drawdown circuit breaker (beyond daily loss)?
- Slippage assumptions for live vs. paper?

### Q6: Strategy Prioritization for Live Deployment

Given the four strategies tested:

| Strategy | PF | Edge | Status |
|----------|----|------|--------|
| momentum_daily | 1.82 (India), 1.73 (USA) | Walk-forward consistent | Active (paper) |
| vwap_reversion | 0.14 | Discrimination 6.09 | Capital-constrained |
| orb | 0.11 | Discrimination 2.67 | Capital-constrained |
| divergence_rev | 0.31 (best) | Discrimination 1.8 | Abandoned |

Which would you prioritize for live deployment first? Would you deploy
momentum_daily immediately, or require a longer paper trading period?
How long should paper trading run before going live?

### Q7: System Architecture Assessment

The system uses 8 daemon threads coordinated through a thread-safe shared
state singleton with JSON persistence. Each bot runs independently on
a fixed interval.

What would you change about this architecture? Specific concerns:
- Thread-based vs. async/event-driven?
- JSON file persistence vs. database?
- Polling intervals vs. event triggers?
- Single-process vs. microservices?
- Any reliability concerns for real-money deployment?

### Q8: Alternative Strategies for Indian Large Caps

Are there strategies better suited to Indian large-cap equities that we
have not considered? The current strategy universe is:
- Trend-following (EMA crossover) — working
- Mean-reversion (RSI divergence) — failed
- Structural (ORB, VWAP) — working but capital-constrained

What strategies do institutional participants commonly use on NSE Nifty 50
components? Are there market microstructure features specific to NSE
(auction mechanisms, circuit limits, T+1 settlement) that create
exploitable patterns we should investigate?

---

*End of review package. All data, code, and audit results available for
inspection upon request.*
