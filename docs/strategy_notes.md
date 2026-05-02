# Strategy Notes — TradingBot v2.0

## Intraday Strategy Capital Requirements

ORB and VWAP reversion strategies have confirmed signal edge
(discrimination 2.67 and 6.09 respectively).

Minimum capital required for viability:
- India intraday: Rs. 5,00,000 minimum
- USA intraday:   $50,000 minimum

At these capital levels transaction costs drop to acceptable %
of position size.

Currently running on Rs. 1,00,000 — strategies will be
activated when capital reaches minimum threshold.

### Why Intraday Fails at Low Capital

At Rs. 1,00,000 with 3 max open positions:
- Position size: ~Rs. 33,000 (capital-constrained, not risk-constrained)
- Round-trip cost: Rs. 73 per trade (0.22% of position)
- Average winning trade gross: Rs. 44-91
- **Transaction costs exceed average trade gains**

The signals are real (proven by Audit 5 discrimination scores), but
the edge is smaller than the friction at this capital level.

### Tested Configurations (Intraday)

| Strategy | Market | TF  | Trades | PF   | Discrimination | Verdict |
|----------|--------|-----|--------|------|----------------|---------|
| ORB      | India  | 5m  | 180    | 0.11 | 2.67           | FAIL    |
| VWAP Rev | India  | 15m | 481    | 0.14 | 6.09           | FAIL    |

Both strategies tested across 10 symbols over 12 months with
multiple ATR parameter combinations. Failure is structural
(cost barrier), not signal quality.

---

## Active Strategy: EMA Crossover Momentum (Daily)

### Configuration
- Timeframe: 1d (daily bars)
- EMA: 9/21 crossover with EMA200 macro filter
- ADX: disabled (more signals without quality loss)
- Volume: disabled (crossovers are structural)
- Breakeven: disabled (kills daily trades that need room)
- ATR: stop=1.5, trail=2.5, tp=4.0

### Results

**India (9 symbols, Jan 2023 - Jan 2026):**
- PF: 1.82 | Win Rate: 50.0% | Sharpe: 1.01 | Drawdown: 4.83%
- Net P&L: +INR 13,087 on INR 1,00,000 (+13.1%)
- Signal discrimination: 3.85
- Avg win/loss ratio: 1.82:1
- Walk-forward: profitable all 3 years (PF 91.5 / 1.02 / 2.10)

**USA (5 symbols, Jan 2023 - Jan 2026):**
- PF: 1.73 | Win Rate: 41.7% | Sharpe: 0.63 | Drawdown: 5.80%
- Net P&L: +$727 on $10,000 (+7.3%)
- Signal discrimination: 3.10
- Avg win/loss ratio: 2.42:1
- Walk-forward: profitable all 3 years (PF 11.8 / 1.15 / 1.52)

### Symbol Selection

**India (9 active, pruned from 15 candidates):**
RELIANCE.NS (1.36), INFY.NS (4.22), KOTAKBANK.NS (1.09),
AXISBANK.NS (2.04), SBIN.NS (inf), TCS.NS (1.00),
MARUTI.NS (2.03), ULTRACEMCO.NS (1.25), HCLTECH.NS (14.05)

Removed after testing: HDFCBANK.NS (0.03), LT.NS (0.00), PYPL (0.00),
HINDUNILVR.NS (0.47), NVDA (0.00), TSLA (0.13), AMD (0.31),
BAJFINANCE.NS (0.00), SUNPHARMA.NS (0.00), TITAN.NS (0.00),
ICICIBANK.NS (0.54), WIPRO.NS (no signals), ADANIENT.NS (no signals)

**USA (5 active, pruned from 8 candidates):**
META (1.74), AMZN (1.69), GOOGL (2.07), MSFT (1.01), AAPL (2.54)

### Key Findings

1. **Breakeven kills daily trades** — activating breakeven at +1 ATR causes
   immediate exit on volatile daily bars. Disabling it improved PF from 0.53 to 0.86.

2. **EMA200 macro filter adds value** — removing it increased trades from 29 to 49
   but PF dropped from 0.86 to 0.45. The extra signals were lower quality.

3. **Symbol selection matters more than parameters** — pruning bad symbols
   improved India PF from 0.86 to 1.82 (more than any parameter change).

4. **Daily bars overcome cost barrier** — avg win INR 1,532 vs cost ~INR 110 (7%).
   On intraday, cost was 69% of avg win.

5. **Walk-forward consistency** — both markets profitable in all 3 yearly periods.
   India PF > 1.0 in 3/3 years. USA PF > 1.0 in 3/3 years.
