# Divergence Reversal Strategy — Full History & Post-Mortem

## Strategy Summary

**Name:** `divergence_rev` (DivergenceRev)
**Type:** Mean-reversion using RSI divergence
**Concept:** Detect price/RSI divergence at turning points, enter in the reversal direction
**Markets tested:** India (NSE), USA (NASDAQ)
**Timeframes tested:** Daily (1d), 15-minute
**Period:** 2023-01-01 to 2026-01-01 (daily), 6-month rolling (15-min)

---

## Entry Logic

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

## Exit Logic (priority order)

```
1. Hard stop loss:    entry +/- ATR * 1.5
2. Trailing stop:     peak/trough - ATR * 1.0
3. Breakeven stop:    triggered at ATR * 1.0 profit
4. Take profit:       entry +/- ATR * 2.5
5. RSI exit:          RSI > 65 (long) or RSI < 35 (short)
6. Time stop:         8 candles held
```

---

## Phase 1 — Daily Bars (2023-2026)

### India Daily Results
- **52 trades** over 3 years across 5 symbols
- Win rate: 32.7%
- Profit factor: 0.62
- Net P&L: negative
- Exit breakdown: 56% trailing stop, 22% take profit, 17% stop loss, 6% time stop

### Verdict
Strategy was underperforming but generating enough trades to analyze. Moved to Phase 2 (15-min intraday) hoping higher frequency would improve results.

---

## Phase 2 — 15-Minute Bars (6-month period)

### Round 1: Original Filters on 15-min
**Settings:** REQUIRE_GREEN_CANDLE=True, REQUIRE_EMA_RISING=True, ADX_MUST_BE_FALLING=True, ATR_TRAIL=1.0

| Metric | Result |
|--------|--------|
| Trades | 6 |
| Direction accuracy | 16.7% |
| Died in 3 bars | 100% |
| Win rate | 0% |
| Profit factor | 0.00 |

**Problem:** Filters designed for daily bars choked off almost all 15-min signals.

### Round 2: Filters Disabled
**Settings:** All three filters off, ATR_TRAIL=1.5, MIN_EMA200_DISTANCE=0.0

| Metric | Result |
|--------|--------|
| Trades | 69 |
| Direction accuracy | 17.4% |
| Reached +1 ATR | 29.0% |
| Win rate | 5.8% |
| Profit factor | 0.03 |

**Problem:** Direction accuracy only 17% — strategy is picking the wrong direction ~83% of the time.

### Round 3: Wider Stops (ATR 2.0/2.0)

| Metric | Result |
|--------|--------|
| Trades | 62 |
| Direction accuracy | 32.3% |
| Reached +1 ATR | 46.8% |
| Died in 3 bars | 24.2% |
| Win rate | 16.1% |
| Profit factor | 0.11 |

**Improvement:** Entry quality now decent (47% reach +1 ATR), but still losing money.

### Round 4: Grid Search (54 valid ATR combinations)
Best combo found: Trail=2.5, Stop=2.5, Target=3.0, BE=1.5

| Metric | Best Result |
|--------|-------------|
| Trades | 60 |
| Win rate | 21.7% |
| Profit factor | 0.17 |

**All 54 combinations had PF < 0.17.** No ATR parameter set can fix the strategy.

---

## Inversion Test (Option A)

**Hypothesis:** If direction accuracy is 17%, maybe the signal detection is correct but the direction mapping is backwards.

**Test:** Swap long<->short (bullish div -> go short, bearish div -> go long)

| Metric | Normal | Inverted |
|--------|--------|----------|
| Direction accuracy | 17.4% | 55.6% |
| Reached +1 ATR | 29.0% | 55.6% |
| Win rate | 5.8% | 27.0% |
| Profit factor | 0.03 | 0.26 |

**Finding:** Inversion dramatically improved direction accuracy (17% -> 56%), confirming the divergence detection IS finding real turning points. But even inverted, PF was only 0.26 — RSI exits (38%) and time stops (25%) cut winners before reaching TP.

### USA Inverted Test (META + AMZN, 15-min, 6 months)

| Metric | Result |
|--------|--------|
| Trades | 77 |
| Direction accuracy | 37.7% |
| Reached +1 ATR | 48.1% |
| Win rate | 29.9% |
| Profit factor | 0.31 |

**PF < 0.5 — strategy abandoned on both markets.**

---

## EMA Crossover Test (Option C)

Replaced divergence with EMA crossover trend-following:
- Entry: EMA5 crosses EMA13 + price above/below EMA200
- Tested with various volume filters and ATR parameters

Best result: 40 trades, 30% direction accuracy, PF 0.17

**Also failed.** Same conclusion — no simple signal has edge on India 15-min.

---

## Deep Engine Audit (7 Tests)

### Results

| Audit | Test | Result |
|-------|------|--------|
| 1 | Lookahead bias | **PASS** — 0 violations in 37 trades |
| 2 | Fill price accuracy | **PASS** — 0 mismatches, max deviation 0.000000% |
| 3 | Signal logic isolation | **PASS** — Signal reproduced exactly on TCS.NS 2023-11-09 (RSI=38.63, volume 1.32x, bullish div confirmed) |
| 4 | Cost verification | **PASS** — All 5 sample trades match to the penny |
| 5 | Best vs worst analysis | **FAIL** — RSI difference between best and worst trades = 1.8 (no discriminating power) |
| 6 | Walk-forward consistency | **FAIL** — Period 1: inf PF (2 trades), Period 2: 0.0, Period 3: 0.0 |
| 7 | Zero trade sanity | **PASS** — Max signals (239) >> normal (37), strict RSI (6) near zero |

### Conclusion

```
Engine trustworthy?  : YES
Strategy has edge?   : NO
```

**The backtesting engine is mechanically correct.** Signal fires at bar[i], fills at bar[i+1] open with correct slippage and costs. The problem is entirely in the strategy.

---

## Critical Finding: Audit 5 Detail

### Best 10 trades vs Worst 10 trades

**Average RSI at entry:**
- Best 10 trades: RSI = 43.0
- Worst 10 trades: RSI = 44.8
- **Difference: 1.8 points**

This is the smoking gun. If a signal had discriminating power, we'd expect:
- Best trades to enter at significantly different RSI levels than worst trades
- Best trades to have stronger volume confirmation, clearer divergence, etc.

Instead, best and worst trades look **identical** in signal quality. The strategy is entering at random — the divergence signal provides no information about whether the trade will be profitable.

### The +1 ATR Paradox

47% of trades reached +1 ATR profit before reversing. This means:
1. The entry DOES identify a real price movement
2. But the movement is temporary — price reverses within 2-5 bars
3. The divergence is detecting **noise**, not a genuine reversal
4. On liquid Indian stocks, these micro-reversals are arbitraged away too quickly

---

## Questions for Strategy Review

1. **Is regular RSI divergence ever profitable on liquid intraday stocks?**
   - Our data suggests NO for NSE large-caps on 15-min
   - The signal detects real price turns but they're too brief to capture

2. **What confirmation would make divergence signals discriminating?**
   - Current signals: best vs worst RSI diff = 1.8 (random)
   - Need a filter that separates winning setups from losing ones

3. **Should we try hidden divergence or abandon divergence entirely?**
   - Hidden divergence (higher low price + lower low RSI) aligns WITH trend
   - May work better than counter-trend regular divergence
   - But the fundamental issue (no discriminating power) may persist

4. **Alternative strategies to evaluate:**
   - Opening Range Breakout (ORB) — well-documented edge on Indian markets
   - VWAP reversion — institutional flow-based
   - Both use structural market features rather than indicator divergence

---

## Files Referenced

| File | Purpose |
|------|---------|
| `core/strategies/divergence_rev.py` | Strategy implementation |
| `core/indicators/technical.py` | Divergence detection logic |
| `core/backtesting/engine.py` | Backtesting engine (audited, clean) |
| `core/backtesting/metrics.py` | Diagnostic metrics (early exit, ATR reach, hold bars, halt rate) |
| `core/settings.py` | All parameter configurations |
| `deep_audit.py` | 7-test audit script |
| `step4a_india.py` | India 15-min diagnostic runner |
| `step4a_grid.py` | ATR parameter grid search |

---

## Timeline

| Date | Action | Result |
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
