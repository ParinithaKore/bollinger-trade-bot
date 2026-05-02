"""
Backtesting engine — simulates trading on historical data.

Iterates bar-by-bar, manages positions, applies risk rules,
and records every trade with full metadata.
All parameters from core.settings and market config only.
ZERO hardcoded numbers in this file.

Key design rules:
  FIX 2 — Signal at bar[i] close, entry filled at bar[i+1] open.
           Pending signals queue bridges the one-bar delay.
  FIX 3 — Same-bar SL/TP collision: always assume SL hit first.
           Conservative policy — we never assume the winning exit.
  FIX 4 — Position creation is atomic. All required fields must be
           valid or the trade is skipped entirely.
  FIX 6 — All signals for a given bar are collected first, sorted
           by volume confirmation (descending), and only the top
           MAX_OPEN_POSITIONS candidates are filled.
"""

import logging
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from core import settings
from core.indicators.technical import (
    calculate_rsi, calculate_ema, calculate_atr, calculate_adx,
    calculate_volume_ma, calculate_vwap, calculate_vwap_bands,
    calculate_bollinger_bands,
    detect_bullish_divergence, detect_bearish_divergence,
)
from core.risk.manager import (
    calculate_stop_loss, calculate_take_profit,
    calculate_trailing_stop, should_move_to_breakeven,
    calculate_position_size, check_daily_loss_limit,
)

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Bar-by-bar backtesting engine.

    Per-bar execution order:
      1. Fill pending entries from previous bar's signals (at today's open)
      2. Check intra-bar SL/TP hits using high/low (SL wins on collision)
      3. Update trailing stops and breakeven for open positions
      4. Check strategy exit signals (RSI exit, time stop, etc.)
      5. Collect new entry signals, rank by volume, queue as pending

    Respects:
      - MAX_OPEN_POSITIONS across all symbols
      - MAX_DAILY_LOSS_PCT halt
      - Transaction costs and slippage from market config
    """

    def __init__(self, strategy, market_config):
        """
        Initialise engine with a strategy and market configuration.

        Args:
            strategy: Strategy instance (must implement entry_signal, exit_signal).
            market_config: Market configuration module.
        """
        self.strategy = strategy
        self.market_config = market_config
        self.initial_capital = market_config.INITIAL_CAPITAL

    def run(self, symbols: list, fetch_fn, clean_fn) -> dict:
        """
        Run backtest across multiple symbols.

        Args:
            symbols: List of ticker symbols.
            fetch_fn: Function to fetch OHLCV data.
            clean_fn: Function to clean/preprocess OHLCV data.

        Returns:
            Dict with keys:
              - trades: list of completed trade dicts
              - errors: list of error strings
              - daily_loss_halts: list of dates where daily loss triggered
              - max_concurrent_positions: int
              - total_costs: float
              - gross_pnl: float
              - net_pnl: float
              - final_capital: float
        """
        # Prepare data for all symbols
        symbol_data = {}
        errors = []
        for sym in symbols:
            try:
                raw = fetch_fn(
                    sym, self.strategy.name,
                    settings.BACKTEST_START, settings.BACKTEST_END,
                    self.market_config,
                )
                df = clean_fn(raw, self.market_config)
                df = self._add_indicators(df)
                symbol_data[sym] = df
                logger.info("Loaded %s: %d bars", sym, len(df))
            except Exception as e:
                errors.append(f"{sym}: {e}")
                logger.error("Failed to load %s: %s", sym, e)

        if not symbol_data:
            return self._empty_result(errors)

        # Build unified date index across all symbols
        all_dates = sorted(
            set().union(*(df.index.tolist() for df in symbol_data.values()))
        )

        # State tracking
        capital = float(self.initial_capital)
        open_positions = []     # list of position dicts
        pending_signals = []    # FIX 2: signals queued for next-bar fill
        closed_trades = []
        daily_loss_halts = []
        max_concurrent = 0
        max_pending = 0         # track peak pending queue size
        total_costs = 0.0
        gross_pnl = 0.0
        equity_curve = []       # (date, capital) after each bar

        day_start_capital = capital
        last_session = None     # market-local date for session reset
        day_halted = False
        daily_realized_pnl = 0.0

        for _, current_date in enumerate(all_dates):
            # ITEM 1 — Session reset using market-local timezone.
            # India resets on IST date boundary, USA on EST.
            # Never use naive datetime or UTC for session detection.
            current_session = current_date.tz_convert(
                self.market_config.TIMEZONE
            ).date() if hasattr(current_date, 'tz_convert') and current_date.tzinfo is not None else current_date.date()

            if current_session != last_session:
                day_halted = False
                daily_realized_pnl = 0.0
                day_start_capital = capital
                last_session = current_session

            # Check daily loss limit
            if check_daily_loss_limit(day_start_capital, capital):
                if not day_halted:
                    daily_loss_halts.append(current_date)
                    logger.warning("Daily loss limit hit on %s", current_date)
                day_halted = True

            # ── Phase 1: Fill pending entries at today's OPEN ──
            # FIX 2: Signal fired yesterday at bar[i] close.
            # Today we fill at bar[i+1] open — no lookahead.
            if not day_halted and pending_signals:
                self._fill_pending_entries(
                    pending_signals, open_positions, symbol_data,
                    current_date, capital,
                )
                pending_signals.clear()

            # ── Phase 2: Check intra-bar SL/TP for open positions ──
            # FIX 3: Use high/low to detect intra-bar hits.
            # If both SL and TP could trigger on same bar, SL wins.
            positions_to_close = []
            for pos in open_positions:
                sym = pos["symbol"]
                if sym not in symbol_data:
                    continue
                df = symbol_data[sym]
                if current_date not in df.index:
                    continue

                bar_idx = df.index.get_loc(current_date)
                close = df["close"].iloc[bar_idx]
                high = df["high"].iloc[bar_idx]
                low = df["low"].iloc[bar_idx]
                atr = df["atr"].iloc[bar_idx]

                pos["candles_held"] += 1

                # Update MFE (max favorable excursion)
                if pos["direction"] == "long":
                    favorable = high - pos["entry_price"]
                else:
                    favorable = pos["entry_price"] - low
                pos["max_favorable_excursion"] = max(
                    pos.get("max_favorable_excursion", 0.0), favorable,
                )

                # Update peak/trough tracking
                if pos["direction"] == "long":
                    pos["peak_price"] = max(pos["peak_price"], high)
                else:
                    pos["trough_price"] = min(pos["trough_price"], low)

                # Update trailing stop
                if pd.notna(atr) and atr > 0:
                    peak_or_trough = (
                        pos["peak_price"] if pos["direction"] == "long"
                        else pos["trough_price"]
                    )
                    pos["trailing_stop"] = calculate_trailing_stop(
                        pos["trailing_stop"], peak_or_trough,
                        atr, pos["direction"],
                    )

                # Check breakeven trigger — use high/low (not close)
                # so breakeven activates when price TOUCHES the level intrabar,
                # matching how MFE is measured
                if not pos.get("breakeven_active", False):
                    be_price = high if pos["direction"] == "long" else low
                    if pd.notna(atr) and should_move_to_breakeven(
                        pos["entry_price"], be_price, atr, pos["direction"],
                    ):
                        pos["breakeven_active"] = True

                # FIX 3 — Intra-bar SL/TP check using high/low.
                # SL always wins on same-bar collision (conservative).
                exit_result = self._check_intrabar_exit(pos, high, low)
                if exit_result is not None:
                    exit_price, reason = exit_result
                    positions_to_close.append(
                        (pos, exit_price, current_date, reason)
                    )
                    continue

                # Strategy-level exits (RSI exit, time stop, etc.)
                should_exit, reason = self.strategy.exit_signal(
                    df, bar_idx, pos,
                )
                if should_exit:
                    positions_to_close.append(
                        (pos, close, current_date, reason)
                    )

            # ── Phase 3: Close positions ───────────────────────
            # Same-session entry/exit is valid:
            # Signal from prior completed bar
            # -> fill at current bar open
            # -> current bar high/low may then trigger
            #    SL/TP on the entry bar itself.
            # This is NOT lookahead — entry price is
            # today's open, checked against today's range.
            for pos, exit_price, exit_date, reason in positions_to_close:
                trade, cost, g = self._close_position(
                    pos, exit_price, exit_date, reason,
                )
                closed_trades.append(trade)
                capital += trade["pnl_currency"]
                daily_realized_pnl += trade["pnl_currency"]
                total_costs += cost
                gross_pnl += g
                open_positions.remove(pos)

            # ── Phase 4: Collect new signals, rank, queue ──────
            # FIX 6: Collect all signals for this bar, sort by
            # volume confirmation (descending), queue top candidates.
            if not day_halted:
                candidates = []
                for sym in symbol_data:
                    # Skip if already have position in this symbol
                    if any(p["symbol"] == sym for p in open_positions):
                        continue
                    # Skip if already have a pending signal for this symbol
                    if any(p["symbol"] == sym for p in pending_signals):
                        continue

                    df = symbol_data[sym]
                    if current_date not in df.index:
                        continue

                    bar_idx = df.index.get_loc(current_date)
                    signal = self.strategy.entry_signal(df, bar_idx)

                    if signal == "none":
                        continue

                    # Volume ratio for ranking
                    vol = df["volume"].iloc[bar_idx]
                    vol_ma = df["volume_ma"].iloc[bar_idx]
                    vol_ratio = (
                        vol / vol_ma if pd.notna(vol_ma) and vol_ma > 0
                        else 0.0
                    )

                    atr = df["atr"].iloc[bar_idx]
                    if pd.isna(atr) or atr <= 0:
                        continue

                    candidates.append({
                        "symbol": sym,
                        "direction": signal,
                        "signal_date": current_date,
                        "signal_bar_idx": bar_idx,
                        "atr": atr,
                        "vol_ratio": vol_ratio,
                    })

                # FIX 6: Sort by volume confirmation descending
                candidates.sort(key=lambda c: c["vol_ratio"], reverse=True)

                # How many slots available?
                slots = settings.MAX_OPEN_POSITIONS - len(open_positions)
                slots -= len(pending_signals)

                # Fill or queue top candidates up to available slots
                for cand in candidates[:max(slots, 0)]:
                    if settings.ENTRY_ON_SIGNAL_CLOSE:
                        # Same-bar entry: fill at signal bar's close
                        self._fill_at_close(
                            cand, open_positions, symbol_data,
                            current_date, capital,
                        )
                    else:
                        pending_signals.append(cand)

            # Track peak pending queue size
            if len(pending_signals) > max_pending:
                max_pending = len(pending_signals)

            # Track max concurrent positions
            if len(open_positions) > max_concurrent:
                max_concurrent = len(open_positions)

            # Record equity curve point — mark-to-market open positions
            mtm_capital = capital
            for pos in open_positions:
                sym = pos["symbol"]
                if sym in symbol_data and current_date in symbol_data[sym].index:
                    bar_idx = symbol_data[sym].index.get_loc(current_date)
                    close = symbol_data[sym]["close"].iloc[bar_idx]
                    if pos["direction"] == "long":
                        mtm_capital += (close - pos["entry_price"]) * pos["shares"]
                    else:
                        mtm_capital += (pos["entry_price"] - close) * pos["shares"]
            equity_curve.append((current_date, mtm_capital))

        # ── Force-close any remaining positions at last bar ──
        for pos in list(open_positions):
            sym = pos["symbol"]
            df = symbol_data[sym]
            last_close = df["close"].iloc[-1]
            last_date = df.index[-1]
            trade, cost, g = self._close_position(
                pos, last_close, last_date, "end_of_backtest",
            )
            closed_trades.append(trade)
            capital += trade["pnl_currency"]
            total_costs += cost
            gross_pnl += g
            open_positions.remove(pos)

        net_pnl = sum(t["pnl_currency"] for t in closed_trades)

        return {
            "trades": closed_trades,
            "errors": errors,
            "daily_loss_halts": daily_loss_halts,
            "max_concurrent_positions": max_concurrent,
            "max_pending_signals": max_pending,
            "total_costs": total_costs,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "final_capital": capital,
            "equity_curve": equity_curve,
        }

    def _fill_pending_entries(
        self,
        pending_signals: list,
        open_positions: list,
        symbol_data: dict,
        current_date,
        capital: float,
    ) -> None:
        """
        FIX 2: Fill pending signals at today's OPEN price.

        Signal was generated at bar[i] close (yesterday).
        Entry fills at bar[i+1] open (today). No lookahead.

        FIX 4: Position creation is atomic — all 5 core fields
        (symbol, direction, entry_price, stop_loss, take_profit)
        must be valid or the trade is skipped entirely.
        """
        for sig in pending_signals:
            # Max positions check
            if len(open_positions) >= settings.MAX_OPEN_POSITIONS:
                break

            sym = sig["symbol"]
            df = symbol_data.get(sym)
            if df is None or current_date not in df.index:
                logger.debug(
                    "Pending signal for %s skipped — no bar on %s",
                    sym, current_date,
                )
                continue

            # Skip if already have a position in this symbol
            if any(p["symbol"] == sym for p in open_positions):
                continue

            bar_idx = df.index.get_loc(current_date)
            open_price = df["open"].iloc[bar_idx]
            high = df["high"].iloc[bar_idx]
            low = df["low"].iloc[bar_idx]
            atr = sig["atr"]  # ATR from signal bar (known information)

            # FIX 4 — Atomic position creation: validate all fields
            direction = sig["direction"]

            # Apply slippage to open price
            if direction == "long":
                entry_price = open_price * (1 + self.market_config.SLIPPAGE_PCT)
            else:
                entry_price = open_price * (1 - self.market_config.SLIPPAGE_PCT)

            sl = calculate_stop_loss(entry_price, atr, direction)
            tp = calculate_take_profit(entry_price, atr, direction)
            shares = calculate_position_size(capital, entry_price, sl)

            # FIX 4 — All 5 fields must be valid or skip
            if not self._validate_position_fields(
                sym, direction, entry_price, sl, tp, shares,
            ):
                continue

            pos = {
                "symbol": sym,
                "direction": direction,
                "entry_date": current_date,
                "entry_price": entry_price,
                "stop_loss": sl,
                "take_profit": tp,
                "trailing_stop": sl,
                "shares": shares,
                "candles_held": 0,
                "peak_price": high,
                "trough_price": low,
                "breakeven_active": False,
                "atr_at_entry": atr,
                "max_favorable_excursion": 0.0,
            }
            open_positions.append(pos)
            logger.info(
                "ENTRY %s %s at %.2f (open) | shares=%d | sl=%.2f tp=%.2f",
                direction.upper(), sym, entry_price, shares, sl, tp,
            )

    def _fill_at_close(
        self,
        sig: dict,
        open_positions: list,
        symbol_data: dict,
        current_date,
        capital: float,
    ) -> None:
        """
        Same-bar entry: fill at bar[i] CLOSE when signal fires.

        On daily bars, bar[i] close is knowable at end of day.
        This is standard end-of-day execution — not lookahead.
        """
        if len(open_positions) >= settings.MAX_OPEN_POSITIONS:
            return

        sym = sig["symbol"]
        df = symbol_data.get(sym)
        if df is None or current_date not in df.index:
            return

        if any(p["symbol"] == sym for p in open_positions):
            return

        bar_idx = df.index.get_loc(current_date)
        close_price = df["close"].iloc[bar_idx]
        high = df["high"].iloc[bar_idx]
        low = df["low"].iloc[bar_idx]
        atr = sig["atr"]

        direction = sig["direction"]

        # Apply slippage to close price
        if direction == "long":
            entry_price = close_price * (1 + self.market_config.SLIPPAGE_PCT)
        else:
            entry_price = close_price * (1 - self.market_config.SLIPPAGE_PCT)

        sl = calculate_stop_loss(entry_price, atr, direction)
        tp = calculate_take_profit(entry_price, atr, direction)
        shares = calculate_position_size(capital, entry_price, sl)

        if not self._validate_position_fields(
            sym, direction, entry_price, sl, tp, shares,
        ):
            return

        pos = {
            "symbol": sym,
            "direction": direction,
            "entry_date": current_date,
            "entry_price": entry_price,
            "stop_loss": sl,
            "take_profit": tp,
            "trailing_stop": sl,
            "shares": shares,
            "candles_held": 0,
            "peak_price": high,
            "trough_price": low,
            "breakeven_active": False,
            "atr_at_entry": atr,
            "max_favorable_excursion": 0.0,
        }
        open_positions.append(pos)
        logger.info(
            "ENTRY %s %s at %.2f (close) | shares=%d | sl=%.2f tp=%.2f",
            direction.upper(), sym, entry_price, shares, sl, tp,
        )

    def _validate_position_fields(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        shares: int,
    ) -> bool:
        """
        FIX 4: Validate all position fields are sensible.

        Returns False (skip trade) if any field is invalid.
        """
        if shares <= 0:
            logger.debug("Skip %s: shares=%d", symbol, shares)
            return False

        if entry_price <= 0:
            logger.warning("Skip %s: entry_price=%.4f", symbol, entry_price)
            return False

        if direction == "long":
            if stop_loss >= entry_price:
                logger.warning(
                    "Skip %s long: sl=%.2f >= entry=%.2f",
                    symbol, stop_loss, entry_price,
                )
                return False
            if take_profit <= entry_price:
                logger.warning(
                    "Skip %s long: tp=%.2f <= entry=%.2f",
                    symbol, take_profit, entry_price,
                )
                return False
        else:
            if stop_loss <= entry_price:
                logger.warning(
                    "Skip %s short: sl=%.2f <= entry=%.2f",
                    symbol, stop_loss, entry_price,
                )
                return False
            if take_profit >= entry_price:
                logger.warning(
                    "Skip %s short: tp=%.2f >= entry=%.2f",
                    symbol, take_profit, entry_price,
                )
                return False

        if direction not in ("long", "short"):
            logger.warning("Skip %s: invalid direction=%s", symbol, direction)
            return False

        return True

    def _check_intrabar_exit(
        self,
        pos: dict,
        high: float,
        low: float,
    ) -> tuple | None:
        """
        FIX 3: Check if SL or TP was hit intra-bar using high/low.

        On same-bar collision (both SL and TP breached), SL wins.
        Conservative policy — never assume the winning exit happened first.

        Returns:
            (exit_price, reason) if hit, else None.
        """
        direction = pos["direction"]
        sl = pos["stop_loss"]
        tp = pos["take_profit"]
        trailing = pos.get("trailing_stop", sl)

        # Use the tighter of hard SL and trailing stop
        if direction == "long":
            effective_sl = max(sl, trailing)
            sl_hit = low <= effective_sl
            tp_hit = high >= tp
        else:
            effective_sl = min(sl, trailing)
            sl_hit = high >= effective_sl
            tp_hit = low <= tp

        # FIX 3: SL always wins on same-bar collision
        if sl_hit and tp_hit:
            reason = "stop_loss" if effective_sl == sl else "trailing_stop"
            return (effective_sl, reason)

        if sl_hit:
            reason = "stop_loss" if effective_sl == sl else "trailing_stop"
            return (effective_sl, reason)

        if tp_hit:
            return (tp, "take_profit")

        # Check breakeven stop
        if pos.get("breakeven_active", False):
            entry = pos["entry_price"]
            if direction == "long" and low <= entry:
                return (entry, "breakeven")
            if direction == "short" and high >= entry:
                return (entry, "breakeven")

        return None

    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all required indicator columns to the DataFrame."""
        df = df.copy()
        df["rsi"] = calculate_rsi(df, settings.DIV_RSI_PERIOD)
        df["ema_fast"] = calculate_ema(df, settings.TREND_EMA_FAST)
        df["ema_slow"] = calculate_ema(df, settings.TREND_EMA_SLOW)
        df["ema5"] = calculate_ema(df, 5)
        df["ema13"] = calculate_ema(df, 13)
        df["ema_macro"] = calculate_ema(df, settings.TREND_EMA_MACRO)
        df["atr"] = calculate_atr(df, settings.ATR_PERIOD)
        df["volume_ma"] = calculate_volume_ma(df, settings.DIV_VOLUME_LOOKBACK)
        df["adx"] = calculate_adx(df, settings.ADX_PERIOD)
        df["bullish_div"] = detect_bullish_divergence(
            df, df["rsi"], settings.DIV_LOOKBACK_CANDLES,
        )
        df["bearish_div"] = detect_bearish_divergence(
            df, df["rsi"], settings.DIV_LOOKBACK_CANDLES,
        )
        # VWAP indicators (intraday strategies)
        df["vwap"] = calculate_vwap(df)
        df["vwap_upper"], df["vwap_lower"] = calculate_vwap_bands(
            df, df["vwap"], settings.VWAP_BAND_MULT,
        )
        # Bollinger Bands (mean-reversion strategy)
        df["bb_middle"], df["bb_upper"], df["bb_lower"] = calculate_bollinger_bands(
            df, settings.BOLL_PERIOD, settings.BOLL_STD,
        )
        return df

    def _close_position(
        self,
        pos: dict,
        exit_price: float,
        exit_date,
        reason: str,
    ) -> tuple:
        """
        Close a position and return (trade_record, cost, gross_pnl).

        Applies slippage on exit and transaction costs on round trip.
        For intra-bar SL/TP exits, exit_price is already the SL/TP level
        (not the close), so slippage is applied on top of that.
        """
        direction = pos["direction"]

        # Apply slippage to exit
        if direction == "long":
            slipped_exit = exit_price * (1 - self.market_config.SLIPPAGE_PCT)
        else:
            slipped_exit = exit_price * (1 + self.market_config.SLIPPAGE_PCT)

        shares = pos["shares"]
        entry_value = pos["entry_price"] * shares
        exit_value = slipped_exit * shares

        # Gross P&L (before costs)
        if direction == "long":
            gross = (slipped_exit - pos["entry_price"]) * shares
        else:
            gross = (pos["entry_price"] - slipped_exit) * shares

        # Transaction costs on round trip
        cost = (entry_value + exit_value) * self.market_config.TRANSACTION_COST_PCT

        # Net P&L
        net = gross - cost

        # P&L percentage relative to entry value
        pnl_pct = net / entry_value if entry_value > 0 else 0.0

        trade = {
            "symbol": pos["symbol"],
            "direction": direction,
            "entry_date": pos["entry_date"],
            "exit_date": exit_date,
            "entry_price": pos["entry_price"],
            "exit_price": slipped_exit,
            "stop_loss": pos["stop_loss"],
            "take_profit": pos["take_profit"],
            "shares": shares,
            "pnl_currency": net,
            "pnl_pct": pnl_pct,
            "exit_reason": reason,
            "candles_held": pos["candles_held"],
            "gross_pnl": gross,
            "cost": cost,
            "atr_at_entry": pos.get("atr_at_entry", 0.0),
            "max_favorable_excursion": pos.get("max_favorable_excursion", 0.0),
        }

        logger.info(
            "EXIT %s %s at %.2f | reason=%s | gross=%.2f cost=%.2f net=%.2f",
            direction.upper(), pos["symbol"], slipped_exit,
            reason, gross, cost, net,
        )

        return trade, cost, gross

    def _empty_result(self, errors: list) -> dict:
        """Return empty result structure when no data loaded."""
        return {
            "trades": [],
            "errors": errors,
            "daily_loss_halts": [],
            "max_concurrent_positions": 0,
            "max_pending_signals": 0,
            "total_costs": 0.0,
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "final_capital": float(self.initial_capital),
            "equity_curve": [],
        }
