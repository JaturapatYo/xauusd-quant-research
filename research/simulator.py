"""Bar-by-bar trade simulator that reproduces the live engine's exit rules.

Conventions (MT5 bars are BID prices):
- Signal is known at the CLOSE of bar t; entry is at the OPEN of bar t+1.
- BUY fills at ask = open + spread; it exits on bid (bar high/low).
- SELL fills at bid = open; it exits on ask = bid + spread.
- Inside one bar the stop is checked first (worst case), then take-profit, then the
  stop is ratcheted (breakeven / trailing / profit-lock) using the bar's best price.
  The new stop applies from the next bar on.
- Gaps through the stop fill at the bar open (adverse slippage is kept).

All P&L is returned in R multiples (P&L / initial stop distance) and in USD per
0.01 lot (1 oz), so results can be scaled to any position size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

POINT = 0.01  # XAUUSD point size in dollars


@dataclass(frozen=True)
class ExitRules:
    """Exit model. Defaults mirror main.py + trade_manager.py as of 2026-10-16."""
    sl_atr_mult: float = 1.5
    tp_r_base: float = 15.0          # TradingConfig.TAKE_PROFIT_R_MULTIPLE
    sl_min: float = 6.0              # $ clamp used in main.py
    sl_max: float = 20.0
    tp_min: float = 20.0
    tp_max: float = 80.0
    vol_scaling: bool = True         # vol_factor from GARCH / Yang-Zhang (main.py)
    be_trigger_r: float = 1.0
    be_buffer: float = 0.50          # $ (50 points)
    be_buffer_r: float | None = None  # if set, breakeven buffer = be_buffer_r * initial risk (scale-free)
    trail_start_r: float = 2.0
    trail_dist_r: float = 1.5
    lock_trigger_r: float = 3.0
    lock_level_r: float = 1.0
    max_hold_bars: int = 960         # 10 trading days safety cap (live has none)
    slippage: float = 0.0            # extra $ per side


def live_barriers(row: pd.Series, rules: ExitRules) -> tuple[float, float]:
    """Return (sl_dist, tp_dist) in $ exactly as main.py computes them."""
    atr_m15 = float(row["atr_m15"])
    if rules.vol_scaling:
        avg_vol = (float(row["garch_current_vol"]) + float(row["yang_zhang_vol"])) / 2.0
        vol_factor = max(0.5, min(2.5, avg_vol / 0.005))
    else:
        vol_factor = 1.0
    sl_dist = max(rules.sl_min, min(rules.sl_max, round(rules.sl_atr_mult * vol_factor * atr_m15, 2)))
    tp_mult = max(2.5, min(6.0, (rules.tp_r_base / 1.5) * vol_factor))
    tp_dist = max(rules.tp_min, min(rules.tp_max, round(tp_mult * sl_dist, 2)))
    return sl_dist, tp_dist


def simulate_trade(
    side: int, t: int, sl_dist: float, tp_dist: float,
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, spr: np.ndarray,
    rules: ExitRules,
) -> tuple[float, int, str]:
    """Simulate one trade opened at the open of bar t+1.

    Returns (pnl_price, exit_bar, exit_reason). pnl_price is in $ per 1 oz.
    """
    n = len(o)
    e = t + 1
    if e >= n:
        return np.nan, t, "NO_DATA"

    slip = rules.slippage
    if side == 1:
        entry = o[e] + spr[e] * POINT + slip
        sl, tp = entry - sl_dist, entry + tp_dist
    else:
        entry = o[e] - slip
        sl, tp = entry + sl_dist, entry - tp_dist
    risk = sl_dist
    be_buf = rules.be_buffer_r * risk if rules.be_buffer_r is not None else rules.be_buffer

    last = min(n - 1, e + rules.max_hold_bars)
    for j in range(e, last + 1):
        a = spr[j] * POINT  # bid -> ask offset for this bar
        if side == 1:
            bar_open, bar_hi, bar_lo = o[j], h[j], l[j]
            if bar_lo <= sl:
                fill = min(bar_open, sl) if j > e else sl
                return fill - slip - entry, j, "SL" if sl < entry else "SL_PROFIT"
            if bar_hi >= tp:
                return tp - entry, j, "TP"
            best_r = (bar_hi - entry) / risk
            new_sl = sl
            if best_r >= rules.be_trigger_r and sl <= entry:
                new_sl = max(new_sl, entry + be_buf)
            if best_r >= rules.trail_start_r:
                trail = bar_hi - rules.trail_dist_r * risk
                if trail > entry:
                    new_sl = max(new_sl, trail)
            if best_r >= rules.lock_trigger_r:
                new_sl = max(new_sl, entry + rules.lock_level_r * risk)
            sl = new_sl
        else:
            bar_open, bar_hi, bar_lo = o[j] + a, h[j] + a, l[j] + a  # ask prices
            if bar_hi >= sl:
                fill = max(bar_open, sl) if j > e else sl
                return entry - (fill + slip), j, "SL" if sl > entry else "SL_PROFIT"
            if bar_lo <= tp:
                return entry - tp, j, "TP"
            best_r = (entry - bar_lo) / risk
            new_sl = sl
            if best_r >= rules.be_trigger_r and sl >= entry:
                new_sl = min(new_sl, entry - be_buf)
            if best_r >= rules.trail_start_r:
                trail = bar_lo + rules.trail_dist_r * risk
                if trail < entry:
                    new_sl = min(new_sl, trail)
            if best_r >= rules.lock_trigger_r:
                new_sl = min(new_sl, entry - rules.lock_level_r * risk)
            sl = new_sl

    exit_px = c[last] if side == 1 else c[last] + spr[last] * POINT
    return (exit_px - entry) if side == 1 else (entry - exit_px), last, "TIMEOUT"


def simulate_signals(
    feats: pd.DataFrame, sides: pd.Series, rules: ExitRules = ExitRules(),
    barrier_fn=None,
) -> pd.DataFrame:
    """Simulate every non-zero signal independently (overlapping trades allowed).

    barrier_fn(row) -> (sl_dist, tp_dist); defaults to the live formula.
    """
    o = feats["open"].to_numpy(float)
    h = feats["high"].to_numpy(float)
    l = feats["low"].to_numpy(float)
    c = feats["close"].to_numpy(float)
    spr = feats["spread"].to_numpy(float)
    pos_of = {bar: i for i, bar in enumerate(feats.index)}
    barrier_fn = barrier_fn or (lambda r: live_barriers(r, rules))

    out = []
    for bar, side in sides[sides != 0].items():
        i = pos_of[bar]
        row = feats.iloc[i]
        sl_dist, tp_dist = barrier_fn(row)
        pnl, exit_i, reason = simulate_trade(int(side), i, sl_dist, tp_dist, o, h, l, c, spr, rules)
        if np.isnan(pnl):
            continue
        out.append({
            "bar": bar, "time": row["time"], "side": int(side), "sl_dist": sl_dist,
            "tp_dist": tp_dist, "pnl_usd_001": pnl, "r": pnl / sl_dist,
            "exit_bar": feats.index[exit_i], "hold_bars": exit_i - i, "exit_reason": reason,
        })
    return pd.DataFrame(out).set_index("bar") if out else pd.DataFrame()


def sequential_book(trades: pd.DataFrame, take: pd.Series | None = None, cooldown_bars: int = 1) -> pd.DataFrame:
    """One position at a time + cooldown after close (live default: 15 min = 1 M15 bar).

    `take` is an optional boolean mask over trades (e.g. a meta-model filter).
    """
    if trades.empty:
        return trades
    tr = trades if take is None else trades[take.reindex(trades.index).fillna(False).astype(bool)]
    chosen, free_from = [], -1
    for bar, row in tr.sort_index().iterrows():
        if bar < free_from:
            continue
        chosen.append(bar)
        free_from = row["exit_bar"] + cooldown_bars
    return tr.loc[chosen]
