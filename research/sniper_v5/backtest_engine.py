"""Conservative Event-Driven Backtest Simulator for Sniper v5.

Enforces strict execution realism:
  - Signals emitted at bar t close enter at bar t+1+ (never on bar t).
  - Limit orders fill ONLY when price strictly crosses the limit level; on a limit
    fill bar, SL is checked conservatively and same-bar TP is disallowed.
  - Whenever SL and TP both hit on the same subsequent bar, SL ALWAYS resolves first.
  - Full BID/ASK spread accounting + per-side slippage + XM Wednesday 3x swap.
  - Gentle DD Throttle: 1.00 (dd > -10%), 0.75 (-16% < dd <= -10%), 0.50 (-22% < dd <= -16%
    and -25% < dd <= -22%), Isolated Halt at dd <= -25%.
  - Max Open Risk Cap (3.00% of current equity) & Daily Loss Stop (-4.50%).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.stats import block_bootstrap_mean_ci, deflated_sharpe


@dataclass(frozen=True)
class CostProfile:
    name: str
    mode: str                 # "raw_fixed" | "std_bar"
    fixed_spread_pts: float   # used when mode == "raw_fixed"
    slip_per_side_pts: float
    cost_mult: float = 1.0
    swap_long_per_lot: float = -69.5   # live XM GOLD swap_long (deposit ccy/lot/night)
    swap_short_per_lot: float = 0.0    # conservative: do not bank positive short swap
    triple_swap_weekday: int = 2       # Wednesday


COST_PROFILES: Dict[str, CostProfile] = {
    "RAW_15": CostProfile("RAW_15", "raw_fixed", fixed_spread_pts=15.0, slip_per_side_pts=0.0, cost_mult=1.0),
    "STD_XM": CostProfile("STD_XM", "std_bar", fixed_spread_pts=35.0, slip_per_side_pts=2.0, cost_mult=1.0),
    "RAW_STRESS_1_5X": CostProfile("RAW_STRESS_1_5X", "raw_fixed", fixed_spread_pts=15.0, slip_per_side_pts=1.0, cost_mult=1.5),
    "STD_STRESS_1_5X": CostProfile("STD_STRESS_1_5X", "std_bar", fixed_spread_pts=35.0, slip_per_side_pts=2.0, cost_mult=1.5),
}


@dataclass(frozen=True)
class AccountProfile:
    name: str
    start_equity: float
    contract_mult: float = 100.0
    min_lot: float = 0.01
    lot_step: float = 0.001
    min_lot_hard_cap_pct: float = 0.045  # refuse trade if min_lot risks > 4.5% of equity


ACCOUNT_PROFILES: Dict[str, AccountProfile] = {
    "USD_1000": AccountProfile("USD_1000", start_equity=1000.0, contract_mult=100.0, min_lot=0.01, lot_step=0.001, min_lot_hard_cap_pct=0.045),
    "CENT_5000": AccountProfile("CENT_5000", start_equity=5000.0, contract_mult=100.0, min_lot=0.01, lot_step=0.01, min_lot_hard_cap_pct=0.045),
}


@dataclass(frozen=True)
class RiskThrottleConfig:
    base_risk_aplus: float = 0.030       # 3.0% for A+ Tier 2
    base_risk_b: float = 0.015           # 1.5% for B Tier 1
    uniform_risk_pct: Optional[float] = None  # override if testing uniform risk
    dd_tier1: float = -0.10              # > -10%: 1.00x
    dd_tier2: float = -0.16              # -16% < dd <= -10%: 0.75x
    dd_tier3: float = -0.25              # -25% < dd <= -16%: 0.50x
    dd_halt: float = -0.25               # <= -25%: 0.00x (Isolated Sleeve Halt)
    max_open_risk_pct: float = 0.030     # max 3.0% total initial open risk across active trades
    daily_loss_stop_pct: float = -0.045  # -4.5% realized daily loss halt until next server day


def compute_dd_throttle_mult(dd: float, rcfg: RiskThrottleConfig = RiskThrottleConfig()) -> float:
    """Gentle DD Throttle multiplier matching user specification."""
    if dd <= rcfg.dd_halt:
        return 0.0
    if dd <= rcfg.dd_tier2:
        return 0.50
    if dd <= rcfg.dd_tier1:
        return 0.75
    return 1.00


def _floor_lot(raw_lot: float, lot_step: float) -> float:
    if raw_lot <= 0 or lot_step <= 0:
        return 0.0
    steps = math.floor(round(raw_lot / lot_step, 8))
    return round(steps * lot_step, 6)


def size_position(
    equity: float,
    risk_pct: float,
    sl_dist: float,
    acct: AccountProfile,
    remaining_open_risk_pct: float,
) -> Tuple[float, float]:
    """Compute realistic broker lot and actual dollar/USC risk fraction."""
    if equity <= 0 or risk_pct <= 0 or sl_dist <= 0 or remaining_open_risk_pct <= 0:
        return 0.0, 0.0
    eff_pct = min(risk_pct, remaining_open_risk_pct)
    risk_cash = equity * eff_pct
    raw_lot = risk_cash / (sl_dist * acct.contract_mult)
    lot = _floor_lot(raw_lot, acct.lot_step)

    if lot < acct.min_lot:
        min_risk_cash = acct.min_lot * sl_dist * acct.contract_mult
        min_risk_pct = min_risk_cash / equity
        if min_risk_pct <= min(acct.min_lot_hard_cap_pct, remaining_open_risk_pct + 1e-9):
            return acct.min_lot, min_risk_pct
        return 0.0, 0.0

    actual_risk_pct = (lot * sl_dist * acct.contract_mult) / equity
    return lot, actual_risk_pct


def _spread_px_at(spread_pts_arr: np.ndarray, idx: int, cost: CostProfile) -> float:
    pts = cost.fixed_spread_pts if cost.mode == "raw_fixed" else float(spread_pts_arr[idx])
    if not np.isfinite(pts) or pts <= 0:
        pts = cost.fixed_spread_pts
    return pts * cost.cost_mult * 0.01


def _slip_px(cost: CostProfile) -> float:
    return cost.slip_per_side_pts * cost.cost_mult * 0.01


@dataclass
class _PendingOrder:
    direction: int
    entry_mode: str
    limit_price: float
    sl_price: float
    tp_price: float
    risk_tier: int
    setup_tag: str
    be_r: float
    trail_start_r: float
    max_hold_bars: int
    expires_bar: int
    signal_bar: int


@dataclass
class _OpenPos:
    direction: int
    entry_mode: str
    entry_bar: int
    entry_price: float
    sl_price: float
    initial_sl: float
    tp_price: float
    lot: float
    risk_cash: float
    setup_tag: str
    be_r: float
    trail_start_r: float
    max_hold_bars: int
    best_price: float
    be_moved: bool = False
    swap_accum: float = 0.0


def run_backtest(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    eval_mask: np.ndarray,
    cost: CostProfile = COST_PROFILES["RAW_15"],
    acct: AccountProfile = ACCOUNT_PROFILES["USD_1000"],
    rcfg: RiskThrottleConfig = RiskThrottleConfig(),
    n_trials_dsr: int = 1,
    warmup_equity_reset: bool = True,
) -> Dict[str, Any]:
    """Run conservative bar-by-bar simulation restricted to `eval_mask`."""
    n = len(df)
    times = pd.to_datetime(df["time"])
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    spread_pts = df["spread"].to_numpy(dtype=np.float64) if "spread" in df else np.full(n, 30.0)

    sdays = (times - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    weekdays = (times - pd.Timedelta(hours=1)).dt.weekday.to_numpy(dtype=np.int32)

    sig_dir = signals["sig_dir"].to_numpy(dtype=np.int8)
    sig_mode = signals["entry_mode"].to_numpy()
    sig_px = signals["entry_price"].to_numpy(dtype=np.float64)
    sig_ttl = signals["ttl_bars"].to_numpy(dtype=np.int32)
    sig_sl = signals["sl_price"].to_numpy(dtype=np.float64)
    sig_tp = signals["tp_price"].to_numpy(dtype=np.float64)
    sig_tier = signals["risk_tier"].to_numpy(dtype=np.int8)
    sig_tag = signals["setup_tag"].to_numpy()
    sig_be = signals["be_r"].to_numpy(dtype=np.float64)
    sig_tr = signals["trail_start_r"].to_numpy(dtype=np.float64)
    sig_mh = signals["max_hold_bars"].to_numpy(dtype=np.int32)

    equity = acct.start_equity
    peak_equity = equity
    halted = False
    halt_events = 0
    day_start_eq = equity
    day_realized_pnl = 0.0
    prev_day = None
    prev_weekday = -1

    pending: Optional[_PendingOrder] = None
    open_positions: List[_OpenPos] = []
    trades: List[Dict[str, Any]] = []
    daily_eq: Dict[pd.Timestamp, float] = {}

    eval_indices = np.where(eval_mask)[0]
    if len(eval_indices) == 0:
        return {"error": "empty_eval_mask", "trades": 0}
    start_i = int(eval_indices[0])
    end_i = int(eval_indices[-1])

    slip = _slip_px(cost)

    def _close_pos(pos: _OpenPos, exit_bar: int, exit_px: float, reason: str) -> None:
        nonlocal equity, peak_equity, halted, halt_events, day_realized_pnl
        if pos.direction == 1:
            gross = (exit_px - pos.entry_price) * pos.lot * acct.contract_mult
        else:
            gross = (pos.entry_price - exit_px) * pos.lot * acct.contract_mult
        pnl = gross + pos.swap_accum
        pnl_r = pnl / pos.risk_cash if pos.risk_cash > 0 else 0.0
        equity += pnl
        day_realized_pnl += pnl
        if equity > peak_equity:
            peak_equity = equity
        dd_now = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
        if dd_now <= rcfg.dd_halt:
            if not halted:
                halt_events += 1
            halted = True

        trades.append(
            {
                "entry_time": times.iloc[pos.entry_bar],
                "exit_time": times.iloc[exit_bar],
                "direction": "BUY" if pos.direction == 1 else "SELL",
                "lot": pos.lot,
                "entry_price": pos.entry_price,
                "exit_price": exit_px,
                "initial_sl": pos.initial_sl,
                "sl_pts": round(abs(pos.entry_price - pos.initial_sl) * 100.0, 1),
                "pnl": pnl,
                "r": pnl_r,
                "swap": pos.swap_accum,
                "hold_bars": exit_bar - pos.entry_bar,
                "hold_hours": (times.iloc[exit_bar] - times.iloc[pos.entry_bar]).total_seconds() / 3600.0,
                "exit_reason": reason,
                "setup_tag": pos.setup_tag,
                "equity_after": equity,
            }
        )

    for i in range(start_i, end_i + 1):
        in_eval = bool(eval_mask[i])
        cur_day = sdays[i]
        cur_wd = int(weekdays[i])
        spr_px = _spread_px_at(spread_pts, i, cost)

        # Day rollover & overnight swap
        if prev_day is None or cur_day != prev_day:
            if prev_day is not None and open_positions:
                swap_mult = 3.0 if prev_weekday == cost.triple_swap_weekday else 1.0
                for pos in open_positions:
                    rate = cost.swap_long_per_lot if pos.direction == 1 else cost.swap_short_per_lot
                    pos.swap_accum += rate * pos.lot * swap_mult
            prev_day = cur_day
            day_start_eq = equity
            day_realized_pnl = 0.0
        prev_weekday = cur_wd

        # Force exit if leaving eval window (embargo / end of split)
        if not in_eval:
            pending = None
            if open_positions:
                for pos in list(open_positions):
                    exit_px = (c[i] - slip) if pos.direction == 1 else (c[i] + spr_px + slip)
                    _close_pos(pos, i, exit_px, "SPLIT_END")
                open_positions.clear()
            continue

        # 1. Check pending order fill on bar i
        filled_this_bar: List[_OpenPos] = []
        if pending is not None:
            if i > pending.expires_bar or halted:
                pending = None
            else:
                dd_now = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
                dd_mult = compute_dd_throttle_mult(dd_now, rcfg)
                daily_loss_hit = (day_realized_pnl / max(day_start_eq, 1e-9)) <= rcfg.daily_loss_stop_pct

                if dd_mult > 0 and not daily_loss_hit:
                    fill_px: Optional[float] = None
                    if pending.entry_mode == "market":
                        fill_px = (o[i] + spr_px + slip) if pending.direction == 1 else (o[i] - slip)
                    else:
                        # Limit fill requires strict price crossing!
                        lim = pending.limit_price
                        if pending.direction == 1:
                            # BUY limit fills when Ask (Bid + spr) strictly dips below limit_price
                            if l[i] + spr_px < lim:
                                fill_px = (o[i] + spr_px + slip) if (o[i] + spr_px <= lim) else (lim + slip)
                        else:
                            # SELL limit fills when Bid strictly pushes above limit_price
                            if h[i] > lim:
                                fill_px = (o[i] - slip) if (o[i] >= lim) else (lim - slip)

                    if fill_px is not None:
                        valid_fill = (
                            (pending.direction == 1 and fill_px > pending.sl_price)
                            or (pending.direction == -1 and fill_px < pending.sl_price)
                        )
                        base_r = (
                            rcfg.uniform_risk_pct
                            if rcfg.uniform_risk_pct is not None
                            else (rcfg.base_risk_aplus if pending.risk_tier >= 2 else rcfg.base_risk_b)
                        )
                        target_pct = base_r * dd_mult
                        open_risk_used = sum(p.risk_cash for p in open_positions) / max(equity, 1e-9)
                        rem_cap = max(0.0, rcfg.max_open_risk_pct - open_risk_used)

                        if valid_fill:
                            sl_dist = abs(fill_px - pending.sl_price)
                            lot, _ = size_position(equity, target_pct, sl_dist, acct, rem_cap)
                            if lot > 0:
                                pos = _OpenPos(
                                    direction=pending.direction,
                                    entry_mode=pending.entry_mode,
                                    entry_bar=i,
                                    entry_price=fill_px,
                                    sl_price=pending.sl_price,
                                    initial_sl=pending.sl_price,
                                    tp_price=pending.tp_price,
                                    lot=lot,
                                    risk_cash=lot * sl_dist * acct.contract_mult,
                                    setup_tag=pending.setup_tag,
                                    be_r=pending.be_r,
                                    trail_start_r=pending.trail_start_r,
                                    max_hold_bars=pending.max_hold_bars,
                                    best_price=fill_px,
                                )
                                open_positions.append(pos)
                                filled_this_bar.append(pos)
                        elif pending.entry_mode == "limit":
                            # Resting limit order gapped straight through its own SL at fill_px -> realize gap loss!
                            nom_sl_dist = abs(pending.limit_price - pending.sl_price)
                            lot, _ = size_position(equity, target_pct, nom_sl_dist, acct, rem_cap)
                            if lot > 0:
                                pos_gap = _OpenPos(
                                    direction=pending.direction,
                                    entry_mode=pending.entry_mode,
                                    entry_bar=i,
                                    entry_price=pending.limit_price + (slip if pending.direction == 1 else -slip),
                                    sl_price=pending.sl_price,
                                    initial_sl=pending.sl_price,
                                    tp_price=pending.tp_price,
                                    lot=lot,
                                    risk_cash=lot * nom_sl_dist * acct.contract_mult,
                                    setup_tag=pending.setup_tag,
                                    be_r=pending.be_r,
                                    trail_start_r=pending.trail_start_r,
                                    max_hold_bars=pending.max_hold_bars,
                                    best_price=fill_px,
                                )
                                exit_gap = (o[i] - slip) if pending.direction == 1 else (o[i] + spr_px + slip)
                                _close_pos(pos_gap, i, exit_gap, "GAP_FILL_SL")
                        # One-shot fill attempt on touch/cross (even if rejected by caps -> clear pending)
                        pending = None
                elif pending.entry_mode == "limit":
                    # If limit touched/crossed while blocked by daily_loss_hit or dd_mult==0, cancel one-shot limit
                    lim = pending.limit_price
                    crossed = (l[i] + spr_px < lim) if pending.direction == 1 else (h[i] > lim)
                    if crossed:
                        pending = None
                if pending is not None and pending.entry_mode == "market":
                    pending = None

        # 2. Check open position SL / TP / Time exits (SL ALWAYS BEFORE TP!)
        still_open: List[_OpenPos] = []
        for pos in open_positions:
            is_new_limit = (pos in filled_this_bar) and (pos.entry_mode == "limit")
            # Conservative check on entry bar: Market checks SL then TP; Limit only checks SL!
            closed = False
            if pos.direction == 1:
                if o[i] <= pos.sl_price and pos.entry_bar < i:
                    _close_pos(pos, i, o[i] - slip, "GAP_SL")
                    closed = True
                elif l[i] <= pos.sl_price:
                    _close_pos(pos, i, pos.sl_price - slip, "SL")
                    closed = True
                elif (not is_new_limit) and h[i] >= pos.tp_price:
                    _close_pos(pos, i, pos.tp_price - slip, "TP")
                    closed = True
            else:
                if o[i] + spr_px >= pos.sl_price and pos.entry_bar < i:
                    _close_pos(pos, i, o[i] + spr_px + slip, "GAP_SL")
                    closed = True
                elif h[i] + spr_px >= pos.sl_price:
                    _close_pos(pos, i, pos.sl_price + slip, "SL")
                    closed = True
                elif (not is_new_limit) and (l[i] + spr_px <= pos.tp_price):
                    _close_pos(pos, i, pos.tp_price + slip, "TP")
                    closed = True

            if not closed:
                if pos.max_hold_bars > 0 and (i - pos.entry_bar) >= pos.max_hold_bars:
                    exit_px = (c[i] - slip) if pos.direction == 1 else (c[i] + spr_px + slip)
                    _close_pos(pos, i, exit_px, "TIME_EXIT")
                    closed = True

            if not closed:
                # Causal close-of-bar BE / Trailing SL update for NEXT bar
                risk_dist = abs(pos.entry_price - pos.initial_sl)
                if risk_dist > 0:
                    if pos.direction == 1:
                        if c[i] > pos.best_price:
                            pos.best_price = c[i]
                        cur_r = (c[i] - pos.entry_price) / risk_dist
                        best_r = (pos.best_price - pos.entry_price) / risk_dist
                        if np.isfinite(pos.be_r) and not pos.be_moved and cur_r >= pos.be_r:
                            new_sl = pos.entry_price + 0.05 * risk_dist
                            if new_sl > pos.sl_price and new_sl < c[i] - 0.1 * risk_dist:
                                pos.sl_price = new_sl
                                pos.be_moved = True
                        if np.isfinite(pos.trail_start_r) and best_r >= pos.trail_start_r:
                            trail_sl = pos.best_price - 1.5 * risk_dist
                            if trail_sl > pos.sl_price and trail_sl < c[i]:
                                pos.sl_price = trail_sl
                    else:
                        ask_c = c[i] + spr_px
                        if ask_c < pos.best_price:
                            pos.best_price = ask_c
                        cur_r = (pos.entry_price - ask_c) / risk_dist
                        best_r = (pos.entry_price - pos.best_price) / risk_dist
                        if np.isfinite(pos.be_r) and not pos.be_moved and cur_r >= pos.be_r:
                            new_sl = pos.entry_price - 0.05 * risk_dist
                            if new_sl < pos.sl_price and new_sl > ask_c + 0.1 * risk_dist:
                                pos.sl_price = new_sl
                                pos.be_moved = True
                        if np.isfinite(pos.trail_start_r) and best_r >= pos.trail_start_r:
                            trail_sl = pos.best_price + 1.5 * risk_dist
                            if trail_sl < pos.sl_price and trail_sl > ask_c:
                                pos.sl_price = trail_sl
                still_open.append(pos)
        open_positions = still_open

        # Mark daily MTM equity at bar close
        mtm = equity
        for pos in open_positions:
            if pos.direction == 1:
                mtm += (c[i] - pos.entry_price) * pos.lot * acct.contract_mult + pos.swap_accum
            else:
                mtm += (pos.entry_price - (c[i] + spr_px)) * pos.lot * acct.contract_mult + pos.swap_accum
        daily_eq[pd.Timestamp(cur_day)] = mtm

        # 3. Check for new causal signal at bar i close (to execute from i+1)
        d = int(sig_dir[i])
        if d != 0 and not halted:
            ttl = max(1, int(sig_ttl[i]))
            mode = str(sig_mode[i]) or "market"
            pending = _PendingOrder(
                direction=d,
                entry_mode=mode,
                limit_price=float(sig_px[i]),
                sl_price=float(sig_sl[i]),
                tp_price=float(sig_tp[i]),
                risk_tier=int(sig_tier[i]),
                setup_tag=str(sig_tag[i]),
                be_r=float(sig_be[i]),
                trail_start_r=float(sig_tr[i]),
                max_hold_bars=int(sig_mh[i]),
                expires_bar=i + (1 if mode == "market" else ttl),
                signal_bar=i,
            )

    # Close any lingering open positions at end of split
    if open_positions:
        spr_end = _spread_px_at(spread_pts, end_i, cost)
        for pos in list(open_positions):
            exit_px = (c[end_i] - slip) if pos.direction == 1 else (c[end_i] + spr_end + slip)
            _close_pos(pos, end_i, exit_px, "END_OF_EVAL")
        open_positions.clear()
        daily_eq[pd.Timestamp(sdays[end_i])] = equity

    return summarize_backtest(
        trades=trades,
        daily_eq=daily_eq,
        start_equity=acct.start_equity,
        start_time=times.iloc[start_i],
        end_time=times.iloc[end_i],
        halted=halted,
        n_trials_dsr=n_trials_dsr,
    )


def summarize_backtest(
    trades: List[Dict[str, Any]],
    daily_eq: Dict[pd.Timestamp, float],
    start_equity: float,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    halted: bool,
    n_trials_dsr: int = 1,
) -> Dict[str, Any]:
    """Compute realistic performance, drawdown, bootstrap p-value, and honest DSR."""
    span_days = max(1.0, (end_time - start_time).total_seconds() / 86400.0)
    trading_days = max(1, len(daily_eq))
    years = span_days / 365.25

    if not daily_eq:
        eq_series = pd.Series([start_equity], index=[pd.Timestamp(start_time.normalize())])
    else:
        eq_series = pd.Series(daily_eq).sort_index()

    eq_with_start = pd.concat([pd.Series([start_equity], index=[eq_series.index[0] - pd.Timedelta(days=1)]), eq_series])
    peak = eq_with_start.cummax()
    dd_series = (eq_with_start - peak) / peak
    max_dd_pct = float(dd_series.min() * 100.0)  # negative

    end_eq = float(eq_series.iloc[-1])
    total_ret_pct = (end_eq / start_equity - 1.0) * 100.0
    cagr_pct = ((end_eq / start_equity) ** (1.0 / years) - 1.0) * 100.0 if (end_eq > 0 and years > 0) else -100.0
    abs_dd = abs(max_dd_pct)
    calmar = (cagr_pct / abs_dd) if abs_dd > 1e-6 else 0.0

    daily_ret = eq_with_start.pct_change().dropna()
    sharpe = (
        float(daily_ret.mean() / daily_ret.std(ddof=1) * np.sqrt(252.0))
        if len(daily_ret) > 2 and daily_ret.std(ddof=1) > 0
        else 0.0
    )

    tdf = pd.DataFrame(trades)
    n_trades = len(tdf)
    if n_trades == 0:
        return {
            "start_eq": round(start_equity, 2),
            "end_eq": round(end_eq, 2),
            "total_ret_pct": 0.0,
            "cagr_pct": 0.0,
            "max_dd_pct": 0.0,
            "calmar": 0.0,
            "sharpe": 0.0,
            "pf": 0.0,
            "wr_pct": 0.0,
            "avg_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "avg_sl_pts": 0.0,
            "med_hold_hrs": 0.0,
            "trades": 0,
            "trades_per_day": 0.0,
            "p_boot": 1.0,
            "dsr": 0.0,
            "halted": halted,
            "daily_returns": daily_ret,
        }

    pnl = tdf["pnl"].to_numpy(dtype=np.float64)
    r_vals = tdf["r"].to_numpy(dtype=np.float64)
    wins_p = pnl[pnl > 0]
    loss_p = pnl[pnl <= 0]
    pf = float(wins_p.sum() / -loss_p.sum()) if loss_p.sum() < 0 else (99.0 if wins_p.sum() > 0 else 0.0)
    wins_r = r_vals[r_vals > 0]
    loss_r = r_vals[r_vals <= 0]

    # Block-bootstrap p-value over daily R-multiples / trade days
    t_days = pd.to_datetime(tdf["entry_time"]).dt.floor("D").to_numpy()
    _, _, p_boot = block_bootstrap_mean_ci(r_vals, t_days, n_boot=2000, seed=42)
    dsr_val = deflated_sharpe(daily_ret.to_numpy(dtype=float), max(1, int(n_trials_dsr)))

    return {
        "start_eq": round(start_equity, 2),
        "end_eq": round(end_eq, 2),
        "total_ret_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "pf": round(pf, 3),
        "wr_pct": round(float((pnl > 0).mean() * 100.0), 1),
        "avg_r": round(float(r_vals.mean()), 4),
        "avg_win_r": round(float(wins_r.mean()), 2) if len(wins_r) else 0.0,
        "avg_loss_r": round(float(loss_r.mean()), 2) if len(loss_r) else 0.0,
        "avg_sl_pts": round(float(tdf["sl_pts"].mean()), 1),
        "med_hold_hrs": round(float(tdf["hold_hours"].median()), 2),
        "trades": int(n_trades),
        "trades_per_day": round(float(n_trades / trading_days), 2),
        "p_boot": round(float(p_boot), 4) if np.isfinite(p_boot) else 1.0,
        "dsr": round(float(dsr_val), 4) if np.isfinite(dsr_val) else 0.0,
        "halted": bool(halted),
        "daily_returns": daily_ret,
    }
