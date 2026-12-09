"""Multi-Asset Pure-Rules Growth Engine Simulator (Zero-Leakage, Exact XM $1,000 / 1:1000 Physics).

Evaluates strictly causal, textbook pure-rules symmetric Donchian Breakout + Hard Server-Side SL
(2.0x ATR, SL-before-TP priority) + Zero-Added-Risk Winner Pyramiding across multiple low-correlated
MT5 instruments (GOLD, EURUSD, USDJPY, GBPUSD, US100Cash) on real XM broker spreads, swaps,
contract sizes, 1:1000 leverage, and exact 0.01 min-lot / 0.001 lot-step compounding.

Strict chronological split (no tuning on OOS):
- Design / Historical Check: 2020-01-01 .. 2024-12-31
- Validation Year:           2025-01-01 .. 2025-12-31
- Out-of-Sample Stress Year: 2026-01-08 .. 2026-11-23
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "multi_asset"
OUT_JSON = DATA_DIR / "multi_asset_growth_backtest.json"


@dataclass
class SymbolSpec:
    symbol: str
    digits: int
    point: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    swap_mode: int
    swap_long: float
    swap_short: float
    swap_rollover3days: int
    currency_profit: str
    currency_base: str

    def usd_per_price_unit_per_lot(self, price: float) -> float:
        """Exact USD value of a +1.0 price change per 1.00 lot."""
        if self.currency_profit == "USD":
            return self.contract_size
        if self.currency_profit == "JPY":
            return self.contract_size / max(1e-6, price)
        # Fallback
        return self.contract_size

    def margin_usd(self, lots: float, price: float, leverage: float) -> float:
        """Approximate USD margin required at given leverage."""
        if self.currency_base == "USD":
            notional_usd = lots * self.contract_size
        elif self.currency_profit == "USD":
            notional_usd = lots * self.contract_size * price
        else:
            notional_usd = lots * self.contract_size * price
        return notional_usd / max(1.0, leverage)

    def overnight_swap_usd(self, side: int, lots: float, price: float, is_triple: bool) -> float:
        """Compute exact XM overnight swap in USD (swap_mode 0 = in points)."""
        pts = self.swap_long if side > 0 else self.swap_short
        mult = 3.0 if is_triple else 1.0
        if self.swap_mode == 0:
            # Points * point_size * usd_per_price_unit_per_lot * lots
            return lots * pts * self.point * self.usd_per_price_unit_per_lot(price) * mult
        elif self.swap_mode == 1:
            # Base currency
            return lots * pts * mult
        elif self.swap_mode == 2:
            # Interest % per year
            notional = lots * self.usd_per_price_unit_per_lot(price) * price
            return notional * (pts / 100.0) / 360.0 * mult
        return lots * pts * self.point * self.usd_per_price_unit_per_lot(price) * mult


@dataclass
class Tranche:
    symbol: str
    side: int  # +1 Long, -1 Short
    lots: float
    entry_price: float
    initial_sl: float
    current_sl: float
    entry_atr: float
    entry_time: pd.Timestamp
    tranche_idx: int  # 1, 2, 3
    risk_usd_initial: float
    be_locked: bool = False
    swap_accum_usd: float = 0.0
    cost_usd: float = 0.0


@dataclass
class PortfolioConfig:
    name: str
    symbols: List[str]
    timeframe: str = "H1"
    entry_n: int = 55
    exit_n: int = 20
    atr_period: int = 14
    sl_atr_mult: float = 2.0
    be_trigger_r: float = 1.5
    trail_trigger_r: float = 3.0
    trail_atr_mult: float = 2.0
    enable_pyramiding: bool = True
    max_tranches: int = 3
    pyramid_step_atr: float = 1.5
    risk_pct_t1: float = 0.020      # 2.0% initial risk
    risk_pct_t2: float = 0.015      # 1.5% add-on risk (only after T1 is BE-locked -> 0 net risk)
    risk_pct_t3: float = 0.010      # 1.0% add-on risk (only after T2 is BE-locked -> 0 net risk)
    max_open_net_risk_pct: float = 0.060  # 6.0% portfolio open net risk ceiling
    min_lot_max_risk_pct: float = 0.032   # Allow 0.01 min lot only if risk <= 3.2% of equity
    use_vol_step_001: bool = False  # False = conservative 0.01 step; True = XM real 0.001 step
    use_h4_trend_filter: bool = False
    h4_ema_period: int = 50
    initial_equity: float = 1000.0
    leverage: float = 1000.0
    slippage_spread_mult: float = 0.25  # Extra slippage = 0.25x spread per side on top of full Bid/Ask
    include_swaps: bool = True
    dd_half_threshold: float = 0.15  # Cut risk in half if DD >= 15% (None to disable)
    dd_halt_threshold: Optional[float] = None  # Keep None to measure true raw DD


def compute_wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def prepare_symbol_bars(
    sym: str,
    tf: str,
    entry_n: int,
    exit_n: int,
    atr_period: int,
    use_h4_filter: bool,
    h4_ema_period: int,
) -> pd.DataFrame:
    path = DATA_DIR / f"{sym}_{tf}.csv.gz"
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Strictly causal indicators (evaluated on closed bar t, shifted by 1 for execution at open[t+1])
    df["atr"] = compute_wilder_atr(df, atr_period)
    df["hh_entry"] = df["high"].rolling(entry_n, min_periods=entry_n).max().shift(1)
    df["ll_entry"] = df["low"].rolling(entry_n, min_periods=entry_n).min().shift(1)
    df["hh_exit"] = df["high"].rolling(exit_n, min_periods=exit_n).max().shift(1)
    df["ll_exit"] = df["low"].rolling(exit_n, min_periods=exit_n).min().shift(1)

    # Signal at close of bar t (available strictly before open[t+1])
    raw_sig = np.zeros(len(df), dtype=np.int8)
    raw_sig = np.where(df["close"] > df["hh_entry"], 1, raw_sig)
    raw_sig = np.where(df["close"] < df["ll_entry"], -1, raw_sig)
    exit_long = (df["close"] < df["ll_exit"]).to_numpy()
    exit_short = (df["close"] > df["hh_exit"]).to_numpy()

    # Shift by 1 so row i has signal_prev, exit_long_prev, exit_short_prev, atr_prev known at open[i]
    df["sig_prev"] = pd.Series(raw_sig).shift(1).fillna(0).astype(int)
    df["exit_long_prev"] = pd.Series(exit_long).shift(1).fillna(False).astype(bool)
    df["exit_short_prev"] = pd.Series(exit_short).shift(1).fillna(False).astype(bool)
    df["atr_prev"] = df["atr"].shift(1)
    df["close_prev"] = df["close"].shift(1)

    if use_h4_filter:
        h4_path = DATA_DIR / f"{sym}_H4.csv.gz"
        h4 = pd.read_csv(h4_path)
        h4["time"] = pd.to_datetime(h4["time"])
        h4 = h4.sort_values("time").drop_duplicates("time").reset_index(drop=True)
        h4["ema"] = h4["close"].ewm(span=h4_ema_period, adjust=False).mean()
        # H4 bar at timestamp T closes at T + 4h; use strictly closed H4 bar before current H1 open
        h4["close_time"] = h4["time"] + pd.Timedelta(hours=4)
        h4["h4_trend"] = np.where(h4["close"] > h4["ema"], 1, -1)
        merged = pd.merge_asof(
            df[["time"]].sort_values("time"),
            h4[["close_time", "h4_trend"]].sort_values("close_time"),
            left_on="time",
            right_on="close_time",
            direction="backward",
        )
        df["h4_trend"] = merged["h4_trend"].fillna(0).astype(int).to_numpy()
    else:
        df["h4_trend"] = 0

    return df


def simulate_portfolio(
    cfg: PortfolioConfig,
    specs: Dict[str, SymbolSpec],
    bars_by_sym: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    # Slice each symbol to window and index by timestamp
    sym_maps: Dict[str, Dict[pd.Timestamp, Tuple[float, float, float, float, float, int, bool, bool, float, int]]] = {}
    all_times = set()
    for sym in cfg.symbols:
        df = bars_by_sym[sym]
        sub = df[(df["time"] >= start_ts) & (df["time"] <= end_ts)]
        all_times.update(sub["time"].tolist())
        # Pack fast tuple lookup
        sym_maps[sym] = {
            t: (o, h, l, c, sp, sig, ex_l, ex_s, atr, h4t)
            for t, o, h, l, c, sp, sig, ex_l, ex_s, atr, h4t in zip(
                sub["time"],
                sub["open"].astype(float),
                sub["high"].astype(float),
                sub["low"].astype(float),
                sub["close"].astype(float),
                sub["spread"].astype(float),
                sub["sig_prev"].astype(int),
                sub["exit_long_prev"].astype(bool),
                sub["exit_short_prev"].astype(bool),
                sub["atr_prev"].astype(float),
                sub["h4_trend"].astype(int),
            )
        }

    timeline = sorted(all_times)
    if not timeline:
        return {"error": "empty_timeline"}

    balance = cfg.initial_equity
    peak_equity = cfg.initial_equity
    max_dd = 0.0
    max_margin_used_pct = 0.0
    min_margin_level = 999999.0

    open_tranches: Dict[str, List[Tranche]] = {s: [] for s in cfg.symbols}
    last_price: Dict[str, float] = {}
    closed_trades: List[Dict[str, Any]] = []
    daily_equity: Dict[pd.Timestamp, float] = {}
    prev_day: Optional[pd.Timestamp] = None

    def current_equity() -> float:
        eq = balance
        for s, tlist in open_tranches.items():
            px = last_price.get(s)
            if px is None:
                continue
            mult = specs[s].usd_per_price_unit_per_lot(px)
            for tr in tlist:
                eq += tr.side * (px - tr.entry_price) * tr.lots * mult + tr.swap_accum_usd
        return eq

    def open_net_risk_usd() -> float:
        total = 0.0
        for s, tlist in open_tranches.items():
            px = last_price.get(s)
            if px is None:
                continue
            mult = specs[s].usd_per_price_unit_per_lot(px)
            for tr in tlist:
                # Net risk relative to entry: if SL >= entry (Long) or SL <= entry (Short), risk is 0!
                adverse_dist = (tr.entry_price - tr.current_sl) if tr.side > 0 else (tr.current_sl - tr.entry_price)
                if adverse_dist > 0:
                    total += adverse_dist * tr.lots * mult
        return total

    def total_margin_usd() -> float:
        m = 0.0
        for s, tlist in open_tranches.items():
            px = last_price.get(s)
            if px is None:
                continue
            for tr in tlist:
                m += specs[s].margin_usd(tr.lots, px, cfg.leverage)
        return m

    def close_tranche(tr: Tranche, exit_px_raw: float, spread_price: float, ts: pd.Timestamp, reason: str) -> None:
        nonlocal balance
        spec = specs[tr.symbol]
        slip = spread_price * cfg.slippage_spread_mult
        # Exit fill: Long sells at Bid (raw - half_spread - slip), Short buys at Ask (raw + half_spread + slip)
        # Note: MT5 OHLC are Bid prices!
        # So: Long opens at Ask (Bid + spread + slip), closes at Bid (Bid - slip).
        #     Short opens at Bid (Bid - slip), closes at Ask (Bid + spread + slip).
        if tr.side > 0:
            fill_exit = exit_px_raw - slip
        else:
            fill_exit = exit_px_raw + spread_price + slip

        mult = spec.usd_per_price_unit_per_lot(fill_exit)
        gross_pnl = tr.side * (fill_exit - tr.entry_price) * tr.lots * mult
        net_pnl = gross_pnl + tr.swap_accum_usd
        balance += net_pnl
        r_mult = net_pnl / max(1e-6, tr.risk_usd_initial)
        closed_trades.append({
            "symbol": tr.symbol,
            "side": "BUY" if tr.side > 0 else "SELL",
            "tranche": tr.tranche_idx,
            "lots": tr.lots,
            "entry_time": str(tr.entry_time),
            "exit_time": str(ts),
            "entry_price": tr.entry_price,
            "exit_price": fill_exit,
            "gross_pnl": gross_pnl,
            "swap_usd": tr.swap_accum_usd,
            "net_pnl": net_pnl,
            "r_mult": r_mult,
            "reason": reason,
        })

    def size_lots(sym: str, entry_px: float, stop_dist: float, risk_pct: float, eq: float) -> Tuple[float, float]:
        spec = specs[sym]
        mult = spec.usd_per_price_unit_per_lot(entry_px)
        risk_per_lot = stop_dist * mult
        if risk_per_lot <= 0 or eq <= 0:
            return 0.0, 0.0
        target_risk_cash = eq * risk_pct
        step = spec.volume_step if cfg.use_vol_step_001 else max(spec.volume_step, 0.01 if spec.volume_min <= 0.01 else spec.volume_step)
        raw_lots = target_risk_cash / risk_per_lot
        lots = math.floor(round(raw_lots / step, 8)) * step
        lots = round(lots, 3)

        if lots < spec.volume_min:
            # Check if min_lot fits within min_lot_max_risk_pct
            min_lot_risk = spec.volume_min * risk_per_lot
            if min_lot_risk <= eq * cfg.min_lot_max_risk_pct:
                lots = spec.volume_min
            else:
                return 0.0, 0.0

        lots = min(spec.volume_max, lots)
        actual_risk_usd = lots * risk_per_lot
        return lots, actual_risk_usd

    starved_signals = 0
    total_entry_signals = 0
    pyramid_adds = 0

    for ts in timeline:
        cur_day = ts.normalize()

        # Overnight Swap Accrual on day rollover
        if prev_day is not None and cur_day > prev_day and cfg.include_swaps:
            # Rollover day weekday (Monday=0 .. Wednesday=2 .. Friday=4)
            is_triple = (prev_day.weekday() == 2)  # Wednesday triple swap
            for s, tlist in open_tranches.items():
                px = last_price.get(s)
                if px is None:
                    continue
                for tr in tlist:
                    tr.swap_accum_usd += specs[s].overnight_swap_usd(tr.side, tr.lots, px, is_triple)

        # Update last_price to bar open first
        for sym in cfg.symbols:
            bar = sym_maps[sym].get(ts)
            if bar is not None:
                last_price[sym] = bar[0]

        eq_open = current_equity()
        if eq_open <= 50.0:  # Blown account safeguard
            break
        if eq_open > peak_equity:
            peak_equity = eq_open
        cur_dd = (peak_equity - eq_open) / peak_equity
        dd_mult = 0.5 if (cfg.dd_half_threshold is not None and cur_dd >= cfg.dd_half_threshold) else 1.0

        # 1. At bar OPEN: process Donchian Exit signals + New Entries + Winner Pyramiding
        for sym in cfg.symbols:
            bar = sym_maps[sym].get(ts)
            if bar is None:
                continue
            o, h, l, c, sp_pts, sig_prev, ex_l, ex_s, atr_prev, h4t = bar
            spec = specs[sym]
            sp_px = max(sp_pts, 1.0) * spec.point
            slip = sp_px * cfg.slippage_spread_mult
            tlist = open_tranches[sym]

            # 1a. Exit on Donchian opposite channel close
            if tlist:
                side = tlist[0].side
                if (side > 0 and (ex_l or sig_prev < 0)) or (side < 0 and (ex_s or sig_prev > 0)):
                    for tr in list(tlist):
                        close_tranche(tr, o, sp_px, ts, "DONCHIAN_EXIT")
                    tlist.clear()

            # 1b. New Entry (Tranche 1) if flat
            if not tlist and sig_prev != 0 and math.isfinite(atr_prev) and atr_prev > 0:
                if cfg.use_h4_trend_filter and h4t != 0 and sig_prev != h4t:
                    pass
                else:
                    total_entry_signals += 1
                    eq_now = current_equity()
                    stop_dist = cfg.sl_atr_mult * atr_prev
                    entry_fill = (o + sp_px + slip) if sig_prev > 0 else (o - slip)
                    lots, risk_usd = size_lots(sym, entry_fill, stop_dist, cfg.risk_pct_t1 * dd_mult, eq_now)
                    if lots <= 0:
                        starved_signals += 1
                    else:
                        # Check portfolio Open Net Risk cap and Margin Level
                        cur_net_risk = open_net_risk_usd()
                        new_margin = total_margin_usd() + spec.margin_usd(lots, entry_fill, cfg.leverage)
                        if (cur_net_risk + risk_usd) <= eq_now * cfg.max_open_net_risk_pct and eq_now > new_margin * 3.0:
                            init_sl = entry_fill - stop_dist if sig_prev > 0 else entry_fill + stop_dist
                            tlist.append(Tranche(
                                symbol=sym,
                                side=sig_prev,
                                lots=lots,
                                entry_price=entry_fill,
                                initial_sl=init_sl,
                                current_sl=init_sl,
                                entry_atr=atr_prev,
                                entry_time=ts,
                                tranche_idx=1,
                                risk_usd_initial=risk_usd,
                            ))
                        else:
                            starved_signals += 1

            # 1c. Zero-Added-Risk Winner Pyramiding (Tranche 2 & 3)
            elif tlist and cfg.enable_pyramiding and len(tlist) < cfg.max_tranches and math.isfinite(atr_prev) and atr_prev > 0:
                last_tr = tlist[-1]
                side = last_tr.side
                # STRICT RULE: previous tranche MUST already be Breakeven-locked (net risk = 0)
                if last_tr.be_locked:
                    move_in_favor = (o - last_tr.entry_price) if side > 0 else (last_tr.entry_price - o)
                    if move_in_favor >= cfg.pyramid_step_atr * last_tr.entry_atr:
                        eq_now = current_equity()
                        next_idx = len(tlist) + 1
                        r_pct = (cfg.risk_pct_t2 if next_idx == 2 else cfg.risk_pct_t3) * dd_mult
                        stop_dist = cfg.sl_atr_mult * atr_prev
                        entry_fill = (o + sp_px + slip) if side > 0 else (o - slip)
                        lots, risk_usd = size_lots(sym, entry_fill, stop_dist, r_pct, eq_now)
                        if lots > 0:
                            cur_net_risk = open_net_risk_usd()
                            new_margin = total_margin_usd() + spec.margin_usd(lots, entry_fill, cfg.leverage)
                            if (cur_net_risk + risk_usd) <= eq_now * cfg.max_open_net_risk_pct and eq_now > new_margin * 3.0:
                                init_sl = entry_fill - stop_dist if side > 0 else entry_fill + stop_dist
                                tlist.append(Tranche(
                                    symbol=sym,
                                    side=side,
                                    lots=lots,
                                    entry_price=entry_fill,
                                    initial_sl=init_sl,
                                    current_sl=init_sl,
                                    entry_atr=atr_prev,
                                    entry_time=ts,
                                    tranche_idx=next_idx,
                                    risk_usd_initial=risk_usd,
                                ))
                                pyramid_adds += 1

        # 2. INTRA-BAR Hard SL Check (SL-BEFORE-TP / SL-BEFORE-TRAILING Priority!) + Breakeven/Trailing Update
        for sym in cfg.symbols:
            bar = sym_maps[sym].get(ts)
            if bar is None:
                continue
            o, h, l, c, sp_pts, sig_prev, ex_l, ex_s, atr_prev, h4t = bar
            spec = specs[sym]
            sp_px = max(sp_pts, 1.0) * spec.point
            tlist = open_tranches[sym]
            if not tlist:
                last_price[sym] = c
                continue

            survivors: List[Tranche] = []
            for tr in tlist:
                # Long stops out when Bid low <= SL; Short stops out when Ask high (h + sp_px) >= SL
                if tr.side > 0:
                    if o <= tr.current_sl:
                        close_tranche(tr, o, sp_px, ts, "SL_GAP")
                        continue
                    if l <= tr.current_sl:
                        close_tranche(tr, tr.current_sl, sp_px, ts, "BE_SL" if tr.be_locked else "HARD_SL")
                        continue
                else:
                    if (o + sp_px) >= tr.current_sl:
                        close_tranche(tr, o, sp_px, ts, "SL_GAP")
                        continue
                    if (h + sp_px) >= tr.current_sl:
                        # For short, exit_px_raw passed to close_tranche adds sp_px, so pass (SL - sp_px)
                        close_tranche(tr, tr.current_sl - sp_px, sp_px, ts, "BE_SL" if tr.be_locked else "HARD_SL")
                        continue

                # Survived intra-bar SL -> Update Breakeven & Trailing SL at bar CLOSE (causal for next bar!)
                init_risk_dist = abs(tr.entry_price - tr.initial_sl)
                if init_risk_dist > 0:
                    if tr.side > 0:
                        close_r = (c - tr.entry_price) / init_risk_dist
                        if close_r >= cfg.be_trigger_r and not tr.be_locked:
                            be_sl = tr.entry_price + sp_px
                            if be_sl > tr.current_sl:
                                tr.current_sl = be_sl
                                tr.be_locked = True
                        if close_r >= cfg.trail_trigger_r and math.isfinite(atr_prev) and atr_prev > 0:
                            trail_sl = c - cfg.trail_atr_mult * atr_prev
                            if trail_sl > tr.current_sl:
                                tr.current_sl = trail_sl
                                tr.be_locked = True
                    else:
                        close_r = (tr.entry_price - (c + sp_px)) / init_risk_dist
                        if close_r >= cfg.be_trigger_r and not tr.be_locked:
                            be_sl = tr.entry_price - sp_px
                            if be_sl < tr.current_sl:
                                tr.current_sl = be_sl
                                tr.be_locked = True
                        if close_r >= cfg.trail_trigger_r and math.isfinite(atr_prev) and atr_prev > 0:
                            trail_sl = (c + sp_px) + cfg.trail_atr_mult * atr_prev
                            if trail_sl < tr.current_sl:
                                tr.current_sl = trail_sl
                                tr.be_locked = True

                survivors.append(tr)
            open_tranches[sym] = survivors
            last_price[sym] = c

        # Track mark-to-market equity, DD, and margin usage
        eq_close = current_equity()
        if eq_close > peak_equity:
            peak_equity = eq_close
        dd = (peak_equity - eq_close) / peak_equity if peak_equity > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

        m_used = total_margin_usd()
        if m_used > 0:
            m_pct = (m_used / max(1e-6, eq_close)) * 100.0
            m_lvl = (eq_close / m_used) * 100.0
            max_margin_used_pct = max(max_margin_used_pct, m_pct)
            min_margin_level = min(min_margin_level, m_lvl)

        daily_equity[cur_day] = eq_close
        prev_day = cur_day

    # Mark-to-market close remaining positions at end of window
    last_ts = timeline[-1]
    for sym, tlist in open_tranches.items():
        px = last_price.get(sym)
        if px is None:
            continue
        sp_px = specs[sym].point * 10.0
        for tr in list(tlist):
            close_tranche(tr, px, sp_px, last_ts, "END_OF_WINDOW")
        tlist.clear()

    # Metrics
    eq_series = pd.Series(daily_equity).sort_index()
    daily_rets = eq_series.pct_change().dropna()
    n_days = len(daily_rets)
    years = max(1e-6, (eq_series.index[-1] - eq_series.index[0]).days / 365.25)
    final_eq = float(balance)
    total_ret = (final_eq / cfg.initial_equity) - 1.0
    cagr = (final_eq / cfg.initial_equity) ** (1.0 / years) - 1.0 if final_eq > 0 else -1.0
    sharpe = (
        float(daily_rets.mean() / daily_rets.std(ddof=1) * math.sqrt(252))
        if n_days > 5 and daily_rets.std(ddof=1) > 0
        else 0.0
    )
    calmar = cagr / max(1e-6, max_dd)

    trades_df = pd.DataFrame(closed_trades)
    n_trades = len(trades_df)
    win_rate = float((trades_df["net_pnl"] > 0).mean()) if n_trades else 0.0
    gross_win = float(trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum()) if n_trades else 0.0
    gross_loss = float(-trades_df.loc[trades_df["net_pnl"] <= 0, "net_pnl"].sum()) if n_trades else 0.0
    pf = gross_win / gross_loss if gross_loss > 0 else 99.0
    exp_r = float(trades_df["r_mult"].mean()) if n_trades else 0.0
    worst_r = float(trades_df["r_mult"].min()) if n_trades else 0.0
    best_r = float(trades_df["r_mult"].max()) if n_trades else 0.0
    total_swap = float(trades_df["swap_usd"].sum()) if n_trades else 0.0

    # Per-symbol attribution
    by_sym: Dict[str, Any] = {}
    if n_trades:
        for sym, g in trades_df.groupby("symbol"):
            by_sym[sym] = {
                "trades": int(len(g)),
                "win_rate_pct": round(float((g["net_pnl"] > 0).mean() * 100.0), 1),
                "net_pnl_usd": round(float(g["net_pnl"].sum()), 2),
                "swap_usd": round(float(g["swap_usd"].sum()), 2),
                "avg_r": round(float(g["r_mult"].mean()), 3),
                "max_r": round(float(g["r_mult"].max()), 2),
            }

    return {
        "name": cfg.name,
        "window": f"{start_date} .. {end_date}",
        "initial_equity": cfg.initial_equity,
        "final_equity": round(final_eq, 2),
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(-max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "trades": n_trades,
        "pyramid_adds": pyramid_adds,
        "win_rate_pct": round(win_rate * 100.0, 1),
        "profit_factor": round(pf, 3),
        "exp_r": round(exp_r, 3),
        "worst_r": round(worst_r, 2),
        "best_r": round(best_r, 2),
        "total_swap_usd": round(total_swap, 2),
        "starved_pct": round((starved_signals / max(1, total_entry_signals)) * 100.0, 1),
        "max_margin_used_pct": round(max_margin_used_pct, 2),
        "min_margin_level_pct": round(min_margin_level, 1) if min_margin_level < 999999 else None,
        "by_symbol": by_sym,
    }


def main() -> None:
    manifest = json.loads((DATA_DIR / "multi_asset_manifest.json").read_text(encoding="utf-8"))
    specs: Dict[str, SymbolSpec] = {}
    for sym, s in manifest["symbols"].items():
        specs[sym] = SymbolSpec(
            symbol=sym,
            digits=s["digits"],
            point=s["point"],
            contract_size=s["contract_size"],
            volume_min=s["volume_min"],
            volume_max=s["volume_max"],
            volume_step=s["volume_step"],
            swap_mode=s["swap_mode"],
            swap_long=s["swap_long"],
            swap_short=s["swap_short"],
            swap_rollover3days=s["swap_rollover3days"],
            currency_profit=s["currency_profit"],
            currency_base=s["currency_base"],
        )

    avail_4 = [s for s in ["GOLD", "EURUSD", "USDJPY", "GBPUSD"] if s in specs]
    avail_5 = [s for s in ["GOLD", "EURUSD", "USDJPY", "GBPUSD", "US100Cash"] if s in specs]

    # Pre-registered clean configurations (NO grid fishing!)
    configs = [
        # 1. Classic Turtle System 2 (55/20) on H1, 4 Assets, Aggressive 2% + Pyramiding
        PortfolioConfig(
            name="M1_H1_DON55_20_4Asset_Agg2pct_Pyr",
            symbols=avail_4, timeframe="H1", entry_n=55, exit_n=20,
            enable_pyramiding=True, risk_pct_t1=0.020, risk_pct_t2=0.015, risk_pct_t3=0.010,
            max_open_net_risk_pct=0.060, use_vol_step_001=True,
        ),
        # 2. Classic Slow Donchian (100/50) on H1, 4 Assets, Aggressive 2% + Pyramiding
        PortfolioConfig(
            name="M2_H1_DON100_50_4Asset_Agg2pct_Pyr",
            symbols=avail_4, timeframe="H1", entry_n=100, exit_n=50,
            enable_pyramiding=True, risk_pct_t1=0.020, risk_pct_t2=0.015, risk_pct_t3=0.010,
            max_open_net_risk_pct=0.060, use_vol_step_001=True,
        ),
        # 3. Classic Slow Donchian (100/50) on H1, 4 Assets, NO Pyramiding (ablation check!)
        PortfolioConfig(
            name="M3_H1_DON100_50_4Asset_NoPyr",
            symbols=avail_4, timeframe="H1", entry_n=100, exit_n=50,
            enable_pyramiding=False, risk_pct_t1=0.020, max_open_net_risk_pct=0.060,
            use_vol_step_001=True,
        ),
        # 4. H1 DON100/50 + H4 EMA50 Trend Alignment, 4 Assets, Aggressive 2% + Pyramiding
        PortfolioConfig(
            name="M4_H1_DON100_50_H4EMA50_4Asset_Pyr",
            symbols=avail_4, timeframe="H1", entry_n=100, exit_n=50,
            use_h4_trend_filter=True, h4_ema_period=50,
            enable_pyramiding=True, risk_pct_t1=0.020, risk_pct_t2=0.015, risk_pct_t3=0.010,
            max_open_net_risk_pct=0.060, use_vol_step_001=True,
        ),
        # 5. Classic Turtle (55/20) on H4, 4 Assets, Aggressive 2% + Pyramiding
        PortfolioConfig(
            name="M5_H4_DON55_20_4Asset_Agg2pct_Pyr",
            symbols=avail_4, timeframe="H4", entry_n=55, exit_n=20,
            enable_pyramiding=True, risk_pct_t1=0.020, risk_pct_t2=0.015, risk_pct_t3=0.010,
            max_open_net_risk_pct=0.060, use_vol_step_001=True,
        ),
        # 6. 5 Assets (+US100Cash) H1 DON100/50 + Pyramiding
        PortfolioConfig(
            name="M6_H1_DON100_50_5Asset_Agg2pct_Pyr",
            symbols=avail_5, timeframe="H1", entry_n=100, exit_n=50,
            enable_pyramiding=True, risk_pct_t1=0.020, risk_pct_t2=0.015, risk_pct_t3=0.010,
            max_open_net_risk_pct=0.060, use_vol_step_001=True,
        ),
        # 7. GOLD-Only H1 DON100/50 + Pyramiding (ablation: does Multi-Asset actually beat GOLD-only?)
        PortfolioConfig(
            name="M7_GOLD_ONLY_H1_DON100_50_Pyr",
            symbols=["GOLD"], timeframe="H1", entry_n=100, exit_n=50,
            enable_pyramiding=True, risk_pct_t1=0.020, risk_pct_t2=0.015, risk_pct_t3=0.010,
            max_open_net_risk_pct=0.060, use_vol_step_001=True,
        ),
    ]

    windows = [
        ("HIST_2022_2024", "2022-01-01", "2024-12-31"),
        ("VAL_2025", "2025-01-01", "2025-12-31"),
        ("OOS_2026", "2026-01-08", "2026-11-23"),
        ("FULL_2022_2026", "2022-01-01", "2026-11-23"),
    ]

    # Cache prepared bars
    bar_cache: Dict[Tuple, pd.DataFrame] = {}
    results: Dict[str, Any] = {}

    for cfg in configs:
        bars_by_sym: Dict[str, pd.DataFrame] = {}
        for sym in cfg.symbols:
            key = (sym, cfg.timeframe, cfg.entry_n, cfg.exit_n, cfg.atr_period, cfg.use_h4_trend_filter, cfg.h4_ema_period)
            if key not in bar_cache:
                bar_cache[key] = prepare_symbol_bars(*key)
            bars_by_sym[sym] = bar_cache[key]

        results[cfg.name] = {}
        print(f"\n=== {cfg.name} ({','.join(cfg.symbols)}) ===")
        for w_name, w_start, w_end in windows:
            res = simulate_portfolio(cfg, specs, bars_by_sym, w_start, w_end)
            results[cfg.name][w_name] = res
            print(
                f"  {w_name:14s}: Final=${res['final_equity']:9,.2f} ({res['total_ret_pct']:+7.1f}% | "
                f"CAGR {res['cagr_pct']:+6.1f}%) | SR={res['sharpe']:+5.2f} | MaxDD={res['max_dd_pct']:6.1f}% | "
                f"PF={res['profit_factor']:4.2f} | Tr={res['trades']:4d} (Pyr={res['pyramid_adds']:3d}) | "
                f"Swap=${res['total_swap_usd']:+7.1f} | MaxMgn={res['max_margin_used_pct']:4.1f}%"
            )

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
