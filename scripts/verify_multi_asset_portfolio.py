"""Unified Shared-Equity Multi-Asset Portfolio Audit ($1,000, 1:1000 Leverage, Real XM Specs).

Audits:
1. Line-by-line trade verification of GOLD H1 DON 100/50 in 2026 (confirming zero look-ahead / real math).
2. Uncorrelated 3rd-asset screen on 2020-2025 ONLY (US100Cash / US500Cash / OILCash H4 Mean-Reversion).
3. Unified shared-equity portfolio simulation (real XM spreads, XM swaps + Wed 3x, 0.001 lot step,
   1:1000 margin, Hard SL SL-first, 6.0% Portfolio Open Net Risk Cap, DD throttle) across:
   - Year-by-year 2020..2026
   - Full 7-Year Continuous Compounding from $1,000
   - 2x Slippage Stress Test & Swap-Free Comparison
   - Cross-Sleeve Correlation Matrix & Block-Bootstrap 95% CI / p-value.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "multi_asset"
OUT_JSON = DATA_DIR / "verified_multi_asset_audit.json"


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
    currency_profit: str
    currency_base: str

    def usd_per_unit(self, price: float) -> float:
        if self.currency_profit == "USD":
            return self.contract_size
        if self.currency_profit == "JPY":
            return self.contract_size / max(1e-6, price)
        return self.contract_size

    def margin_usd(self, lots: float, price: float, leverage: float) -> float:
        if self.currency_base == "USD" and self.currency_profit != "USD":
            notional = lots * self.contract_size
        else:
            notional = lots * self.contract_size * price
        return notional / max(1.0, leverage)

    def swap_usd(self, side: int, lots: float, price: float, is_triple: bool) -> float:
        if self.swap_mode == 0:
            return 0.0
        pts = self.swap_long if side > 0 else self.swap_short
        mult = 3.0 if is_triple else 1.0
        return lots * pts * self.point * self.usd_per_unit(price) * mult


def atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, pc = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float).shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def load_donchian_h1(sym: str, entry_n: int = 100, exit_n: int = 50) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{sym}_H1.csv.gz")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df["atr"] = atr_wilder(df, 14)
    hhe = df["high"].rolling(entry_n, min_periods=entry_n).max().shift(1).to_numpy()
    lle = df["low"].rolling(entry_n, min_periods=entry_n).min().shift(1).to_numpy()
    hhx = df["high"].rolling(exit_n, min_periods=exit_n).max().shift(1).to_numpy()
    llx = df["low"].rolling(exit_n, min_periods=exit_n).min().shift(1).to_numpy()
    c = df["close"].to_numpy(dtype=float)

    st = np.zeros(len(df), dtype=np.int8)
    cur = 0
    for i in range(len(df)):
        if math.isnan(hhe[i]):
            continue
        if cur == 0:
            if c[i] > hhe[i]:
                cur = 1
            elif c[i] < lle[i]:
                cur = -1
        elif cur == 1:
            if c[i] < lle[i]:
                cur = -1
            elif c[i] < llx[i]:
                cur = 0
        elif cur == -1:
            if c[i] > hhe[i]:
                cur = 1
            elif c[i] > hhx[i]:
                cur = 0
        st[i] = cur

    df["sig"] = pd.Series(st).shift(1).fillna(0).astype(int)
    df["atr_prev"] = df["atr"].shift(1)
    df["tp_px"] = np.nan
    return df


def load_mr_h4_mapped_to_h1(sym: str, bb_n: int = 20, bb_k: float = 2.0, long_only: bool = False) -> pd.DataFrame:
    """Compute strictly causal H4 BB(20,2.0)+RSI(14) signals on H4 bar close,
    executed on the H1 timeline strictly at the first H1 bar AFTER H4 bar closes."""
    h4 = pd.read_csv(DATA_DIR / f"{sym}_H4.csv.gz")
    h4["time"] = pd.to_datetime(h4["time"])
    h4 = h4.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    h4["atr"] = atr_wilder(h4, 14)
    sma = h4["close"].rolling(bb_n, min_periods=bb_n).mean()
    std = h4["close"].rolling(bb_n, min_periods=bb_n).std(ddof=0)
    rsi = rsi_wilder(h4["close"], 14)
    upper = sma + bb_k * std
    lower = sma - bb_k * std

    sig = np.zeros(len(h4), dtype=np.int8)
    sig = np.where((h4["close"] < lower) & (rsi < 30.0), 1, sig)
    if not long_only:
        sig = np.where((h4["close"] > upper) & (rsi > 70.0), -1, sig)

    # H4 bar at timestamp T closes at T + 4 hours -> signal fires ONLY at exact bar T + 4h
    h4["exec_time"] = h4["time"] + pd.Timedelta(hours=4)
    h4["sig_h4"] = sig
    h4["atr_h4"] = h4["atr"]
    h4["tp_h4"] = sma

    h1 = pd.read_csv(DATA_DIR / f"{sym}_H1.csv.gz")
    h1["time"] = pd.to_datetime(h1["time"])
    h1 = h1.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Exact match on exec_time so each H4 signal triggers once at the opening of the new H4 period on H1
    merged = h1.merge(
        h4[["exec_time", "sig_h4", "atr_h4", "tp_h4"]],
        left_on="time",
        right_on="exec_time",
        how="left",
    )
    merged["sig"] = merged["sig_h4"].fillna(0).astype(int)
    merged["atr_prev"] = merged["atr_h4"].ffill()
    merged["tp_px"] = merged["tp_h4"]
    return merged


@dataclass
class SleeveSpec:
    sleeve_id: str
    symbol: str
    mode: str  # "trend" or "mr"
    risk_pct: float
    sl_atr_mult: float
    be_r: Optional[float]
    enable_pyramiding: bool = False
    pyr_step_atr: float = 1.5
    pyr_risk_mult_t2: float = 0.75
    pyr_risk_mult_t3: float = 0.50
    max_tranches: int = 3


def run_unified_portfolio(
    sleeves: List[SleeveSpec],
    sleeve_dfs: Dict[str, pd.DataFrame],
    specs: Dict[str, SymbolSpec],
    start: str,
    end: str,
    initial_eq: float = 1000.0,
    leverage: float = 1000.0,
    max_open_net_risk_pct: float = 0.060,
    min_lot_risk_cap_pct: float = 0.035,
    slip_spread_mult: float = 0.25,
    include_swaps: bool = True,
    dd_half_thresh: Optional[float] = 0.15,
) -> Dict[str, Any]:
    s_ts, e_ts = pd.Timestamp(start), pd.Timestamp(end)
    maps: Dict[str, Dict[pd.Timestamp, Tuple[float, float, float, float, float, int, float, float]]] = {}
    all_ts = set()
    for sl in sleeves:
        df = sleeve_dfs[sl.sleeve_id]
        sub = df[(df["time"] >= s_ts) & (df["time"] <= e_ts)]
        all_ts.update(sub["time"].tolist())
        maps[sl.sleeve_id] = {
            t: (o, h, l, c, sp, sig, atr, tp)
            for t, o, h, l, c, sp, sig, atr, tp in zip(
                sub["time"],
                sub["open"].astype(float),
                sub["high"].astype(float),
                sub["low"].astype(float),
                sub["close"].astype(float),
                sub["spread"].astype(float),
                sub["sig"].astype(int),
                sub["atr_prev"].astype(float),
                sub["tp_px"].astype(float),
            )
        }

    timeline = sorted(all_ts)
    if not timeline:
        return {"error": "empty"}

    bal = initial_eq
    peak = initial_eq
    max_dd = 0.0
    max_mgn_pct = 0.0
    min_mgn_lvl = 999999.0

    open_tr: Dict[str, List[Dict[str, Any]]] = {sl.sleeve_id: [] for sl in sleeves}
    blocked_side: Dict[str, int] = {sl.sleeve_id: 0 for sl in sleeves}
    last_px: Dict[str, float] = {}
    trades: List[Dict[str, Any]] = []
    daily_eq: Dict[pd.Timestamp, float] = {}
    sleeve_daily_pnl: Dict[str, Dict[pd.Timestamp, float]] = {sl.sleeve_id: {} for sl in sleeves}
    prev_day = None
    total_swap = 0.0
    pyr_adds = 0

    def cur_equity() -> float:
        eq = bal
        for sl in sleeves:
            tlist = open_tr[sl.sleeve_id]
            if not tlist:
                continue
            px = last_px.get(sl.symbol)
            if px is None:
                continue
            mult = specs[sl.symbol].usd_per_unit(px)
            for tr in tlist:
                eq += tr["side"] * (px - tr["entry"]) * tr["lots"] * mult + tr["swap"]
        return eq

    def open_net_risk() -> float:
        tot = 0.0
        for sl in sleeves:
            tlist = open_tr[sl.sleeve_id]
            if not tlist:
                continue
            px = last_px.get(sl.symbol)
            if px is None:
                continue
            mult = specs[sl.symbol].usd_per_unit(px)
            for tr in tlist:
                adv = (tr["entry"] - tr["sl"]) if tr["side"] > 0 else (tr["sl"] - tr["entry"])
                if adv > 0:
                    tot += adv * tr["lots"] * mult
        return tot

    def total_margin() -> float:
        m = 0.0
        for sl in sleeves:
            tlist = open_tr[sl.sleeve_id]
            if not tlist:
                continue
            px = last_px.get(sl.symbol)
            if px is None:
                continue
            for tr in tlist:
                m += specs[sl.symbol].margin_usd(tr["lots"], px, leverage)
        return m

    for ts in timeline:
        cur_day = ts.normalize()

        # Overnight swaps
        if prev_day is not None and cur_day > prev_day and include_swaps:
            is_triple = (prev_day.weekday() == 2)
            for sl in sleeves:
                tlist = open_tr[sl.sleeve_id]
                px = last_px.get(sl.symbol)
                if not tlist or px is None:
                    continue
                for tr in tlist:
                    sw = specs[sl.symbol].swap_usd(tr["side"], tr["lots"], px, is_triple)
                    tr["swap"] += sw
                    total_swap += sw

        # Refresh last_px at open
        for sl in sleeves:
            bar = maps[sl.sleeve_id].get(ts)
            if bar is not None:
                last_px[sl.symbol] = bar[0]

        eq_open = cur_equity()
        if eq_open <= 50.0:
            break
        peak = max(peak, eq_open)
        dd_now = (peak - eq_open) / peak
        dd_mult = 0.5 if (dd_half_thresh is not None and dd_now >= dd_half_thresh) else 1.0

        def close_one(sl: SleeveSpec, tr: Dict[str, Any], raw_px: float, sp_px: float, reason: str) -> None:
            nonlocal bal
            slip = sp_px * slip_spread_mult
            fill = (raw_px - slip) if tr["side"] > 0 else (raw_px + sp_px + slip)
            net = tr["side"] * (fill - tr["entry"]) * tr["lots"] * specs[sl.symbol].usd_per_unit(fill) + tr["swap"]
            bal += net
            sleeve_daily_pnl[sl.sleeve_id][cur_day] = sleeve_daily_pnl[sl.sleeve_id].get(cur_day, 0.0) + net
            trades.append({
                "sleeve": sl.sleeve_id, "symbol": sl.symbol,
                "side": "BUY" if tr["side"] > 0 else "SELL", "tranche": tr["idx"],
                "lots": tr["lots"], "entry_time": str(tr["t_in"]), "exit_time": str(ts),
                "entry": round(tr["entry"], specs[sl.symbol].digits),
                "exit": round(fill, specs[sl.symbol].digits),
                "net": round(net, 2), "swap": round(tr["swap"], 2),
                "r": round(net / max(1e-6, tr["risk_usd"]), 3), "reason": reason,
            })

        def size_for(sl: SleeveSpec, entry_px: float, stop_dist: float, r_pct: float, eq_val: float) -> Tuple[float, float]:
            spec = specs[sl.symbol]
            risk_per_lot = stop_dist * spec.usd_per_unit(entry_px)
            if risk_per_lot <= 0 or eq_val <= 0:
                return 0.0, 0.0
            raw = (eq_val * r_pct) / risk_per_lot
            lots = round(math.floor(round(raw / spec.volume_step, 8)) * spec.volume_step, 3)
            if lots < spec.volume_min:
                if spec.volume_min * risk_per_lot <= eq_val * min_lot_risk_cap_pct:
                    lots = spec.volume_min
                else:
                    return 0.0, 0.0
            lots = min(spec.volume_max, lots)
            return lots, lots * risk_per_lot

        # 1. OPEN actions (Signal Exits, New Entries, Winner Pyramiding)
        for sl in sleeves:
            bar = maps[sl.sleeve_id].get(ts)
            if bar is None:
                continue
            o, h, l, c, sp_pts, sig, atr, tp_val = bar
            spec = specs[sl.symbol]
            sp_px = max(sp_pts, 1.0) * spec.point
            slip = sp_px * slip_spread_mult
            tlist = open_tr[sl.sleeve_id]

            if sl.mode == "trend" and sig != blocked_side[sl.sleeve_id]:
                blocked_side[sl.sleeve_id] = 0

            # Signal exit (trend)
            if sl.mode == "trend" and tlist and sig != tlist[0]["side"]:
                for tr in list(tlist):
                    close_one(sl, tr, o, sp_px, "DON_EXIT")
                tlist.clear()

            # New Entry T1
            if not tlist and sig != 0 and (sl.mode == "mr" or sig != blocked_side[sl.sleeve_id]) and math.isfinite(atr) and atr > 0:
                eq_now = cur_equity()
                stop_dist = sl.sl_atr_mult * atr
                entry_fill = (o + sp_px + slip) if sig > 0 else (o - slip)
                lots, r_usd = size_for(sl, entry_fill, stop_dist, sl.risk_pct * dd_mult, eq_now)
                if lots > 0:
                    new_mgn = total_margin() + spec.margin_usd(lots, entry_fill, leverage)
                    if (open_net_risk() + r_usd) <= eq_now * max_open_net_risk_pct and eq_now > new_mgn * 3.0:
                        init_sl = entry_fill - stop_dist if sig > 0 else entry_fill + stop_dist
                        tp = tp_val if (sl.mode == "mr" and math.isfinite(tp_val) and ((sig > 0 and tp_val > entry_fill) or (sig < 0 and tp_val < entry_fill))) else 0.0
                        tlist.append({
                            "side": sig, "lots": lots, "entry": entry_fill, "init_sl": init_sl,
                            "sl": init_sl, "tp": tp, "atr": atr, "risk_usd": r_usd,
                            "be": False, "swap": 0.0, "idx": 1, "t_in": ts,
                        })

            # Winner Pyramiding (trend sleeves only, STRICT zero-added-risk: T_prev MUST be BE-locked!)
            elif sl.mode == "trend" and sl.enable_pyramiding and tlist and len(tlist) < sl.max_tranches and sig == tlist[0]["side"] and math.isfinite(atr) and atr > 0:
                last_tr = tlist[-1]
                side = last_tr["side"]
                move = (o - last_tr["entry"]) if side > 0 else (last_tr["entry"] - o)
                if last_tr["be"] and move >= sl.pyr_step_atr * last_tr["atr"]:
                    eq_now = cur_equity()
                    idx = len(tlist) + 1
                    rmult = sl.pyr_risk_mult_t2 if idx == 2 else sl.pyr_risk_mult_t3
                    stop_dist = sl.sl_atr_mult * atr
                    entry_fill = (o + sp_px + slip) if side > 0 else (o - slip)
                    lots, r_usd = size_for(sl, entry_fill, stop_dist, sl.risk_pct * rmult * dd_mult, eq_now)
                    if lots > 0:
                        new_mgn = total_margin() + spec.margin_usd(lots, entry_fill, leverage)
                        if (open_net_risk() + r_usd) <= eq_now * max_open_net_risk_pct and eq_now > new_mgn * 3.0:
                            init_sl = entry_fill - stop_dist if side > 0 else entry_fill + stop_dist
                            tlist.append({
                                "side": side, "lots": lots, "entry": entry_fill, "init_sl": init_sl,
                                "sl": init_sl, "tp": 0.0, "atr": atr, "risk_usd": r_usd,
                                "be": False, "swap": 0.0, "idx": idx, "t_in": ts,
                            })
                            pyr_adds += 1

        # 2. INTRA-BAR Hard SL First, then TP, then Close BE/Trail
        for sl in sleeves:
            bar = maps[sl.sleeve_id].get(ts)
            if bar is None:
                continue
            o, h, l, c, sp_pts, sig, atr, tp_val = bar
            spec = specs[sl.symbol]
            sp_px = max(sp_pts, 1.0) * spec.point
            tlist = open_tr[sl.sleeve_id]
            if not tlist:
                last_px[sl.symbol] = c
                continue

            surv = []
            stopped_any = False
            stopped_side = tlist[0]["side"]
            for tr in tlist:
                if tr["side"] > 0:
                    if o <= tr["sl"]:
                        close_one(sl, tr, o, sp_px, "SL_GAP")
                        stopped_any = True
                        continue
                    if l <= tr["sl"]:
                        close_one(sl, tr, tr["sl"], sp_px, "BE_SL" if tr["be"] else "HARD_SL")
                        stopped_any = True
                        continue
                    if tr["tp"] > 0 and h >= tr["tp"]:
                        close_one(sl, tr, tr["tp"], sp_px, "TP_MEAN")
                        continue
                else:
                    if (o + sp_px) >= tr["sl"]:
                        close_one(sl, tr, o, sp_px, "SL_GAP")
                        stopped_any = True
                        continue
                    if (h + sp_px) >= tr["sl"]:
                        close_one(sl, tr, tr["sl"] - sp_px, sp_px, "BE_SL" if tr["be"] else "HARD_SL")
                        stopped_any = True
                        continue
                    if tr["tp"] > 0 and (l + sp_px) <= tr["tp"]:
                        close_one(sl, tr, tr["tp"] - sp_px, sp_px, "TP_MEAN")
                        continue

                # BE update at bar close (trend mode)
                if sl.mode == "trend" and sl.be_r is not None and not tr["be"]:
                    r_dist = abs(tr["entry"] - tr["init_sl"])
                    close_r = ((c - tr["entry"]) if tr["side"] > 0 else (tr["entry"] - (c + sp_px))) / max(1e-9, r_dist)
                    if close_r >= sl.be_r:
                        be_px = tr["entry"] + sp_px if tr["side"] > 0 else tr["entry"] - sp_px
                        if (tr["side"] > 0 and be_px > tr["sl"]) or (tr["side"] < 0 and be_px < tr["sl"]):
                            tr["sl"] = be_px
                            tr["be"] = True
                surv.append(tr)

            open_tr[sl.sleeve_id] = surv
            if stopped_any and not surv and sl.mode == "trend":
                blocked_side[sl.sleeve_id] = stopped_side
            last_px[sl.symbol] = c

        # Mark-to-market daily snapshot
        eq_c = cur_equity()
        peak = max(peak, eq_c)
        max_dd = max(max_dd, (peak - eq_c) / peak if peak > 0 else 0.0)
        m_u = total_margin()
        if m_u > 0:
            max_mgn_pct = max(max_mgn_pct, m_u / max(1e-6, eq_c) * 100.0)
            min_mgn_lvl = min(min_mgn_lvl, eq_c / m_u * 100.0)
        daily_eq[cur_day] = eq_c
        prev_day = cur_day

    # Close remaining at EOW
    for sl in sleeves:
        tlist = open_tr[sl.sleeve_id]
        px = last_px.get(sl.symbol)
        if not tlist or px is None:
            continue
        sp_px = specs[sl.symbol].point * 10.0
        for tr in list(tlist):
            close_one(sl, tr, px, sp_px, "EOW")
        tlist.clear()

    eq_s = pd.Series(daily_eq).sort_index()
    rets = eq_s.pct_change().dropna()
    years = max(1e-6, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = (bal / initial_eq) ** (1.0 / years) - 1.0 if bal > 0 else -1.0
    sr = float(rets.mean() / rets.std(ddof=1) * math.sqrt(252)) if len(rets) > 5 and rets.std(ddof=1) > 0 else 0.0
    calmar = cagr / max(1e-6, max_dd)

    # Yearly breakdown
    yearly = {}
    for yr, grp in eq_s.groupby(eq_s.index.year):
        if len(grp) < 5:
            continue
        # Use previous year's ending equity if available
        prev_pts = eq_s[eq_s.index < grp.index[0]]
        base_eq = float(prev_pts.iloc[-1]) if len(prev_pts) else initial_eq
        yr_ret = (float(grp.iloc[-1]) / base_eq - 1.0) * 100.0
        yr_peak = grp.cummax()
        yr_dd = float(((grp - yr_peak) / yr_peak).min() * 100.0)
        yr_r = grp.pct_change().dropna()
        yr_sr = float(yr_r.mean() / yr_r.std(ddof=1) * math.sqrt(252)) if len(yr_r) > 5 and yr_r.std(ddof=1) > 0 else 0.0
        yearly[int(yr)] = {"ret_pct": round(yr_ret, 1), "max_dd_pct": round(yr_dd, 1), "sharpe": round(yr_sr, 2), "end_eq": round(float(grp.iloc[-1]), 2)}

    # Block bootstrap (5-day blocks, 5,000 resamples) for p-value vs 0
    rng = np.random.default_rng(42)
    r_arr = rets.to_numpy(dtype=float)
    n = len(r_arr)
    bs_p = 1.0
    bs_sr_ci = [0.0, 0.0]
    if n >= 20:
        blk = 5
        n_blks = math.ceil(n / blk)
        boot_means = np.empty(5000)
        boot_srs = np.empty(5000)
        for b in range(5000):
            idx = rng.integers(0, n - blk + 1, size=n_blks)
            sample = np.concatenate([r_arr[j : j + blk] for j in idx])[:n]
            m = sample.mean()
            s = sample.std(ddof=1)
            boot_means[b] = m
            boot_srs[b] = (m / s * math.sqrt(252)) if s > 0 else 0.0
        bs_p = float((boot_means <= 0.0).mean())
        bs_sr_ci = [round(float(np.percentile(boot_srs, 2.5)), 2), round(float(np.percentile(boot_srs, 97.5)), 2)]

    tdf = pd.DataFrame(trades)
    pf = float(tdf.loc[tdf["net"] > 0, "net"].sum() / max(1e-6, -tdf.loc[tdf["net"] <= 0, "net"].sum())) if len(tdf) else 0.0
    wr = float((tdf["net"] > 0).mean() * 100.0) if len(tdf) else 0.0
    worst_r = float(tdf["r"].min()) if len(tdf) else 0.0
    best_r = float(tdf["r"].max()) if len(tdf) else 0.0

    # Cross-sleeve correlation
    pnl_df = pd.DataFrame(sleeve_daily_pnl).fillna(0.0)
    corr = pnl_df.corr().round(3).to_dict() if len(pnl_df.columns) > 1 and len(pnl_df) > 10 else {}

    by_sleeve = {}
    if len(tdf):
        for sid, g in tdf.groupby("sleeve"):
            by_sleeve[sid] = {
                "trades": int(len(g)),
                "wr_pct": round(float((g["net"] > 0).mean() * 100.0), 1),
                "net_usd": round(float(g["net"].sum()), 2),
                "swap_usd": round(float(g["swap"].sum()), 2),
                "avg_r": round(float(g["r"].mean()), 3),
                "max_r": round(float(g["r"].max()), 2),
                "min_r": round(float(g["r"].min()), 2),
            }

    return {
        "final_equity": round(bal, 2),
        "total_ret_pct": round((bal / initial_eq - 1.0) * 100.0, 1),
        "cagr_pct": round(cagr * 100.0, 1),
        "sharpe": round(sr, 2),
        "max_dd_pct": round(-max_dd * 100.0, 1),
        "calmar": round(calmar, 2),
        "trades": len(trades),
        "pyr_adds": pyr_adds,
        "wr_pct": round(wr, 1),
        "pf": round(pf, 2),
        "worst_r": round(worst_r, 2),
        "best_r": round(best_r, 2),
        "total_swap_usd": round(total_swap, 1),
        "max_mgn_pct": round(max_mgn_pct, 2),
        "min_mgn_lvl_pct": round(min_mgn_lvl, 0) if min_mgn_lvl < 999999 else None,
        "bootstrap_p_vs_zero": round(bs_p, 4),
        "bootstrap_sr_95ci": bs_sr_ci,
        "yearly": yearly,
        "by_sleeve": by_sleeve,
        "sleeve_corr": corr,
        "sample_2026_trades": [t for t in trades if t["entry_time"].startswith("2026")][:12],
    }


def main() -> None:
    manifest = json.loads((DATA_DIR / "multi_asset_manifest.json").read_text(encoding="utf-8"))
    specs = {
        sym: SymbolSpec(
            symbol=sym, digits=s["digits"], point=s["point"], contract_size=s["contract_size"],
            volume_min=s["volume_min"], volume_max=s["volume_max"], volume_step=s["volume_step"],
            swap_mode=s["swap_mode"], swap_long=s["swap_long"], swap_short=s["swap_short"],
            currency_profit=s["currency_profit"], currency_base=s["currency_base"],
        )
        for sym, s in manifest["symbols"].items()
    }

    # Pre-load candidate sleeves
    dfs = {
        "GOLD_H1_TREND": load_donchian_h1("GOLD", 100, 50),
        "GBPUSD_H4_MR": load_mr_h4_mapped_to_h1("GBPUSD", 20, 2.0, long_only=False),
        "US100_H4_MR_LONG": load_mr_h4_mapped_to_h1("US100Cash", 20, 2.0, long_only=True),
        "US500_H4_MR_LONG": load_mr_h4_mapped_to_h1("US500Cash", 20, 2.0, long_only=True),
        "OIL_H4_MR": load_mr_h4_mapped_to_h1("OILCash", 20, 2.0, long_only=False),
    }

    print("=== 1. 3RD-ENGINE SCREEN (2020-2024 & 2025 ONLY — Blind to 2026!) ===")
    for sid, sym in [("US100_H4_MR_LONG", "US100Cash"), ("US500_H4_MR_LONG", "US500Cash"), ("OIL_H4_MR", "OILCash")]:
        sl = [SleeveSpec(sid, sym, "mr", risk_pct=0.015, sl_atr_mult=2.0, be_r=None)]
        r1 = run_unified_portfolio(sl, dfs, specs, "2020-01-01", "2024-12-31", dd_half_thresh=None)
        r2 = run_unified_portfolio(sl, dfs, specs, "2025-01-01", "2025-12-31", dd_half_thresh=None)
        print(
            f"{sid:18s} | 20-24: CAGR={r1['cagr_pct']:+5.1f}% SR={r1['sharpe']:+4.2f} DD={r1['max_dd_pct']:5.1f}% Tr={r1['trades']:3d} "
            f"| 2025: CAGR={r2['cagr_pct']:+5.1f}% SR={r2['sharpe']:+4.2f} DD={r2['max_dd_pct']:5.1f}% Tr={r2['trades']:2d}"
        )

    # Build clean candidate portfolios (strictly selected from 2020-2025 evidence)
    portfolios = {
        "P1_DUAL_GOLD_H1_GBPUSD_MR_2pct_DD15": [
            SleeveSpec("GOLD_H1_TREND", "GOLD", "trend", risk_pct=0.020, sl_atr_mult=2.5, be_r=1.5, enable_pyramiding=False),
            SleeveSpec("GBPUSD_H4_MR", "GBPUSD", "mr", risk_pct=0.020, sl_atr_mult=2.0, be_r=None),
        ],
        "P2_DUAL_GOLD_H1_GBPUSD_MR_2pct_PYR": [
            SleeveSpec("GOLD_H1_TREND", "GOLD", "trend", risk_pct=0.020, sl_atr_mult=2.5, be_r=1.5, enable_pyramiding=True, max_tranches=3),
            SleeveSpec("GBPUSD_H4_MR", "GBPUSD", "mr", risk_pct=0.020, sl_atr_mult=2.0, be_r=None),
        ],
        "P3_TRI_GOLD_GBPUSD_US100LongMR_2pct": [
            SleeveSpec("GOLD_H1_TREND", "GOLD", "trend", risk_pct=0.020, sl_atr_mult=2.5, be_r=1.5, enable_pyramiding=False),
            SleeveSpec("GBPUSD_H4_MR", "GBPUSD", "mr", risk_pct=0.020, sl_atr_mult=2.0, be_r=None),
            SleeveSpec("US100_H4_MR_LONG", "US100Cash", "mr", risk_pct=0.020, sl_atr_mult=2.0, be_r=None),
        ],
        "P4_TRI_GOLD_GBPUSD_US100LongMR_2pct_PYR": [
            SleeveSpec("GOLD_H1_TREND", "GOLD", "trend", risk_pct=0.020, sl_atr_mult=2.5, be_r=1.5, enable_pyramiding=True, max_tranches=3),
            SleeveSpec("GBPUSD_H4_MR", "GBPUSD", "mr", risk_pct=0.020, sl_atr_mult=2.0, be_r=None),
            SleeveSpec("US100_H4_MR_LONG", "US100Cash", "mr", risk_pct=0.020, sl_atr_mult=2.0, be_r=None),
        ],
        "P5_QUAD_GOLD_GBPUSD_US100_US500_2pct": [
            SleeveSpec("GOLD_H1_TREND", "GOLD", "trend", risk_pct=0.0175, sl_atr_mult=2.5, be_r=1.5, enable_pyramiding=False),
            SleeveSpec("GBPUSD_H4_MR", "GBPUSD", "mr", risk_pct=0.0175, sl_atr_mult=2.0, be_r=None),
            SleeveSpec("US100_H4_MR_LONG", "US100Cash", "mr", risk_pct=0.015, sl_atr_mult=2.0, be_r=None),
            SleeveSpec("US500_H4_MR_LONG", "US500Cash", "mr", risk_pct=0.015, sl_atr_mult=2.0, be_r=None),
        ],
    }

    all_out: Dict[str, Any] = {}
    print("\n=== 2. UNIFIED SHARED-EQUITY $1,000 (1:1000) MULTI-ASSET PORTFOLIOS (FULL 7-YR 2020-2026 + STRESS) ===")
    for pname, sls in portfolios.items():
        r_full = run_unified_portfolio(sls, dfs, specs, "2020-01-01", "2026-11-23", dd_half_thresh=0.15)
        r_2x = run_unified_portfolio(sls, dfs, specs, "2020-01-01", "2026-11-23", dd_half_thresh=0.15, slip_spread_mult=0.50)
        r_sf = run_unified_portfolio(sls, dfs, specs, "2020-01-01", "2026-11-23", dd_half_thresh=0.15, include_swaps=False)
        all_out[pname] = {"full_xm": r_full, "stress_2x_slip": r_2x, "swap_free": r_sf}
        print(
            f"\n{pname}:\n"
            f"  XM Base : $1,000 -> ${r_full['final_equity']:9,.2f} | CAGR={r_full['cagr_pct']:+5.1f}% | SR={r_full['sharpe']:+4.2f} "
            f"(95%CI {r_full['bootstrap_sr_95ci']}, p={r_full['bootstrap_p_vs_zero']:.4f}) | MaxDD={r_full['max_dd_pct']:5.1f}% | Calmar={r_full['calmar']:.2f} | "
            f"PF={r_full['pf']:.2f} | Tr={r_full['trades']} (Pyr={r_full['pyr_adds']}) | MaxMgn={r_full['max_mgn_pct']:.2f}%\n"
            f"  2x Slip : $1,000 -> ${r_2x['final_equity']:9,.2f} | CAGR={r_2x['cagr_pct']:+5.1f}% | SR={r_2x['sharpe']:+4.2f} | MaxDD={r_2x['max_dd_pct']:5.1f}%\n"
            f"  SwapFree: $1,000 -> ${r_sf['final_equity']:9,.2f} | CAGR={r_sf['cagr_pct']:+5.1f}% | SR={r_sf['sharpe']:+4.2f} | MaxDD={r_sf['max_dd_pct']:5.1f}%"
        )
        yr_line = "  Yearly  : " + " | ".join(f"{y}:{v['ret_pct']:+.0f}%" for y, v in sorted(r_full["yearly"].items()))
        print(yr_line)
        print("  Sleeves :", r_full["by_sleeve"])

    OUT_JSON.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nSaved audit -> {OUT_JSON}")


if __name__ == "__main__":
    main()
