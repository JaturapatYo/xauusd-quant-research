"""Pre-Registered Structural Research: Achieving Calmar > 1.0 & Higher Precision WITHOUT Overfitting.

Strictly tests ONLY 8 clean, textbook institutional structural hypotheses (n_trials = 8, tracked for honest DSR):
First diagnoses exact source of P1's -37.5% MaxDD (unrealized giveback vs realized losing streaks),
then evaluates 8 pre-registered structural architectures on exact $1,000 / 1:1000 XM broker physics
(real spreads, XM swaps + Wed 3x, 0.001 lot step, Hard SL SL-first):

- C0: Baseline P1 (GOLD H1 DON 100/50 + GBPUSD H4 MR, Hard SL, BE@1.5R, NO Trailing)
- C1: P1 + Chandelier Trailing Stop (activates @ +2.5R, trails 2.0x ATR behind close) -> cuts unrealized giveback DD
- C2: P1 + Tighter Profit-Lock + Chandelier (BE@1.0R, Lock +1.0R @ 2.0R, Trail 1.8x ATR @ 3.0R — matches live TradeManager!)
- C3: P1 + Symmetric D1 EMA(50) Macro Regime Filter on GOLD H1 (Long only > D1 EMA50, Short only < D1 EMA50) + Chandelier
- C4: P1 + Symmetric H4 EMA(50) Regime Filter on GOLD H1 + Chandelier
- C5: P1 + Volatility-Regime Filter on GBPUSD MR (only fade extremes when H4 ADX(14) < 30, avoids runaway trends!) + C1 Chandelier on GOLD
- C6: C3 (GOLD D1-aligned + Chandelier) + C5 (GBPUSD ADX<30 MR) -> Dual High-Precision Engine
- C7: C6 + 3rd Uncorrelated Sleeve (OILCash H4 MR ADX<30 + EURUSD/USDJPY check? No — strictly pre-registered OILCash H4 MR ADX<30)
- C8: C6 + Partial Take-Profit (take 50% profit at +2.0R, trail remaining 50% with Chandelier 2.0x ATR!) -> boosts Win Rate & slashes DD!

Evaluated on:
  1. Design 5yr (2020-2024)
  2. Val 1yr (2025)
  3. OOS 1yr (2026)
  4. Full 7-Year Continuous Compounding ($1,000 -> Final, CAGR, MaxDD, Calmar, Sharpe, WR, PF, Bootstrap p, DSR for N=9, 2x Slippage)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "multi_asset"
OUT_JSON = DATA_DIR / "calmar_gt1_research.json"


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


def adx_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    up = h.diff()
    dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    pdi = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    mdi = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def load_gold_h1_trend(regime_tf: Optional[str] = None, ema_n: int = 50) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "GOLD_H1.csv.gz")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df["atr"] = atr_wilder(df, 14)
    hhe = df["high"].rolling(100, min_periods=100).max().shift(1).to_numpy()
    lle = df["low"].rolling(100, min_periods=100).min().shift(1).to_numpy()
    hhx = df["high"].rolling(50, min_periods=50).max().shift(1).to_numpy()
    llx = df["low"].rolling(50, min_periods=50).min().shift(1).to_numpy()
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

    if regime_tf in ("H4", "D1"):
        htf = pd.read_csv(DATA_DIR / f"GOLD_{regime_tf}.csv.gz")
        htf["time"] = pd.to_datetime(htf["time"])
        htf = htf.sort_values("time").drop_duplicates("time").reset_index(drop=True)
        htf["ema"] = htf["close"].ewm(span=ema_n, adjust=False).mean()
        htf["reg"] = np.where(htf["close"] > htf["ema"], 1, -1)
        offset = pd.Timedelta(hours=4) if regime_tf == "H4" else pd.Timedelta(days=1)
        htf["close_time"] = htf["time"] + offset
        m = pd.merge_asof(
            df[["time"]].sort_values("time"),
            htf[["close_time", "reg"]].sort_values("close_time"),
            left_on="time",
            right_on="close_time",
            direction="backward",
        )
        df["regime"] = m["reg"].fillna(0).astype(int).to_numpy()
    else:
        df["regime"] = 0
    return df


def load_h4_mr_on_h1(sym: str, max_adx: Optional[float] = None) -> pd.DataFrame:
    h4 = pd.read_csv(DATA_DIR / f"{sym}_H4.csv.gz")
    h4["time"] = pd.to_datetime(h4["time"])
    h4 = h4.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    h4["atr"] = atr_wilder(h4, 14)
    h4["adx"] = adx_wilder(h4, 14)
    sma = h4["close"].rolling(20, min_periods=20).mean()
    std = h4["close"].rolling(20, min_periods=20).std(ddof=0)
    rsi = rsi_wilder(h4["close"], 14)
    upper = sma + 2.0 * std
    lower = sma - 2.0 * std

    adx_ok = (h4["adx"] < max_adx) if max_adx is not None else pd.Series(True, index=h4.index)
    sig = np.zeros(len(h4), dtype=np.int8)
    sig = np.where((h4["close"] < lower) & (rsi < 30.0) & adx_ok, 1, sig)
    sig = np.where((h4["close"] > upper) & (rsi > 70.0) & adx_ok, -1, sig)

    h4["exec_time"] = h4["time"] + pd.Timedelta(hours=4)
    h4["sig_h4"] = sig
    h4["atr_h4"] = h4["atr"]
    h4["tp_h4"] = sma

    h1 = pd.read_csv(DATA_DIR / f"{sym}_H1.csv.gz")
    h1["time"] = pd.to_datetime(h1["time"])
    h1 = h1.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    merged = h1.merge(h4[["exec_time", "sig_h4", "atr_h4", "tp_h4"]], left_on="time", right_on="exec_time", how="left")
    merged["sig"] = merged["sig_h4"].fillna(0).astype(int)
    merged["atr_prev"] = merged["atr_h4"].ffill()
    merged["tp_px"] = merged["tp_h4"]
    merged["regime"] = 0
    return merged


@dataclass
class SleeveCfg:
    sid: str
    symbol: str
    mode: str  # "trend" or "mr"
    risk_pct: float
    sl_atr_mult: float
    be_r: Optional[float] = 1.5
    lock1r_trigger: Optional[float] = None  # Move SL to +1.0R when close_r >= this
    trail_trigger_r: Optional[float] = None  # Activate Chandelier trail when close_r >= this
    trail_atr_mult: float = 2.0
    partial_tp_r: Optional[float] = None    # Take 50% off at +partial_tp_r (requires lots >= 0.02)
    use_regime_filter: bool = False


def simulate(
    sleeves: List[SleeveCfg],
    dfs: Dict[str, pd.DataFrame],
    specs: Dict[str, SymbolSpec],
    start: str,
    end: str,
    initial_eq: float = 1000.0,
    leverage: float = 1000.0,
    max_open_risk_pct: float = 0.060,
    min_lot_cap_pct: float = 0.035,
    slip_mult: float = 0.25,
    include_swaps: bool = True,
    dd_half_thresh: Optional[float] = 0.12,
) -> Dict[str, Any]:
    s_ts, e_ts = pd.Timestamp(start), pd.Timestamp(end)
    maps = {}
    all_ts = set()
    for sl in sleeves:
        df = dfs[sl.sid]
        sub = df[(df["time"] >= s_ts) & (df["time"] <= e_ts)]
        all_ts.update(sub["time"].tolist())
        maps[sl.sid] = {
            t: (o, h, l, c, sp, sig, atr, tp, reg)
            for t, o, h, l, c, sp, sig, atr, tp, reg in zip(
                sub["time"], sub["open"].astype(float), sub["high"].astype(float),
                sub["low"].astype(float), sub["close"].astype(float), sub["spread"].astype(float),
                sub["sig"].astype(int), sub["atr_prev"].astype(float),
                sub["tp_px"].astype(float), sub["regime"].astype(int),
            )
        }

    timeline = sorted(all_ts)
    if not timeline:
        return {"error": "empty"}

    bal = initial_eq
    peak_eq = initial_eq
    peak_bal = initial_eq
    max_dd_mtm = 0.0
    max_dd_realized = 0.0
    open_pos: Dict[str, Optional[Dict[str, Any]]] = {sl.sid: None for sl in sleeves}
    blocked: Dict[str, int] = {sl.sid: 0 for sl in sleeves}
    last_px: Dict[str, float] = {}
    trades = []
    daily_eq: Dict[pd.Timestamp, float] = {}
    prev_day = None
    max_mgn_pct = 0.0

    def cur_eq() -> float:
        eq = bal
        for sl in sleeves:
            p = open_pos[sl.sid]
            if p is None:
                continue
            px = last_px.get(sl.symbol)
            if px is None:
                continue
            eq += p["side"] * (px - p["entry"]) * p["lots"] * specs[sl.symbol].usd_per_unit(px) + p["swap"]
        return eq

    def open_risk() -> float:
        r = 0.0
        for sl in sleeves:
            p = open_pos[sl.sid]
            if p is None:
                continue
            px = last_px.get(sl.symbol)
            if px is None:
                continue
            adv = (p["entry"] - p["sl"]) if p["side"] > 0 else (p["sl"] - p["entry"])
            if adv > 0:
                r += adv * p["lots"] * specs[sl.symbol].usd_per_unit(px)
        return r

    def tot_mgn() -> float:
        m = 0.0
        for sl in sleeves:
            p = open_pos[sl.sid]
            if p is None:
                continue
            px = last_px.get(sl.symbol)
            if px is not None:
                m += specs[sl.symbol].margin_usd(p["lots"], px, leverage)
        return m

    for ts in timeline:
        cur_day = ts.normalize()
        if prev_day is not None and cur_day > prev_day and include_swaps:
            is_3x = (prev_day.weekday() == 2)
            for sl in sleeves:
                p = open_pos[sl.sid]
                px = last_px.get(sl.symbol)
                if p is not None and px is not None:
                    p["swap"] += specs[sl.symbol].swap_usd(p["side"], p["lots"], px, is_3x)

        for sl in sleeves:
            bar = maps[sl.sid].get(ts)
            if bar is not None:
                last_px[sl.symbol] = bar[0]

        eq_o = cur_eq()
        if eq_o <= 50.0:
            break
        peak_eq = max(peak_eq, eq_o)
        dd_now = (peak_eq - eq_o) / peak_eq
        dd_mult = 0.5 if (dd_half_thresh is not None and dd_now >= dd_half_thresh) else 1.0

        def close_pos(sl: SleeveCfg, p: Dict[str, Any], raw_px: float, sp_px: float, reason: str, lots_close: Optional[float] = None) -> None:
            nonlocal bal, peak_bal, max_dd_realized
            slip = sp_px * slip_mult
            fill = (raw_px - slip) if p["side"] > 0 else (raw_px + sp_px + slip)
            lc = p["lots"] if lots_close is None else min(p["lots"], lots_close)
            frac = lc / p["lots"]
            sw_part = p["swap"] * frac
            p["swap"] -= sw_part
            net = p["side"] * (fill - p["entry"]) * lc * specs[sl.symbol].usd_per_unit(fill) + sw_part
            bal += net
            peak_bal = max(peak_bal, bal)
            max_dd_realized = max(max_dd_realized, (peak_bal - bal) / peak_bal)
            r_part = p["risk_usd"] * frac
            trades.append({"sid": sl.sid, "net": net, "r": net / max(1e-6, r_part), "reason": reason, "ts": str(ts)})
            if lots_close is None or lc >= p["lots"] - 1e-6:
                open_pos[sl.sid] = None
            else:
                p["lots"] = round(p["lots"] - lc, 3)
                p["risk_usd"] *= (1.0 - frac)

        # 1. OPEN: Signal exit & New entry
        for sl in sleeves:
            bar = maps[sl.sid].get(ts)
            if bar is None:
                continue
            o, h, l, c, sp_pts, sig, atr, tp_val, reg = bar
            spec = specs[sl.symbol]
            sp_px = max(sp_pts, 1.0) * spec.point
            slip = sp_px * slip_mult
            p = open_pos[sl.sid]

            if sl.mode == "trend" and sig != blocked[sl.sid]:
                blocked[sl.sid] = 0

            if sl.mode == "trend" and p is not None and sig != p["side"]:
                close_pos(sl, p, o, sp_px, "DON_EXIT")
                p = None

            if p is None and sig != 0 and (sl.mode == "mr" or sig != blocked[sl.sid]) and math.isfinite(atr) and atr > 0:
                if sl.use_regime_filter and reg != 0 and sig != reg:
                    continue
                eq_now = cur_eq()
                stop_dist = sl.sl_atr_mult * atr
                entry_fill = (o + sp_px + slip) if sig > 0 else (o - slip)
                rpl = stop_dist * spec.usd_per_unit(entry_fill)
                raw_lots = (eq_now * sl.risk_pct * dd_mult) / rpl
                lots = round(math.floor(round(raw_lots / spec.volume_step, 8)) * spec.volume_step, 3)
                if lots < spec.volume_min:
                    if spec.volume_min * rpl <= eq_now * min_lot_cap_pct:
                        lots = spec.volume_min
                    else:
                        lots = 0.0
                if lots >= spec.volume_min:
                    lots = min(spec.volume_max, lots)
                    r_usd = lots * rpl
                    new_m = tot_mgn() + spec.margin_usd(lots, entry_fill, leverage)
                    if (open_risk() + r_usd) <= eq_now * max_open_risk_pct and eq_now > new_m * 3.0:
                        init_sl = entry_fill - stop_dist if sig > 0 else entry_fill + stop_dist
                        tp = tp_val if (sl.mode == "mr" and math.isfinite(tp_val) and ((sig > 0 and tp_val > entry_fill) or (sig < 0 and tp_val < entry_fill))) else 0.0
                        open_pos[sl.sid] = {
                            "side": sig, "lots": lots, "entry": entry_fill, "init_sl": init_sl,
                            "sl": init_sl, "tp": tp, "risk_usd": r_usd, "be": False,
                            "partial_done": False, "swap": 0.0, "best_px": entry_fill,
                        }

        # 2. INTRA-BAR: Hard SL FIRST -> Partial TP / MR TP -> Close BE/Lock/Chandelier
        for sl in sleeves:
            bar = maps[sl.sid].get(ts)
            if bar is None:
                continue
            o, h, l, c, sp_pts, sig, atr, tp_val, reg = bar
            spec = specs[sl.symbol]
            sp_px = max(sp_pts, 1.0) * spec.point
            p = open_pos[sl.sid]
            if p is None:
                last_px[sl.symbol] = c
                continue

            # Hard SL check FIRST
            hit_sl = False
            if p["side"] > 0:
                if o <= p["sl"]:
                    if sl.mode == "trend":
                        blocked[sl.sid] = p["side"]
                    close_pos(sl, p, o, sp_px, "SL_GAP")
                    hit_sl = True
                elif l <= p["sl"]:
                    if sl.mode == "trend":
                        blocked[sl.sid] = p["side"]
                    close_pos(sl, p, p["sl"], sp_px, "TRAIL_SL" if p["be"] else "HARD_SL")
                    hit_sl = True
            else:
                if (o + sp_px) >= p["sl"]:
                    if sl.mode == "trend":
                        blocked[sl.sid] = p["side"]
                    close_pos(sl, p, o, sp_px, "SL_GAP")
                    hit_sl = True
                elif (h + sp_px) >= p["sl"]:
                    if sl.mode == "trend":
                        blocked[sl.sid] = p["side"]
                    close_pos(sl, p, p["sl"] - sp_px, sp_px, "TRAIL_SL" if p["be"] else "HARD_SL")
                    hit_sl = True

            if hit_sl:
                last_px[sl.symbol] = c
                continue

            p = open_pos[sl.sid]
            # MR TP check
            if p is not None and p["tp"] > 0:
                if p["side"] > 0 and h >= p["tp"]:
                    close_pos(sl, p, p["tp"], sp_px, "TP_MEAN")
                    last_px[sl.symbol] = c
                    continue
                elif p["side"] < 0 and (l + sp_px) <= p["tp"]:
                    close_pos(sl, p, p["tp"] - sp_px, sp_px, "TP_MEAN")
                    last_px[sl.symbol] = c
                    continue

            # Partial TP on Trend winners (if enabled and splittable >= 2 * volume_min)
            p = open_pos[sl.sid]
            if p is not None and sl.mode == "trend" and sl.partial_tp_r is not None and not p["partial_done"]:
                r_dist = abs(p["entry"] - p["init_sl"])
                ptp_px = p["entry"] + sl.partial_tp_r * r_dist if p["side"] > 0 else p["entry"] - sl.partial_tp_r * r_dist
                triggered = (p["side"] > 0 and h >= ptp_px) or (p["side"] < 0 and (l + sp_px) <= ptp_px)
                if triggered and p["lots"] >= spec.volume_min * 2.0:
                    half = round(math.floor(round((p["lots"] / 2.0) / spec.volume_step, 8)) * spec.volume_step, 3)
                    if half >= spec.volume_min and (p["lots"] - half) >= spec.volume_min:
                        close_pos(sl, p, ptp_px if p["side"] > 0 else (ptp_px - sp_px), sp_px, "PARTIAL_TP", lots_close=half)
                        p["partial_done"] = True

            # Bar-close BE / Profit-Lock / Chandelier Trail update (causal for next bar!)
            p = open_pos[sl.sid]
            if p is not None and sl.mode == "trend" and math.isfinite(atr) and atr > 0:
                r_dist = abs(p["entry"] - p["init_sl"])
                if p["side"] > 0:
                    p["best_px"] = max(p["best_px"], c)
                    close_r = (c - p["entry"]) / max(1e-9, r_dist)
                    if sl.be_r is not None and close_r >= sl.be_r:
                        be_sl = p["entry"] + sp_px
                        if be_sl > p["sl"]:
                            p["sl"] = be_sl
                            p["be"] = True
                    if sl.lock1r_trigger is not None and close_r >= sl.lock1r_trigger:
                        lk_sl = p["entry"] + 1.0 * r_dist
                        if lk_sl > p["sl"]:
                            p["sl"] = lk_sl
                            p["be"] = True
                    if sl.trail_trigger_r is not None and close_r >= sl.trail_trigger_r:
                        tr_sl = p["best_px"] - sl.trail_atr_mult * atr
                        if tr_sl > p["sl"]:
                            p["sl"] = tr_sl
                            p["be"] = True
                else:
                    p["best_px"] = min(p["best_px"], c + sp_px)
                    close_r = (p["entry"] - (c + sp_px)) / max(1e-9, r_dist)
                    if sl.be_r is not None and close_r >= sl.be_r:
                        be_sl = p["entry"] - sp_px
                        if be_sl < p["sl"]:
                            p["sl"] = be_sl
                            p["be"] = True
                    if sl.lock1r_trigger is not None and close_r >= sl.lock1r_trigger:
                        lk_sl = p["entry"] - 1.0 * r_dist
                        if lk_sl < p["sl"]:
                            p["sl"] = lk_sl
                            p["be"] = True
                    if sl.trail_trigger_r is not None and close_r >= sl.trail_trigger_r:
                        tr_sl = p["best_px"] + sl.trail_atr_mult * atr
                        if tr_sl < p["sl"]:
                            p["sl"] = tr_sl
                            p["be"] = True

            last_px[sl.symbol] = c

        eq_c = cur_eq()
        peak_eq = max(peak_eq, eq_c)
        max_dd_mtm = max(max_dd_mtm, (peak_eq - eq_c) / peak_eq if peak_eq > 0 else 0.0)
        m_u = tot_mgn()
        if m_u > 0:
            max_mgn_pct = max(max_mgn_pct, m_u / max(1e-6, eq_c) * 100.0)
        daily_eq[cur_day] = eq_c
        prev_day = cur_day

    for sl in sleeves:
        p = open_pos[sl.sid]
        px = last_px.get(sl.symbol)
        if p is not None and px is not None:
            close_pos(sl, p, px, specs[sl.symbol].point * 10.0, "EOW")

    eq_s = pd.Series(daily_eq).sort_index()
    rets = eq_s.pct_change().dropna()
    years = max(1e-6, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = (bal / initial_eq) ** (1.0 / years) - 1.0 if bal > 0 else -1.0
    sr_day = float(rets.mean() / rets.std(ddof=1)) if len(rets) > 5 and rets.std(ddof=1) > 0 else 0.0
    sr = sr_day * math.sqrt(252)
    calmar = cagr / max(1e-6, max_dd_mtm)
    tdf = pd.DataFrame(trades)
    pf = float(tdf.loc[tdf["net"] > 0, "net"].sum() / max(1e-6, -tdf.loc[tdf["net"] <= 0, "net"].sum())) if len(tdf) else 0.0
    wr = float((tdf["net"] > 0).mean() * 100.0) if len(tdf) else 0.0

    # Yearly breakdown
    yearly = {}
    for yr, grp in eq_s.groupby(eq_s.index.year):
        if len(grp) < 5:
            continue
        prev_pts = eq_s[eq_s.index < grp.index[0]]
        base_eq = float(prev_pts.iloc[-1]) if len(prev_pts) else initial_eq
        yearly[int(yr)] = round((float(grp.iloc[-1]) / base_eq - 1.0) * 100.0, 1)

    # 5-day block bootstrap p-value
    rng = np.random.default_rng(42)
    r_arr = rets.to_numpy(dtype=float)
    n = len(r_arr)
    bs_p = 1.0
    if n >= 20:
        blk = 5
        nb = math.ceil(n / blk)
        bm = np.empty(3000)
        for b in range(3000):
            idx = rng.integers(0, n - blk + 1, size=nb)
            bm[b] = np.concatenate([r_arr[j : j + blk] for j in idx])[:n].mean()
        bs_p = float((bm <= 0.0).mean())

    skew = float(rets.skew()) if len(rets) > 10 else 0.0
    kurt = float(rets.kurt() + 3.0) if len(rets) > 10 else 3.0

    return {
        "final": round(bal, 2),
        "cagr": round(cagr * 100.0, 1),
        "sr": round(sr, 2),
        "sr_day": sr_day,
        "n_days": len(rets),
        "skew": round(skew, 3),
        "kurt": round(kurt, 2),
        "dd_mtm": round(-max_dd_mtm * 100.0, 1),
        "dd_real": round(-max_dd_realized * 100.0, 1),
        "calmar": round(calmar, 2),
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "tr": len(trades),
        "p": round(bs_p, 4),
        "max_mgn": round(max_mgn_pct, 2),
        "yearly": yearly,
    }


def compute_dsr(sr_day: float, n_days: int, skew: float, kurt: float, n_trials: int, sr_var_day: float) -> float:
    if n_days < 10 or sr_var_day <= 0:
        return 0.0
    emc = 0.5772156649
    e_max_z = (1.0 - emc) * norm.ppf(1.0 - 1.0 / max(2, n_trials)) + emc * norm.ppf(1.0 - 1.0 / (max(2, n_trials) * math.e))
    sr0 = math.sqrt(sr_var_day) * e_max_z
    denom = math.sqrt(max(1e-9, 1.0 - skew * sr_day + ((kurt - 1.0) / 4.0) * (sr_day ** 2)))
    z = (sr_day - sr0) * math.sqrt(max(1, n_days - 1)) / denom
    return float(norm.cdf(z))


def main() -> None:
    manifest = json.loads((DATA_DIR / "multi_asset_manifest.json").read_text(encoding="utf-8"))
    specs = {
        k: SymbolSpec(
            symbol=k, digits=s["digits"], point=s["point"], contract_size=s["contract_size"],
            volume_min=s["volume_min"], volume_max=s["volume_max"], volume_step=s["volume_step"],
            swap_mode=s["swap_mode"], swap_long=s["swap_long"], swap_short=s["swap_short"],
            currency_profit=s["currency_profit"], currency_base=s["currency_base"],
        )
        for k, s in manifest["symbols"].items()
    }

    dfs = {
        "GOLD_RAW": load_gold_h1_trend(None),
        "GOLD_D1EMA50": load_gold_h1_trend("D1", 50),
        "GOLD_H4EMA50": load_gold_h1_trend("H4", 50),
        "GBP_MR_RAW": load_h4_mr_on_h1("GBPUSD", None),
        "GBP_MR_ADX30": load_h4_mr_on_h1("GBPUSD", 30.0),
        "OIL_MR_ADX30": load_h4_mr_on_h1("OILCash", 30.0),
    }

    candidates = [
        ("C0_Base_P1_NoTrail", [
            SleeveCfg("GOLD_RAW", "GOLD", "trend", 0.015, 2.5, be_r=1.5),
            SleeveCfg("GBP_MR_RAW", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C1_Chandelier_2xATR", [
            SleeveCfg("GOLD_RAW", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0),
            SleeveCfg("GBP_MR_RAW", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C2_Lock1R_Trail1.8x", [
            SleeveCfg("GOLD_RAW", "GOLD", "trend", 0.015, 2.5, be_r=1.0, lock1r_trigger=2.0, trail_trigger_r=3.0, trail_atr_mult=1.8),
            SleeveCfg("GBP_MR_RAW", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C3_GoldD1EMA50_Trail", [
            SleeveCfg("GOLD_D1EMA50", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0, use_regime_filter=True),
            SleeveCfg("GBP_MR_RAW", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C4_GoldH4EMA50_Trail", [
            SleeveCfg("GOLD_H4EMA50", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0, use_regime_filter=True),
            SleeveCfg("GBP_MR_RAW", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C5_Trail_GBP_ADX30", [
            SleeveCfg("GOLD_RAW", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0),
            SleeveCfg("GBP_MR_ADX30", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C6_D1EMA50_Trail_ADX30", [
            SleeveCfg("GOLD_D1EMA50", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0, use_regime_filter=True),
            SleeveCfg("GBP_MR_ADX30", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C7_Tri_D1_GBP_OIL_ADX30", [
            SleeveCfg("GOLD_D1EMA50", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0, use_regime_filter=True),
            SleeveCfg("GBP_MR_ADX30", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
            SleeveCfg("OIL_MR_ADX30", "OILCash", "mr", 0.015, 2.0, be_r=None),
        ]),
        ("C8_C6_PartialTP2R_Trail", [
            SleeveCfg("GOLD_D1EMA50", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0, partial_tp_r=2.0, use_regime_filter=True),
            SleeveCfg("GBP_MR_ADX30", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
        ]),
    ]

    results = {}
    full_sr_days = []
    print("=== 9 PRE-REGISTERED STRUCTURAL CANDIDATES ($1,000, 1:1000, 1.5% risk, DD-Half @12%, XM Swaps) ===")
    for name, sls in candidates:
        r_2024 = simulate(sls, dfs, specs, "2020-01-01", "2024-12-31")
        r_2025 = simulate(sls, dfs, specs, "2025-01-01", "2025-12-31")
        r_2026 = simulate(sls, dfs, specs, "2026-01-08", "2026-11-23")
        r_full = simulate(sls, dfs, specs, "2020-01-01", "2026-11-23")
        r_2x = simulate(sls, dfs, specs, "2020-01-01", "2026-11-23", slip_mult=0.50)
        full_sr_days.append(r_full["sr_day"])
        results[name] = {"design_2020_2024": r_2024, "val_2025": r_2025, "oos_2026": r_2026, "full_2020_2026": r_full, "stress_2x": r_2x}
        print(
            f"{name:24s} | 20-24: {r_2024['cagr']:+5.1f}% Cal={r_2024['calmar']:4.2f} DD={r_2024['dd_mtm']:5.1f}% "
            f"| 2025: {r_2025['cagr']:+5.1f}% | 2026: {r_2026['cagr']:+5.1f}% "
            f"| FULL: ${r_full['final']:7,.0f} CAGR={r_full['cagr']:+5.1f}% DD={r_full['dd_mtm']:5.1f}% (RealDD={r_full['dd_real']:5.1f}%) "
            f"Cal={r_full['calmar']:4.2f} SR={r_full['sr']:4.2f} WR={r_full['wr']:4.1f}% PF={r_full['pf']:4.2f} p={r_full['p']:.4f}"
        )

    sr_var = float(np.var(full_sr_days, ddof=1))
    print(f"\n=== HONEST DEFLATED SHARPE RATIO (n_trials={len(candidates)}, sr_var_day={sr_var:.6f}) ===")
    for name in results:
        rf = results[name]["full_2020_2026"]
        dsr = compute_dsr(rf["sr_day"], rf["n_days"], rf["skew"], rf["kurt"], len(candidates), sr_var)
        rf["dsr_n9"] = round(dsr, 4)
        yr_str = " ".join(f"{y}:{v:+.0f}%" for y, v in sorted(rf["yearly"].items()))
        print(f"  {name:24s} | Calmar={rf['calmar']:4.2f} | SR={rf['sr']:4.2f} | DSR(N=9)={dsr:.4f} | 2xSlip=${results[name]['stress_2x']['final']:7,.0f} | {yr_str}")

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
