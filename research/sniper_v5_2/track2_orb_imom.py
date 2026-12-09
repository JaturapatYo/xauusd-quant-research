"""Sniper v5.2 Track 2: Academic ORB + Same-Hour RVOL + BVC + Yang-Zhang & IMOM Research.

Implements strictly causal, verified published academic microstructure & intraday
momentum formulas on XM GOLD (M15 primary + M5 check), reusing
`research.sniper_v5.{data_loader,causal_primitives,backtest_engine}`:

Published Academic Foundations:
  1. Opening Range Breakout (ORB) + Same-Hour Relative Volume (RVOL):
     - Zarattini, Barbon & Aziz (2024, SSRN): intraday ORB filtered by relative volume
       normalized against historical same-time-of-day volume:
         RVOL[t] = V[t] / median({V[s] : hour(s) == hour(t), sday(s) in prior 20 trading days})
     - Empirical XM Gold liquidity opens:
       * London Open (09:00 XM server time)
       * COMEX Futures Open (15:00 XM server time)
       * London PM Fix (17:00 XM server time; Caminschi & Heaney 2014, JFM)
  2. Bulk Volume Classification (BVC) Signed Order Flow:
     - Easley, Lopez de Prado & O'Hara (2012, RFS):
         dP[t] = C[t] - C[t-1]
         sigma_dP[t] = causal rolling volume-weighted std of dP over prior W bars
         V_buy[t] = V[t] * Phi(dP[t] / sigma_dP[t]),  V_sell[t] = V[t] - V_buy[t]
         bvc_imb[t] = (V_buy[t] - V_sell[t]) / V[t] = 2 * Phi(dP[t] / sigma_dP[t]) - 1
  3. Causal Rolling Yang-Zhang Range Volatility:
     - Yang & Zhang (2000, Journal of Business), matching core/quant_math/volatility_garch.py:
         n = window - 1,  k = 0.34 / (1.34 + (n + 1) / (n - 1))
         yz_var = Var(log(O_t / C_{t-1})) + k * Var(log(C_t / O_t)) + (1 - k) * Mean(RS_t)
         yz_vol = sqrt(yz_var)
  4. Market Intraday Momentum (IMOM):
     - Gao, Han, Li & Zhou (2018, JFE) & Baltussen, Da, Lammers & Martens (2021, JFE):
       early-session / prevailing Return-Over-Day (ROD: prev_close or 01:00 -> 14:45/16:45,
       or first-30m COMEX 15:00 -> 15:30) predicting late-session COMEX/NY overlap returns
       (15:00..19:00/21:00) with scale-free Yang-Zhang z-score normalization, RVOL/BVC filters,
       and Sniper ATR/Yang-Zhang SL.

Strict Blind Vault Protocol:
  - Phase 1 (--phase phase1): runs <= 16 pre-registered trials STRICTLY on Design
    (<= 2025-02-28) + Val (2025-03-08..2025-12-31) with holdout_unlocked=False, and
    freezes the top 2 candidates strictly from Design+Val.
  - Phase 2 (--phase phase2): unlocks Blind 2026 Holdout (2026-01-08..2026-11-23) ONCE
    for the frozen top 2 candidates, reporting USD_RAW_15, USD_RAW_UNHALTED, USD_STD_XM,
    USD_RAW_STRESS_1_5X, CENT_RAW_15, CENT_STD_XM, +-20% Parameter Plateau, Bootstrap p,
    Honest DSR (N_combined=48), and an M5 cross-timeframe verification check.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import sys
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.quant_math.volatility_garch import compute_yang_zhang_volatility
from research.sniper_v5 import (
    EMBARGO_1_END,
    EMBARGO_1_START,
    EMBARGO_2_END,
    EMBARGO_2_START,
    HOLDOUT_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
)
from research.sniper_v5.backtest_engine import (
    ACCOUNT_PROFILES,
    COST_PROFILES,
    RiskThrottleConfig,
    run_backtest,
)
from research.sniper_v5.causal_primitives import (
    compute_quant_math_layer,
    empty_signal_frame,
)
from research.sniper_v5.data_loader import load_dataset

OUT_PATH = ROOT / "data" / "multi_asset" / "sniper_v5_2_track2_orb_imom.json"
N_TRACK_BUDGET = 16
N_COMBINED_DSR = 48  # Combined pre-registered trial count across all 3 v5.2 tracks (16 * 3)

# 1.0% (B tier) / 2.0% (A+ tier) risk with Gentle DD Throttle (1.0/0.75/0.50/Halt -25%)
SAFER_RCFG = RiskThrottleConfig(
    base_risk_aplus=0.020,
    base_risk_b=0.010,
    dd_tier1=-0.10,
    dd_tier2=-0.16,
    dd_tier3=-0.25,
    dd_halt=-0.25,
    max_open_risk_pct=0.030,
    daily_loss_stop_pct=-0.045,
)
SAFER_RCFG_UNHALTED = RiskThrottleConfig(
    base_risk_aplus=0.020,
    base_risk_b=0.010,
    dd_tier1=-0.10,
    dd_tier2=-0.16,
    dd_tier3=-0.25,
    dd_halt=-999.0,
    max_open_risk_pct=0.030,
    daily_loss_stop_pct=-0.045,
)


# ---------------------------------------------------------------------------
# Published Academic Causal Primitives
# ---------------------------------------------------------------------------

def compute_same_hour_rvol(
    df: pd.DataFrame,
    lookback_days: int = 20,
    min_days: int = 3,
) -> pd.Series:
    """Zarattini, Barbon & Aziz (2024 SSRN) Same-Hour Relative Volume (strictly causal).

    RVOL[t] = V[t] / median({V[s] : hour(s) == hour(t) and sday(s) in strictly prior
                            `lookback_days` completed XM trading days})

    Zero intra-day or future leakage: for any bar t on trading day d, the denominator
    depends ONLY on completed trading days strictly before d. Thus truncating df at any
    bar k (even mid-day) produces bit-for-bit identical RVOL[k].
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=np.float64, index=df.index, name="rvol_same_hr")

    times = pd.to_datetime(df["time"])
    sdays = (times - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    hours = times.dt.hour.to_numpy(dtype=np.int32)
    vols = df["tick_volume"].to_numpy(dtype=np.float64)

    denom = np.full(n, np.nan, dtype=np.float64)
    hist: Dict[int, Deque[np.ndarray]] = {h: deque(maxlen=lookback_days) for h in range(24)}

    # Identify contiguous trading-day spans in chronological order
    change_idx = np.where(sdays[1:] != sdays[:-1])[0] + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    for s, e in zip(starts, ends):
        day_hours = hours[s:e]
        day_vols = vols[s:e]
        uniq_h = np.unique(day_hours)

        # 1. Score all bars on this trading day using strictly prior completed days
        for hr in uniq_h:
            dq = hist[int(hr)]
            if len(dq) >= min_days:
                prior_vals = np.concatenate(list(dq))
                valid_prior = prior_vals[np.isfinite(prior_vals) & (prior_vals > 0.0)]
                if len(valid_prior) > 0:
                    med = float(np.median(valid_prior))
                    if med > 0.0:
                        mask_h = day_hours == hr
                        denom[s:e][mask_h] = med

        # 2. Push this completed trading day's bars into history for strictly future days
        for hr in uniq_h:
            mask_h = day_hours == hr
            v_h = day_vols[mask_h]
            v_h = v_h[np.isfinite(v_h) & (v_h > 0.0)]
            if len(v_h) > 0:
                hist[int(hr)].append(v_h)

    with np.errstate(divide="ignore", invalid="ignore"):
        rvol = np.where(np.isfinite(denom) & (denom > 0.0) & (vols > 0.0), vols / denom, np.nan)
    return pd.Series(rvol, index=df.index, dtype=np.float64, name="rvol_same_hr")


def compute_bvc_orderflow(
    df: pd.DataFrame,
    vol_window: int = 20,
    ofi_window: int = 4,
) -> pd.DataFrame:
    """Easley, Lopez de Prado & O'Hara (2012 RFS) Bulk Volume Classification (strictly causal).

    Formula:
      dP[t] = C[t] - C[t-1]
      sigma_dP[t] = causal rolling volume-weighted std of dP over [t - W + 1 .. t]
      V_buy[t] = V[t] * Phi(dP[t] / sigma_dP[t])
      V_sell[t] = V[t] - V_buy[t]
      bvc_imb[t] = (V_buy[t] - V_sell[t]) / V[t] = 2 * Phi(dP[t] / sigma_dP[t]) - 1
      bvc_ofi[t] = sum_{j=t-K+1..t}(V_buy[j] - V_sell[j]) / sum_{j=t-K+1..t}(V[j])
    """
    c = df["close"].astype(np.float64)
    v = df["tick_volume"].astype(np.float64).clip(lower=1.0)
    dp = c.diff()

    min_p = max(5, vol_window // 2)
    # Volume-weighted rolling mean & std strictly over bars [t - W + 1 .. t]
    # Use rolling apply only if needed; rolling sums over dp (near-zero mean) are O(N) & exact.
    w_dp = v * dp
    w_dp2 = v * (dp ** 2)
    sum_w = v.rolling(vol_window, min_periods=min_p).sum()
    sum_wdp = w_dp.rolling(vol_window, min_periods=min_p).sum()
    sum_wdp2 = w_dp2.rolling(vol_window, min_periods=min_p).sum()

    mu_dp = sum_wdp / sum_w.replace(0.0, np.nan)
    var_vw = (sum_wdp2 / sum_w.replace(0.0, np.nan) - mu_dp ** 2).clip(lower=0.0)
    sigma_dp = np.sqrt(var_vw)

    sigma_arr = sigma_dp.to_numpy(dtype=np.float64)
    dp_arr = dp.to_numpy(dtype=np.float64)
    v_arr = v.to_numpy(dtype=np.float64)

    z = np.full(len(df), np.nan, dtype=np.float64)
    valid = np.isfinite(dp_arr) & np.isfinite(sigma_arr) & (sigma_arr > 1e-12)
    z[valid] = np.clip(dp_arr[valid] / sigma_arr[valid], -12.0, 12.0)

    phi = np.full(len(df), np.nan, dtype=np.float64)
    phi[valid] = ndtr(z[valid])

    v_buy = v_arr * phi
    v_sell = v_arr - v_buy
    signed_v = v_buy - v_sell
    bvc_imb = np.where(valid, 2.0 * phi - 1.0, np.nan)

    signed_s = pd.Series(signed_v, index=df.index)
    v_s = pd.Series(v_arr, index=df.index)
    bvc_ofi = (
        signed_s.rolling(ofi_window, min_periods=ofi_window).sum()
        / v_s.rolling(ofi_window, min_periods=ofi_window).sum().replace(0.0, np.nan)
    )

    return pd.DataFrame(
        {
            "bvc_dp": dp_arr,
            "bvc_sigma_dp": sigma_arr,
            "bvc_z": z,
            "bvc_v_buy": v_buy,
            "bvc_v_sell": v_sell,
            "bvc_imb": bvc_imb,
            "bvc_ofi": bvc_ofi.to_numpy(dtype=np.float64),
        },
        index=df.index,
    )


def compute_causal_yang_zhang_series(
    df: pd.DataFrame,
    window: int = 20,
    baseline_window: int = 96,
) -> pd.DataFrame:
    """Yang & Zhang (2000, Journal of Business) Drift-Independent Range Volatility (strictly causal).

    Matches core/quant_math/volatility_garch.py::compute_yang_zhang_volatility exactly:
      - Uses `window` bars (t - window + 1 .. t), yielding `n = window - 1` return observations
      - k = 0.34 / (1.34 + (n + 1) / (n - 1))
      - v_open = sample variance (ddof=1) of log(O[t] / C[t-1]) over n bars
      - v_close = sample variance (ddof=1) of log(C[t] / O[t]) over n bars
      - v_rs = mean of Rogers-Satchell term u*(u - r_co) + d*(d - r_co) over n bars
      - yz_vol = sqrt(v_open + k * v_close + (1 - k) * v_rs)
    """
    n_obs = max(5, int(window) - 1)
    k = 0.34 / (1.34 + (n_obs + 1.0) / (n_obs - 1.0))

    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    c = df["close"].astype(np.float64)

    valid_px = (o > 0.0) & (h > 0.0) & (l > 0.0) & (c > 0.0)
    lo = np.where(valid_px, np.log(o.clip(lower=1e-12)), np.nan)
    lh = np.where(valid_px, np.log(h.clip(lower=1e-12)), np.nan)
    ll = np.where(valid_px, np.log(l.clip(lower=1e-12)), np.nan)
    lc = np.where(valid_px, np.log(c.clip(lower=1e-12)), np.nan)

    lo_s = pd.Series(lo, index=df.index)
    lh_s = pd.Series(lh, index=df.index)
    ll_s = pd.Series(ll, index=df.index)
    lc_s = pd.Series(lc, index=df.index)

    r_oc = lo_s - lc_s.shift(1)
    r_co = lc_s - lo_s
    u = lh_s - lo_s
    d = ll_s - lo_s
    rs = u * (u - r_co) + d * (d - r_co)

    v_open = r_oc.rolling(n_obs, min_periods=n_obs).var(ddof=1)
    v_close = r_co.rolling(n_obs, min_periods=n_obs).var(ddof=1)
    v_rs = rs.rolling(n_obs, min_periods=n_obs).mean()

    yz_var = v_open + k * v_close + (1.0 - k) * v_rs
    yz_vol = np.sqrt(yz_var.where(yz_var >= 0.0))
    yz_px = yz_vol * c

    yz_base = yz_vol.rolling(baseline_window, min_periods=max(20, baseline_window // 4)).median()
    yz_ratio = yz_vol / yz_base.replace(0.0, np.nan)

    return pd.DataFrame(
        {
            "yz_vol": yz_vol.to_numpy(dtype=np.float64),
            "yz_px": yz_px.to_numpy(dtype=np.float64),
            "yz_ratio": yz_ratio.to_numpy(dtype=np.float64),
        },
        index=df.index,
    )


def compute_academic_orb_imom_features(
    df: pd.DataFrame,
    rvol_days: int = 20,
    rvol_min_days: int = 3,
    bvc_window: int = 20,
    ofi_window: int = 4,
    yz_window: int = 20,
) -> pd.DataFrame:
    """Build unified strictly causal academic feature table for Track 2."""
    math_df = compute_quant_math_layer(df)
    rvol = compute_same_hour_rvol(df, lookback_days=rvol_days, min_days=rvol_min_days)
    bvc = compute_bvc_orderflow(df, vol_window=bvc_window, ofi_window=ofi_window)
    yz = compute_causal_yang_zhang_series(df, window=yz_window)

    out = math_df.copy()
    out["rvol_same_hr"] = rvol.to_numpy(dtype=np.float64)
    for col in bvc.columns:
        out[col] = bvc[col].to_numpy(dtype=np.float64)
    for col in yz.columns:
        out[col] = yz[col].to_numpy(dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Causal Helpers (HTF, Sniper SL, Intraday State)
# ---------------------------------------------------------------------------

def _htf_allows(feat: pd.DataFrame, i: int, d: int, htf_mode: str) -> bool:
    if htf_mode == "none":
        return True
    if htf_mode == "h1":
        v = feat["h1_ema50_dir"].iat[i] if "h1_ema50_dir" in feat.columns else 0.0
        return np.isfinite(v) and int(v) == d
    if htf_mode == "h1_h4":
        v1 = feat["h1_ema50_dir"].iat[i] if "h1_ema50_dir" in feat.columns else 0.0
        v4 = feat["h4_ema50_dir"].iat[i] if "h4_ema50_dir" in feat.columns else 0.0
        return np.isfinite(v1) and np.isfinite(v4) and int(v1) == d and int(v4) == d
    if htf_mode == "d1":
        vd = feat["d1_ema50_dir"].iat[i] if "d1_ema50_dir" in feat.columns else 0.0
        return np.isfinite(vd) and int(vd) == d
    return True


def _compute_sniper_sl_dist(
    atr_val: float,
    yz_px_val: float,
    or_range: float,
    sl_mode: str,
    sl_mult: float,
    min_sl_dollars: float,
    max_sl_dollars: float,
) -> float:
    """Compute strictly causal Sniper SL distance in price dollars."""
    if sl_mode == "atr_clamp":
        if not np.isfinite(atr_val) or atr_val <= 0.0:
            return np.nan
        raw = sl_mult * atr_val
    elif sl_mode == "yz_clamp":
        if not np.isfinite(yz_px_val) or yz_px_val <= 0.0:
            return np.nan
        raw = sl_mult * yz_px_val
    elif sl_mode == "or_cap_atr":
        if not np.isfinite(atr_val) or atr_val <= 0.0 or not np.isfinite(or_range) or or_range <= 0.0:
            return np.nan
        raw = min(or_range, sl_mult * atr_val)
    else:
        raise ValueError(f"Unsupported sl_mode: {sl_mode!r}")

    return float(np.clip(raw, min_sl_dollars, max_sl_dollars))


# ---------------------------------------------------------------------------
# Signal Generator 1: Opening Range Breakout (ORB) + Same-Hour RVOL + BVC + YZ
# ---------------------------------------------------------------------------

def generate_orb_rvol_signals(
    df: pd.DataFrame,
    feat: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Causal ORB + Same-Hour RVOL (Zarattini et al. 2024) + BVC + Yang-Zhang generator.

    For each configured XM server open hour (09:00 London, 15:00 COMEX, 17:00 London PM Fix):
      1. Accumulates Opening Range [or_high, or_low] strictly over `or_bars` bars starting at
         open_hr:00. Zero signals can fire before OR completes.
      2. On bars strictly AFTER OR completion within `breakout_window_bars`, emits at most
         one breakout signal per open event per trading day when:
           - Close strictly breaks above or_high + buf (BUY) or below or_low - buf (SELL)
           - Same-Hour RVOL >= rvol_min (Zarattini et al. 2024)
           - BVC signed order flow aligns: bvc_imb * dir >= bvc_min & bvc_ofi * dir >= bvc_ofi_min
           - Yang-Zhang volatility ratio >= min_yz_ratio (and <= max_yz_ratio if set)
           - Spread / ATR <= max_spread_atr
           - Optional ROD intraday momentum alignment (Baltussen et al. 2021) if `rod_z_align_min` set
           - Optional HTF EMA50 alignment (`htf_mode`)
      3. Uses causal Sniper SL (ATR or Yang-Zhang scaled, bounded by [min_sl_dollars, max_sl_dollars])
         and intraday session close cap (`max_hold_bars`) to avoid rollover swap drag.
    """
    n = len(df)
    sig = empty_signal_frame(n)
    if n == 0:
        return sig

    times = pd.to_datetime(df["time"])
    sdays = (times - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    hours = feat["hour"].to_numpy(dtype=np.int32)
    mins = feat["minute"].to_numpy(dtype=np.int32)

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    atr = feat["atr"].to_numpy(dtype=np.float64)
    spr_atr = feat["spread_atr"].to_numpy(dtype=np.float64)
    rvol = feat["rvol_same_hr"].to_numpy(dtype=np.float64)
    bvc_imb = feat["bvc_imb"].to_numpy(dtype=np.float64)
    bvc_ofi = feat["bvc_ofi"].to_numpy(dtype=np.float64)
    yz_vol = feat["yz_vol"].to_numpy(dtype=np.float64)
    yz_px = feat["yz_px"].to_numpy(dtype=np.float64)
    yz_ratio = feat["yz_ratio"].to_numpy(dtype=np.float64)
    h1_dir = feat["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in feat.columns else np.zeros(n)

    open_hours: Tuple[int, ...] = tuple(int(x) for x in cfg.get("open_hours", (15,)))
    or_bars = int(cfg.get("or_bars", 1))
    breakout_window_bars = int(cfg.get("breakout_window_bars", 8))
    break_buf_atr = float(cfg.get("break_buf_atr", 0.0))
    rvol_min = float(cfg.get("rvol_min", 1.20))
    rvol_mode = str(cfg.get("rvol_mode", "bar"))  # "bar" | "or_or_bar"
    bvc_min = float(cfg.get("bvc_min", 0.15))
    bvc_ofi_min = float(cfg.get("bvc_ofi_min", -1.0))
    min_yz_ratio = float(cfg.get("min_yz_ratio", 0.0))
    max_yz_ratio = float(cfg.get("max_yz_ratio", 99.0))
    max_spread_atr = float(cfg.get("max_spread_atr", 0.20))
    htf_mode = str(cfg.get("htf_mode", "none"))
    rod_z_align_min: Optional[float] = cfg.get("rod_z_align_min", None)
    sl_mode = str(cfg.get("sl_mode", "atr_clamp"))
    sl_mult = float(cfg.get("sl_mult", 1.5))
    min_sl_dollars = float(cfg.get("min_sl_dollars", 2.5))
    max_sl_dollars = float(cfg.get("max_sl_dollars", 25.0))
    rr = float(cfg.get("rr", 2.5))
    be_r = float(cfg.get("be_r", np.nan))
    trail_start_r = float(cfg.get("trail_start_r", np.nan))
    max_hold_bars = int(cfg.get("max_hold_bars", 20))
    max_entry_hour = int(cfg.get("max_entry_hour", 20))
    min_or_atr = float(cfg.get("min_or_atr", 0.20))
    max_or_atr = float(cfg.get("max_or_atr", 4.50))

    sig_dir = np.zeros(n, dtype=np.int8)
    entry_mode = np.full(n, "market", dtype=object)
    entry_price = np.full(n, np.nan, dtype=np.float64)
    ttl_bars = np.ones(n, dtype=np.int32)
    sl_price = np.full(n, np.nan, dtype=np.float64)
    tp_price = np.full(n, np.nan, dtype=np.float64)
    risk_tier = np.ones(n, dtype=np.int8)
    setup_tag = np.full(n, "", dtype=object)
    be_arr = np.full(n, np.nan, dtype=np.float64)
    tr_arr = np.full(n, np.nan, dtype=np.float64)
    mh_arr = np.full(n, max_hold_bars, dtype=np.int32)

    # Per-open state reset each trading day
    prev_day = None
    prev_day_close = np.nan
    day_bar_count = 0
    # Track active OR sessions: open_hr -> state dict
    sessions: Dict[int, Dict[str, Any]] = {}

    for i in range(n):
        d_day = sdays[i]
        hr = int(hours[i])
        mn = int(mins[i])

        if prev_day is None or d_day != prev_day:
            if prev_day is not None and i > 0:
                prev_day_close = c[i - 1]
            prev_day = d_day
            day_bar_count = 0
            sessions = {
                oh: {
                    "started": False,
                    "bars_in_or": 0,
                    "or_done": False,
                    "or_done_bar": -1,
                    "or_hi": -np.inf,
                    "or_lo": np.inf,
                    "or_rvol_max": -np.inf,
                    "fired": False,
                }
                for oh in open_hours
            }
        day_bar_count += 1

        # 1. Update any open-hour Opening Range accumulators
        for oh in open_hours:
            st = sessions[oh]
            if not st["started"] and hr == oh and mn == 0:
                st["started"] = True
            if st["started"] and not st["or_done"]:
                st["or_hi"] = max(st["or_hi"], h[i])
                st["or_lo"] = min(st["or_lo"], l[i])
                if np.isfinite(rvol[i]):
                    st["or_rvol_max"] = max(st["or_rvol_max"], rvol[i])
                st["bars_in_or"] += 1
                if st["bars_in_or"] >= or_bars:
                    st["or_done"] = True
                    st["or_done_bar"] = i

        # 2. Evaluate completed OR breakouts strictly AFTER or_done_bar
        if hr > max_entry_hour:
            continue
        a = atr[i]
        if not np.isfinite(a) or a <= 0.0:
            continue
        if np.isfinite(spr_atr[i]) and spr_atr[i] > max_spread_atr:
            continue
        if not np.isfinite(rvol[i]) or not np.isfinite(bvc_imb[i]):
            continue
        if min_yz_ratio > 0.0 and (not np.isfinite(yz_ratio[i]) or yz_ratio[i] < min_yz_ratio):
            continue
        if max_yz_ratio < 90.0 and (not np.isfinite(yz_ratio[i]) or yz_ratio[i] > max_yz_ratio):
            continue

        # Check sessions in reverse chronological open order (most recent completed open has priority)
        for oh in sorted(open_hours, reverse=True):
            st = sessions[oh]
            if not st["or_done"] or st["fired"]:
                continue
            elapsed = i - st["or_done_bar"]
            if elapsed < 1 or elapsed > breakout_window_bars:
                continue

            or_rng = st["or_hi"] - st["or_lo"]
            if or_rng < min_or_atr * a or or_rng > max_or_atr * a:
                continue

            buf = break_buf_atr * a
            direction = 0
            if c[i] > st["or_hi"] + buf:
                direction = 1
            elif c[i] < st["or_lo"] - buf:
                direction = -1
            if direction == 0:
                continue

            # Zarattini et al. (2024) Same-Hour RVOL confirmation
            eff_rvol = rvol[i] if rvol_mode == "bar" else max(rvol[i], st["or_rvol_max"])
            if not np.isfinite(eff_rvol) or eff_rvol < rvol_min:
                continue

            # Easley et al. (2012) BVC directional order flow confirmation
            if bvc_imb[i] * direction < bvc_min:
                continue
            if bvc_ofi_min > -0.99:
                if not np.isfinite(bvc_ofi[i]) or bvc_ofi[i] * direction < bvc_ofi_min:
                    continue

            # Optional Baltussen (2021) Return-Over-Day alignment filter
            if rod_z_align_min is not None:
                if not np.isfinite(prev_day_close) or prev_day_close <= 0.0 or not np.isfinite(yz_vol[i]) or yz_vol[i] <= 0.0:
                    continue
                rod_ret = float(np.log(c[i] / prev_day_close))
                z_rod = rod_ret / (yz_vol[i] * np.sqrt(max(1.0, float(day_bar_count))))
                if z_rod * direction < float(rod_z_align_min):
                    continue

            # Optional HTF alignment
            if not _htf_allows(feat, i, direction, htf_mode):
                continue

            sl_dist = _compute_sniper_sl_dist(
                atr_val=a,
                yz_px_val=yz_px[i],
                or_range=or_rng,
                sl_mode=sl_mode,
                sl_mult=sl_mult,
                min_sl_dollars=min_sl_dollars,
                max_sl_dollars=max_sl_dollars,
            )
            if not np.isfinite(sl_dist) or sl_dist <= 0.0:
                continue

            # Mark this session fired for the day (strictly one-shot per open)
            st["fired"] = True

            # Tier 2 (2.0% A+) when RVOL >= 1.50, strong BVC >= 0.35, and H1 EMA50 aligned; else Tier 1 (1.0% B)
            is_aplus = (
                eff_rvol >= 1.50
                and (bvc_imb[i] * direction) >= 0.35
                and np.isfinite(h1_dir[i])
                and int(h1_dir[i]) == direction
            )

            sig_dir[i] = direction
            entry_price[i] = c[i]
            sl_price[i] = (c[i] - sl_dist) if direction == 1 else (c[i] + sl_dist)
            tp_price[i] = (c[i] + rr * sl_dist) if direction == 1 else (c[i] - rr * sl_dist)
            risk_tier[i] = 2 if is_aplus else 1
            setup_tag[i] = f"ORB_{oh:02d}H_{'L' if direction == 1 else 'S'}"
            be_arr[i] = be_r
            tr_arr[i] = trail_start_r
            mh_arr[i] = max_hold_bars
            break  # at most one signal on bar i

    sig["sig_dir"] = sig_dir
    sig["entry_mode"] = entry_mode
    sig["entry_price"] = entry_price
    sig["ttl_bars"] = ttl_bars
    sig["sl_price"] = sl_price
    sig["tp_price"] = tp_price
    sig["risk_tier"] = risk_tier
    sig["setup_tag"] = setup_tag
    sig["be_r"] = be_arr
    sig["trail_start_r"] = tr_arr
    sig["max_hold_bars"] = mh_arr
    return sig


# ---------------------------------------------------------------------------
# Signal Generator 2: Market Intraday Momentum (Gao 2018; Baltussen 2021)
# ---------------------------------------------------------------------------

def generate_imom_signals(
    df: pd.DataFrame,
    feat: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Causal Market Intraday Momentum (Gao et al. 2018 JFE; Baltussen et al. 2021 JFE).

    Computes prevailing early-session log return r_early = log(C[t] / P_ref) normalized by
    causal Yang-Zhang volatility scaled by sqrt(elapsed_bars):
      z_imom = r_early / (yz_vol[t] * sqrt(n_elapsed_bars))

    Supported reference modes (`ref_mode`):
      - "prev_close": Baltussen et al. (2021) Return-Over-Day (ROD) from previous XM day close
      - "day_open_01": Asian + London intraday return from 01:00 XM open
      - "london_open_09": London open return from 09:00 XM open
      - "comex_open_15": Gao et al. (2018) first-30m COMEX return from 15:00 XM open

    Signal emits strictly on the pre-registered decision bar (`signal_hour`, `signal_minute`),
    entering at the next bar open (e.g. bar 14:45 close -> 15:00 COMEX open fill; bar 16:45
    close -> 17:00 London PM Fix fill; bar 15:15 close -> 15:30 post-30m COMEX fill), and
    exits via Sniper SL, TP, or late-session intraday time exit (`max_hold_bars`).
    """
    n = len(df)
    sig = empty_signal_frame(n)
    if n == 0:
        return sig

    times = pd.to_datetime(df["time"])
    sdays = (times - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    hours = feat["hour"].to_numpy(dtype=np.int32)
    mins = feat["minute"].to_numpy(dtype=np.int32)

    o = df["open"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    atr = feat["atr"].to_numpy(dtype=np.float64)
    spr_atr = feat["spread_atr"].to_numpy(dtype=np.float64)
    rvol = feat["rvol_same_hr"].to_numpy(dtype=np.float64)
    bvc_imb = feat["bvc_imb"].to_numpy(dtype=np.float64)
    bvc_ofi = feat["bvc_ofi"].to_numpy(dtype=np.float64)
    yz_vol = feat["yz_vol"].to_numpy(dtype=np.float64)
    yz_px = feat["yz_px"].to_numpy(dtype=np.float64)
    yz_ratio = feat["yz_ratio"].to_numpy(dtype=np.float64)
    h1_dir = feat["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in feat.columns else np.zeros(n)

    ref_mode = str(cfg.get("ref_mode", "prev_close"))
    signal_hour = int(cfg.get("signal_hour", 14))
    signal_minute = int(cfg.get("signal_minute", 45))
    z_min = float(cfg.get("z_min", 0.50))
    z_max = float(cfg.get("z_max", 6.00))
    rvol_min = float(cfg.get("rvol_min", 1.00))
    bvc_ofi_min = float(cfg.get("bvc_ofi_min", 0.05))
    min_yz_ratio = float(cfg.get("min_yz_ratio", 0.0))
    max_spread_atr = float(cfg.get("max_spread_atr", 0.20))
    htf_mode = str(cfg.get("htf_mode", "none"))
    sl_mode = str(cfg.get("sl_mode", "atr_clamp"))
    sl_mult = float(cfg.get("sl_mult", 1.5))
    min_sl_dollars = float(cfg.get("min_sl_dollars", 2.5))
    max_sl_dollars = float(cfg.get("max_sl_dollars", 25.0))
    rr = float(cfg.get("rr", 2.5))
    be_r = float(cfg.get("be_r", np.nan))
    trail_start_r = float(cfg.get("trail_start_r", np.nan))
    max_hold_bars = int(cfg.get("max_hold_bars", 20))

    sig_dir = np.zeros(n, dtype=np.int8)
    entry_mode = np.full(n, "market", dtype=object)
    entry_price = np.full(n, np.nan, dtype=np.float64)
    ttl_bars = np.ones(n, dtype=np.int32)
    sl_price = np.full(n, np.nan, dtype=np.float64)
    tp_price = np.full(n, np.nan, dtype=np.float64)
    risk_tier = np.ones(n, dtype=np.int8)
    setup_tag = np.full(n, "", dtype=object)
    be_arr = np.full(n, np.nan, dtype=np.float64)
    tr_arr = np.full(n, np.nan, dtype=np.float64)
    mh_arr = np.full(n, max_hold_bars, dtype=np.int32)

    prev_day = None
    prev_day_close = np.nan
    day_open_01 = np.nan
    day_open_01_idx = -1
    lon_open_09 = np.nan
    lon_open_09_idx = -1
    comex_open_15 = np.nan
    comex_open_15_idx = -1
    day_start_idx = 0
    fired_today = False

    for i in range(n):
        d_day = sdays[i]
        hr = int(hours[i])
        mn = int(mins[i])

        if prev_day is None or d_day != prev_day:
            if prev_day is not None and i > 0:
                prev_day_close = c[i - 1]
            prev_day = d_day
            day_start_idx = i
            day_open_01 = np.nan
            day_open_01_idx = -1
            lon_open_09 = np.nan
            lon_open_09_idx = -1
            comex_open_15 = np.nan
            comex_open_15_idx = -1
            fired_today = False

        if np.isnan(day_open_01) and hr >= 1:
            day_open_01 = o[i]
            day_open_01_idx = i
        if np.isnan(lon_open_09) and hr == 9:
            lon_open_09 = o[i]
            lon_open_09_idx = i
        if np.isnan(comex_open_15) and hr == 15:
            comex_open_15 = o[i]
            comex_open_15_idx = i

        if fired_today or hr != signal_hour or mn != signal_minute:
            continue

        # Select causal reference price & elapsed bar count
        if ref_mode == "prev_close":
            p_ref = prev_day_close
            n_el = max(1, i - day_start_idx + 1)
        elif ref_mode == "day_open_01":
            p_ref = day_open_01
            n_el = max(1, i - day_open_01_idx + 1) if day_open_01_idx >= 0 else -1
        elif ref_mode == "london_open_09":
            p_ref = lon_open_09
            n_el = max(1, i - lon_open_09_idx + 1) if lon_open_09_idx >= 0 else -1
        elif ref_mode == "comex_open_15":
            p_ref = comex_open_15
            n_el = max(1, i - comex_open_15_idx + 1) if comex_open_15_idx >= 0 else -1
        else:
            raise ValueError(f"Unsupported ref_mode: {ref_mode!r}")

        if not np.isfinite(p_ref) or p_ref <= 0.0 or n_el <= 0:
            continue
        a = atr[i]
        yv = yz_vol[i]
        if not np.isfinite(a) or a <= 0.0 or not np.isfinite(yv) or yv <= 0.0:
            continue
        if np.isfinite(spr_atr[i]) and spr_atr[i] > max_spread_atr:
            continue
        if not np.isfinite(rvol[i]) or rvol[i] < rvol_min:
            continue
        if min_yz_ratio > 0.0 and (not np.isfinite(yz_ratio[i]) or yz_ratio[i] < min_yz_ratio):
            continue

        r_early = float(np.log(c[i] / p_ref))
        z_imom = r_early / (yv * np.sqrt(float(n_el)))
        abs_z = abs(z_imom)
        if abs_z < z_min or abs_z > z_max:
            continue

        direction = 1 if z_imom > 0.0 else -1

        # BVC order flow confirmation
        if bvc_ofi_min > -0.99:
            if not np.isfinite(bvc_ofi[i]) or (bvc_ofi[i] * direction) < bvc_ofi_min:
                continue

        if not _htf_allows(feat, i, direction, htf_mode):
            continue

        sl_dist = _compute_sniper_sl_dist(
            atr_val=a,
            yz_px_val=yz_px[i],
            or_range=a,
            sl_mode=sl_mode,
            sl_mult=sl_mult,
            min_sl_dollars=min_sl_dollars,
            max_sl_dollars=max_sl_dollars,
        )
        if not np.isfinite(sl_dist) or sl_dist <= 0.0:
            continue

        fired_today = True
        is_aplus = (
            abs_z >= max(1.0, z_min * 1.6)
            and rvol[i] >= max(1.25, rvol_min)
            and np.isfinite(bvc_imb[i])
            and (bvc_imb[i] * direction) >= 0.15
            and np.isfinite(h1_dir[i])
            and int(h1_dir[i]) == direction
        )

        sig_dir[i] = direction
        entry_price[i] = c[i]
        sl_price[i] = (c[i] - sl_dist) if direction == 1 else (c[i] + sl_dist)
        tp_price[i] = (c[i] + rr * sl_dist) if direction == 1 else (c[i] - rr * sl_dist)
        risk_tier[i] = 2 if is_aplus else 1
        setup_tag[i] = f"IMOM_{ref_mode}_{signal_hour:02d}{signal_minute:02d}_{'L' if direction == 1 else 'S'}"
        be_arr[i] = be_r
        tr_arr[i] = trail_start_r
        mh_arr[i] = max_hold_bars

    sig["sig_dir"] = sig_dir
    sig["entry_mode"] = entry_mode
    sig["entry_price"] = entry_price
    sig["ttl_bars"] = ttl_bars
    sig["sl_price"] = sl_price
    sig["tp_price"] = tp_price
    sig["risk_tier"] = risk_tier
    sig["setup_tag"] = setup_tag
    sig["be_r"] = be_arr
    sig["trail_start_r"] = tr_arr
    sig["max_hold_bars"] = mh_arr
    return sig


# ---------------------------------------------------------------------------
# Signal Generator 3: Dual-Schedule ORB + IMOM Fusion
# ---------------------------------------------------------------------------

def generate_dual_orb_imom_signals(
    df: pd.DataFrame,
    feat: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Combine causal ORB stream with non-overlapping IMOM stream (ORB has priority on tie)."""
    sig_orb = generate_orb_rvol_signals(df, feat, cfg["orb_cfg"])
    sig_imom = generate_imom_signals(df, feat, cfg["imom_cfg"])
    out = sig_orb.copy()
    take_imom = (out["sig_dir"].to_numpy() == 0) & (sig_imom["sig_dir"].to_numpy() != 0)
    for col in out.columns:
        out.loc[take_imom, col] = sig_imom.loc[take_imom, col]
    return out


def generate_track2_signals(
    df: pd.DataFrame,
    feat: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Unified dispatcher for Track 2 trial configurations."""
    kind = str(cfg.get("kind", "orb"))
    if kind == "orb":
        return generate_orb_rvol_signals(df, feat, cfg)
    if kind == "imom":
        return generate_imom_signals(df, feat, cfg)
    if kind == "dual":
        return generate_dual_orb_imom_signals(df, feat, cfg)
    raise ValueError(f"Unknown signal kind: {kind!r}")


# ---------------------------------------------------------------------------
# Prefix-Invariance & Academic Formula Fidelity Self-Check
# ---------------------------------------------------------------------------

def verify_prefix_invariance() -> Dict[str, Any]:
    """Verify strict causality (prefix-invariance) & academic formula fidelity."""
    rng = np.random.default_rng(2026052)
    # 7 full days of M15 bars (672 bars) so Same-Hour RVOL has >= 3..6 prior days
    n = 672
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq="15min")
    rets = rng.normal(0.00005, 0.0014, size=n)
    close = 2350.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 2350.0
    wick = 2.8
    high = np.maximum(open_, close) + rng.uniform(0.3, wick, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.3, wick, size=n)

    df_full = pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(400, 3200, size=n),
            "spread": rng.integers(15, 30, size=n),
            "h1_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
            "h4_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
            "d1_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
        }
    )

    feat_full = compute_academic_orb_imom_features(df_full, rvol_days=20, rvol_min_days=3, bvc_window=20, ofi_window=4, yz_window=20)

    # 1. Exact Yang-Zhang parity against core/quant_math/volatility_garch.py
    yz_max_diff = 0.0
    for idx in (120, 300, 480, 650):
        ref_yz = compute_yang_zhang_volatility(df_full.iloc[: idx + 1], window=20)
        got_yz = round(float(feat_full.loc[idx, "yz_vol"]), 5)
        diff = abs(ref_yz - got_yz)
        yz_max_diff = max(yz_max_diff, diff)
        assert diff <= 1e-5, f"Yang-Zhang mismatch vs core at idx={idx}: ref={ref_yz} vs got={got_yz}"

    # 2. BVC accounting identity: V_buy + V_sell == V and bvc_imb in [-1, 1]
    valid_bvc = feat_full["bvc_imb"].notna()
    assert valid_bvc.sum() > 600
    v_sum_err = float(
        np.max(
            np.abs(
                (feat_full.loc[valid_bvc, "bvc_v_buy"] + feat_full.loc[valid_bvc, "bvc_v_sell"])
                - df_full.loc[valid_bvc, "tick_volume"].astype(float)
            )
        )
    )
    assert v_sum_err < 1e-9, f"BVC volume conservation failed: err={v_sum_err}"
    assert (feat_full.loc[valid_bvc, "bvc_imb"].between(-1.0, 1.0)).all()

    # 3. Same-Hour RVOL zero-lookahead check: Day 0..2 must be NaN (min_days=3), Day 3+ valid
    sdays = (times - pd.Timedelta(hours=1)).floor("D")
    first_3_days = sdays.isin(sdays.unique()[:3])
    assert feat_full.loc[first_3_days, "rvol_same_hr"].isna().all(), "RVOL leaked intra-day on first 3 days!"
    assert feat_full.loc[~first_3_days, "rvol_same_hr"].notna().sum() > 300

    # 4. Signal prefix-invariance across ORB, IMOM, and Dual generators
    orb_cfg = {
        "kind": "orb",
        "open_hours": (9, 15, 17),
        "or_bars": 1,
        "breakout_window_bars": 8,
        "rvol_min": 0.50,
        "bvc_min": -0.50,
        "min_yz_ratio": 0.0,
        "max_spread_atr": 0.50,
        "htf_mode": "none",
        "sl_mode": "atr_clamp",
        "sl_mult": 1.4,
        "min_sl_dollars": 2.0,
        "max_sl_dollars": 25.0,
        "rr": 2.5,
        "max_hold_bars": 16,
    }
    imom_cfg = {
        "kind": "imom",
        "ref_mode": "prev_close",
        "signal_hour": 14,
        "signal_minute": 45,
        "z_min": 0.05,
        "rvol_min": 0.50,
        "bvc_ofi_min": -1.0,
        "max_spread_atr": 0.50,
        "htf_mode": "none",
        "sl_mode": "yz_clamp",
        "sl_mult": 2.2,
        "min_sl_dollars": 2.0,
        "max_sl_dollars": 25.0,
        "rr": 2.5,
        "max_hold_bars": 16,
    }
    dual_cfg = {"kind": "dual", "orb_cfg": orb_cfg, "imom_cfg": imom_cfg}

    sig_orb_full = generate_track2_signals(df_full, feat_full, orb_cfg)
    sig_imom_full = generate_track2_signals(df_full, feat_full, imom_cfg)
    sig_dual_full = generate_track2_signals(df_full, feat_full, dual_cfg)

    checked_indices = [347, 443, 539, 635, 671]  # includes exact 14:45 bars & mid-day bars
    for k in checked_indices:
        df_sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
        feat_sub = compute_academic_orb_imom_features(df_sub, rvol_days=20, rvol_min_days=3, bvc_window=20, ofi_window=4, yz_window=20)
        for col in ("rvol_same_hr", "bvc_sigma_dp", "bvc_imb", "bvc_ofi", "yz_vol", "yz_px", "yz_ratio", "atr"):
            a, b = feat_sub.loc[k, col], feat_full.loc[k, col]
            if np.isnan(a) and np.isnan(b):
                continue
            assert abs(float(a) - float(b)) < 1e-9, f"Feature leak in {col} at k={k}: {a} vs {b}"

        for name, cfg_x, sf in (
            ("orb", orb_cfg, sig_orb_full),
            ("imom", imom_cfg, sig_imom_full),
            ("dual", dual_cfg, sig_dual_full),
        ):
            ss = generate_track2_signals(df_sub, feat_sub, cfg_x)
            for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "risk_tier", "setup_tag"):
                a, b = ss.loc[k, col], sf.loc[k, col]
                if isinstance(a, (float, np.floating)) and np.isnan(a) and np.isnan(b):
                    continue
                assert a == b or (isinstance(a, (float, np.floating)) and abs(float(a) - float(b)) < 1e-9), (
                    f"Signal leak in {name}.{col} at k={k}: {a} vs {b}"
                )

    return {
        "passed": True,
        "checked_indices": checked_indices,
        "yz_core_max_diff": round(yz_max_diff, 7),
        "bvc_vol_conservation_err": v_sum_err,
        "orb_signals": int((sig_orb_full["sig_dir"] != 0).sum()),
        "imom_signals": int((sig_imom_full["sig_dir"] != 0).sum()),
        "dual_signals": int((sig_dual_full["sig_dir"] != 0).sum()),
    }


# ---------------------------------------------------------------------------
# Exact 16 Pre-Registered Academic Trials (GOLD M15 + M5 Check)
# ---------------------------------------------------------------------------

def get_preregistered_trials() -> List[Tuple[str, str, str, Dict[str, Any]]]:
    """Return exact 16 pre-registered Track 2 configurations: (id, axis, tf, cfg)."""
    base_orb = {
        "kind": "orb",
        "breakout_window_bars": 8,
        "break_buf_atr": 0.0,
        "rvol_mode": "bar",
        "bvc_ofi_min": -1.0,
        "min_yz_ratio": 0.0,
        "max_yz_ratio": 99.0,
        "max_spread_atr": 0.18,
        "min_or_atr": 0.20,
        "max_or_atr": 4.50,
        "max_entry_hour": 20,
        "be_r": np.nan,
        "trail_start_r": np.nan,
    }
    base_imom = {
        "kind": "imom",
        "z_max": 6.0,
        "min_yz_ratio": 0.0,
        "max_spread_atr": 0.18,
        "be_r": np.nan,
        "trail_start_r": np.nan,
    }

    return [
        # --- Pillar 1: ORB + Same-Hour RVOL + BVC + Yang-Zhang (8 trials: 7 M15 + 1 M5) ---
        ("T01_ORB_COMEX_15M_SNIPER", "ORB_M15", "M15", {
            **base_orb,
            "open_hours": (15,), "or_bars": 1, "rvol_min": 1.20, "bvc_min": 0.15,
            "htf_mode": "none", "sl_mode": "atr_clamp", "sl_mult": 1.4,
            "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "max_hold_bars": 20,
        }),
        ("T02_ORB_COMEX_30M_RVOL_BVC", "ORB_M15", "M15", {
            **base_orb,
            "open_hours": (15,), "or_bars": 2, "rvol_min": 1.25, "bvc_min": 0.20, "bvc_ofi_min": 0.10,
            "htf_mode": "none", "sl_mode": "atr_clamp", "sl_mult": 1.5,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 20,
        }),
        ("T03_ORB_LON_COMEX_H1", "ORB_M15", "M15", {
            **base_orb,
            "open_hours": (9, 15), "or_bars": 2, "rvol_min": 1.20, "bvc_min": 0.15,
            "htf_mode": "h1", "sl_mode": "atr_clamp", "sl_mult": 1.5,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 16,
        }),
        ("T04_ORB_3OPEN_PMFIX_YZ", "ORB_M15", "M15", {
            **base_orb,
            "open_hours": (9, 15, 17), "or_bars": 1, "rvol_min": 1.25, "bvc_min": 0.20,
            "min_yz_ratio": 0.80, "htf_mode": "h1", "sl_mode": "yz_clamp", "sl_mult": 2.2,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 16,
        }),
        ("T05_ORB_COMEX_PMFIX_SNIPER", "ORB_M15", "M15", {
            **base_orb,
            "open_hours": (15, 17), "or_bars": 1, "rvol_min": 1.15, "bvc_min": 0.15,
            "htf_mode": "h1", "sl_mode": "atr_clamp", "sl_mult": 1.3,
            "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 3.0, "max_hold_bars": 16,
        }),
        ("T06_ORB_3OPEN_TRAIL_YZ", "ORB_M15", "M15", {
            **base_orb,
            "open_hours": (9, 15, 17), "or_bars": 2, "rvol_min": 1.15, "bvc_min": 0.15,
            "min_yz_ratio": 0.75, "htf_mode": "h1", "sl_mode": "yz_clamp", "sl_mult": 2.4,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 4.0, "trail_start_r": 2.0, "be_r": 1.5,
            "max_hold_bars": 20,
        }),
        ("T07_ORB_LON_COMEX_H1H4_R30", "ORB_M15", "M15", {
            **base_orb,
            "open_hours": (9, 15), "or_bars": 1, "rvol_min": 1.30, "bvc_min": 0.20,
            "min_yz_ratio": 0.85, "htf_mode": "h1_h4", "sl_mode": "atr_clamp", "sl_mult": 1.4,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 3.0, "max_hold_bars": 20,
        }),
        ("T08_ORB_M5_COMEX_PMFIX", "ORB_M5", "M5", {
            **base_orb,
            "open_hours": (15, 17), "or_bars": 3, "breakout_window_bars": 24,
            "rvol_min": 1.30, "bvc_min": 0.20, "htf_mode": "h1",
            "sl_mode": "atr_clamp", "sl_mult": 2.2,
            "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "max_hold_bars": 48,
            "max_spread_atr": 0.24,
        }),

        # --- Pillar 2: Market Intraday Momentum IMOM (5 trials on M15) ---
        ("T09_IMOM_ROD_COMEX_BASE", "IMOM_M15", "M15", {
            **base_imom,
            "ref_mode": "prev_close", "signal_hour": 14, "signal_minute": 45,
            "z_min": 0.40, "rvol_min": 0.90, "bvc_ofi_min": 0.00, "htf_mode": "none",
            "sl_mode": "atr_clamp", "sl_mult": 1.6, "min_sl_dollars": 2.5, "max_sl_dollars": 25.0,
            "rr": 2.5, "max_hold_bars": 16,
        }),
        ("T10_IMOM_ROD_COMEX_YZ_RVOL", "IMOM_M15", "M15", {
            **base_imom,
            "ref_mode": "prev_close", "signal_hour": 14, "signal_minute": 45,
            "z_min": 0.50, "rvol_min": 1.05, "bvc_ofi_min": 0.10, "min_yz_ratio": 0.80,
            "htf_mode": "none", "sl_mode": "yz_clamp", "sl_mult": 2.5,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 20,
        }),
        ("T11_IMOM_ASIAN_LON_SNIPER", "IMOM_M15", "M15", {
            **base_imom,
            "ref_mode": "day_open_01", "signal_hour": 14, "signal_minute": 45,
            "z_min": 0.55, "rvol_min": 1.00, "bvc_ofi_min": 0.05, "htf_mode": "h1",
            "sl_mode": "atr_clamp", "sl_mult": 1.5, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
            "rr": 2.5, "max_hold_bars": 20,
        }),
        ("T12_IMOM_POST_PMFIX_17H", "IMOM_M15", "M15", {
            **base_imom,
            "ref_mode": "prev_close", "signal_hour": 16, "signal_minute": 45,
            "z_min": 0.50, "rvol_min": 1.00, "bvc_ofi_min": 0.10, "htf_mode": "none",
            "sl_mode": "atr_clamp", "sl_mult": 1.5, "min_sl_dollars": 2.5, "max_sl_dollars": 25.0,
            "rr": 2.5, "max_hold_bars": 16,
        }),
        ("T13_IMOM_GAO_COMEX30_LATE", "IMOM_M15", "M15", {
            **base_imom,
            "ref_mode": "comex_open_15", "signal_hour": 15, "signal_minute": 15,
            "z_min": 0.60, "rvol_min": 1.15, "bvc_ofi_min": 0.15, "htf_mode": "none",
            "sl_mode": "atr_clamp", "sl_mult": 1.5, "min_sl_dollars": 2.5, "max_sl_dollars": 25.0,
            "rr": 2.5, "max_hold_bars": 20,
        }),

        # --- Pillar 3: ORB + IMOM Academic Fusion (3 trials on M15) ---
        ("T14_ORB_IMOM_ALIGN_COMEX", "HYBRID_M15", "M15", {
            **base_orb,
            "open_hours": (15, 17), "or_bars": 1, "rvol_min": 1.15, "bvc_min": 0.15,
            "rod_z_align_min": 0.25, "htf_mode": "none", "sl_mode": "atr_clamp", "sl_mult": 1.5,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 20,
        }),
        ("T15_ORB_IMOM_ALIGN_3OPEN_YZ", "HYBRID_M15", "M15", {
            **base_orb,
            "open_hours": (9, 15, 17), "or_bars": 2, "rvol_min": 1.10, "bvc_min": 0.10,
            "rod_z_align_min": 0.20, "htf_mode": "h1", "sl_mode": "yz_clamp", "sl_mult": 2.4,
            "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 3.0, "trail_start_r": 2.0,
            "be_r": np.nan, "max_hold_bars": 20,
        }),
        ("T16_DUAL_ORB_PLUS_IMOM", "HYBRID_M15", "M15", {
            "kind": "dual",
            "orb_cfg": {
                **base_orb,
                "open_hours": (9, 15), "or_bars": 2, "rvol_min": 1.20, "bvc_min": 0.15,
                "htf_mode": "h1", "sl_mode": "atr_clamp", "sl_mult": 1.5,
                "min_sl_dollars": 2.5, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 16,
            },
            "imom_cfg": {
                **base_imom,
                "ref_mode": "prev_close", "signal_hour": 16, "signal_minute": 45,
                "z_min": 0.55, "rvol_min": 1.00, "bvc_ofi_min": 0.10, "htf_mode": "none",
                "sl_mode": "atr_clamp", "sl_mult": 1.5, "min_sl_dollars": 2.5, "max_sl_dollars": 25.0,
                "rr": 2.5, "max_hold_bars": 16,
            },
        }),
    ]


# ---------------------------------------------------------------------------
# Evaluation Helpers, Ranking, & +-20% Parameter Plateau
# ---------------------------------------------------------------------------

def _strip(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "daily_returns"}


def _score_design_val(rec: Dict[str, Any], cost_key: str = "RAW_15") -> float:
    """Rank strictly from Design + Val metrics (NO 2026 touched).

    Rewards balanced min(Train PF, Val PF), Train/Val Calmar, and healthy frequency;
    heavily penalizes Train PF < 1.0 or Val PF < 1.0 or undersampled strategies.
    """
    tr = rec["metrics"][cost_key]["train"]
    va = rec["metrics"][cost_key]["val"]
    if tr["trades"] < 35 or va["trades"] < 20:
        return -999.0 + va["trades"] * 0.01
    if tr["pf"] < 1.00 or va["pf"] < 1.00:
        return -50.0 + min(float(tr["pf"]), float(va["pf"]))
    min_pf = min(float(tr["pf"]), float(va["pf"]))
    mean_cal = 0.5 * (float(tr["calmar"]) + float(va["calmar"]))
    freq_bonus = 0.4 * min(float(va["trades_per_day"]), 1.0)
    return 2.0 * (min_pf - 1.0) + 0.35 * mean_cal + freq_bonus


def _print_dv_row(r: Dict[str, Any]) -> None:
    tr = r["metrics"]["RAW_15"]["train"]
    va = r["metrics"]["RAW_15"]["val"]
    st = r["metrics"]["STD_XM"]["val"]
    print(
        f"{r['id']:28s} | {r['axis']:10s} | "
        f"TR: PF={tr['pf']:4.2f} Ret={tr['total_ret_pct']:+6.1f}% DD={tr['max_dd_pct']:+5.1f}% n={tr['trades']:3d} ({tr['trades_per_day']:.2f}/d) | "
        f"VAL: PF={va['pf']:4.2f} Ret={va['total_ret_pct']:+6.1f}% DD={va['max_dd_pct']:+5.1f}% Cal={va['calmar']:+5.2f} n={va['trades']:3d} ({va['trades_per_day']:.2f}/d) | "
        f"STD VAL PF={st['pf']:4.2f}"
    )


def _build_full_masks(df: pd.DataFrame, max_holdout_time: str = "2026-11-23 23:59:59") -> Dict[str, np.ndarray]:
    t = pd.to_datetime(df["time"])
    tr = (t <= pd.Timestamp(TRAIN_END)).to_numpy(dtype=bool)
    va = ((t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END))).to_numpy(dtype=bool)
    ho = ((t >= pd.Timestamp(HOLDOUT_START)) & (t <= pd.Timestamp(max_holdout_time))).to_numpy(dtype=bool)
    e1 = ((t >= pd.Timestamp(EMBARGO_1_START)) & (t <= pd.Timestamp(EMBARGO_1_END))).to_numpy(dtype=bool)
    e2 = ((t >= pd.Timestamp(EMBARGO_2_START)) & (t <= pd.Timestamp(EMBARGO_2_END))).to_numpy(dtype=bool)
    full = (~(e1 | e2)) & (t <= pd.Timestamp(max_holdout_time)).to_numpy(dtype=bool)
    return {"train": tr, "val": va, "holdout": ho, "full": full}


def _plateau_grid(base_cfg: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Generate +-20% parameter plateau perturbations around a frozen candidate."""
    grid: List[Tuple[str, Dict[str, Any]]] = [("base", json.loads(json.dumps(base_cfg, default=str)))]
    kind = str(base_cfg.get("kind", "orb"))

    if kind == "dual":
        for sub_name, keys in (
            ("orb_cfg", ("rvol_min", "bvc_min", "sl_mult", "rr")),
            ("imom_cfg", ("z_min", "rvol_min", "sl_mult", "rr")),
        ):
            sub = base_cfg[sub_name]
            for key in keys:
                val = sub.get(key)
                if val is None or not isinstance(val, (int, float)) or val <= 0 or not np.isfinite(val):
                    continue
                for mult_lbl, mult in (("-20%", 0.8), ("+20%", 1.2)):
                    c = json.loads(json.dumps(base_cfg, default=str))
                    c[sub_name][key] = round(float(val) * mult, 5)
                    # restore nan fields if stringified
                    for sn in ("orb_cfg", "imom_cfg"):
                        for nf in ("be_r", "trail_start_r"):
                            if c[sn].get(nf) == "nan":
                                c[sn][nf] = np.nan
                    grid.append((f"{sub_name}.{key}{mult_lbl}", c))
        # restore nan on base
        for sn in ("orb_cfg", "imom_cfg"):
            for nf in ("be_r", "trail_start_r"):
                if grid[0][1][sn].get(nf) == "nan":
                    grid[0][1][sn][nf] = np.nan
        return grid

    keys = (
        ("rvol_min", "bvc_min", "sl_mult", "rr", "max_spread_atr", "rod_z_align_min")
        if kind == "orb"
        else ("z_min", "rvol_min", "bvc_ofi_min", "sl_mult", "rr", "max_spread_atr")
    )
    # rebuild base cleanly preserving nan/tuples
    grid = [("base", dict(base_cfg))]
    for key in keys:
        val = base_cfg.get(key)
        if val is None or not isinstance(val, (int, float)) or val <= 0 or not np.isfinite(val):
            continue
        for mult_lbl, mult in (("-20%", 0.8), ("+20%", 1.2)):
            c = dict(base_cfg)
            c[key] = round(float(val) * mult, 5)
            grid.append((f"{key}{mult_lbl}", c))
    return grid


def _restore_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Restore tuple/NaN types after JSON round-trip."""
    out = dict(cfg)
    if "open_hours" in out and isinstance(out["open_hours"], list):
        out["open_hours"] = tuple(int(x) for x in out["open_hours"])
    for nf in ("be_r", "trail_start_r"):
        if nf in out:
            v = out[nf]
            if v is None or v == "nan" or (isinstance(v, float) and np.isnan(v)):
                out[nf] = np.nan
            else:
                out[nf] = float(v)
    if out.get("kind") == "dual":
        out["orb_cfg"] = _restore_cfg(out["orb_cfg"])
        out["imom_cfg"] = _restore_cfg(out["imom_cfg"])
    return out


# ---------------------------------------------------------------------------
# Phase 1: Design + Val ONLY (holdout_unlocked=False)
# ---------------------------------------------------------------------------

def run_phase1() -> Dict[str, Any]:
    """Execute <= 16 pre-registered trials strictly on Design + Val with holdout_unlocked=False."""
    t0 = time.time()
    print("=== TRACK 2 PREFIX-INVARIANCE & FORMULA-FIDELITY SELF-CHECK ===")
    pi_res = verify_prefix_invariance()
    print("Self-check passed:", pi_res)

    print("\n=== PHASE 1: DESIGN + VAL ONLY (holdout_unlocked=False) ===")
    df_m15, val_mask_m15 = load_dataset("M15", split="val", holdout_unlocked=False, include_htf=True)
    _, tr_sub_m15 = load_dataset("M15", split="train", holdout_unlocked=False, include_htf=False)
    train_mask_m15 = np.zeros(len(df_m15), dtype=bool)
    train_mask_m15[: len(tr_sub_m15)] = tr_sub_m15
    feat_m15 = compute_academic_orb_imom_features(df_m15, rvol_days=20, rvol_min_days=3, bvc_window=20, ofi_window=4, yz_window=20)

    df_m5, val_mask_m5 = load_dataset("M5", split="val", holdout_unlocked=False, include_htf=True)
    _, tr_sub_m5 = load_dataset("M5", split="train", holdout_unlocked=False, include_htf=False)
    train_mask_m5 = np.zeros(len(df_m5), dtype=bool)
    train_mask_m5[: len(tr_sub_m5)] = tr_sub_m5
    feat_m5 = compute_academic_orb_imom_features(df_m5, rvol_days=20, rvol_min_days=3, bvc_window=60, ofi_window=12, yz_window=20)

    specs = get_preregistered_trials()
    assert len(specs) <= N_TRACK_BUDGET, f"Exceeded {N_TRACK_BUDGET} trial cap!"

    acct = ACCOUNT_PROFILES["USD_1000"]
    trials: List[Dict[str, Any]] = []
    for tid, axis, tf, cfg in specs:
        if tf == "M15":
            df_use, feat_use, tr_m, va_m = df_m15, feat_m15, train_mask_m15, val_mask_m15
        else:
            df_use, feat_use, tr_m, va_m = df_m5, feat_m5, train_mask_m5, val_mask_m5

        sig = generate_track2_signals(df_use, feat_use, cfg)
        metrics: Dict[str, Any] = {}
        for cost_key in ("RAW_15", "STD_XM"):
            cost = COST_PROFILES[cost_key]
            tr_res = _strip(run_backtest(df_use, sig, tr_m, cost=cost, acct=acct, rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            va_res = _strip(run_backtest(df_use, sig, va_m, cost=cost, acct=acct, rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            metrics[cost_key] = {"train": tr_res, "val": va_res}
        rec = {"id": tid, "axis": axis, "tf": tf, "cfg": cfg, "metrics": metrics}
        rec["score_dv"] = round(_score_design_val(rec, "RAW_15"), 4)
        trials.append(rec)
        _print_dv_row(rec)

    ranked = sorted(trials, key=lambda r: r["score_dv"], reverse=True)
    frozen_top2 = [ranked[0]["id"], ranked[1]["id"]]
    print(f"\nFrozen Top 2 strictly from Design+Val: {frozen_top2}")

    payload: Dict[str, Any] = {
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "track": "track2_orb_imom",
        "academic_sources": [
            "Zarattini, Barbon & Aziz (2024, SSRN) - ORB + Same-Hour RVOL",
            "Caminschi & Heaney (2014, JFM) - London PM Gold Fix (17:00 XM)",
            "Easley, Lopez de Prado & O'Hara (2012, RFS) - Bulk Volume Classification (BVC)",
            "Yang & Zhang (2000, Journal of Business) - Drift-Independent Range Volatility",
            "Gao, Han, Li & Zhou (2018, JFE) - Market Intraday Momentum",
            "Baltussen, Da, Lammers & Martens (2021, JFE) - Hedging Demand & Intraday Momentum (ROD)",
        ],
        "prefix_invariance": pi_res,
        "n_trials_track": len(trials),
        "n_trials_budget": N_TRACK_BUDGET,
        "n_combined_dsr": N_COMBINED_DSR,
        "holdout_unlocked": False,
        "risk_profile": {
            "base_risk_aplus": SAFER_RCFG.base_risk_aplus,
            "base_risk_b": SAFER_RCFG.base_risk_b,
            "dd_throttle": "1.0 / 0.75 (-10%) / 0.50 (-16%) / Halt (-25%)",
            "max_open_risk_pct": SAFER_RCFG.max_open_risk_pct,
            "daily_loss_stop_pct": SAFER_RCFG.daily_loss_stop_pct,
        },
        "ranked_design_val_ids": [r["id"] for r in ranked],
        "frozen_top2_ids": frozen_top2,
        "trials": trials,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Saved Phase 1 Design+Val results to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


# ---------------------------------------------------------------------------
# Phase 2: One-Time Blind 2026 Holdout Unlock for Frozen Top 2
# ---------------------------------------------------------------------------

def run_phase2() -> Dict[str, Any]:
    """Unlock Blind 2026 Holdout ONCE for the top 2 frozen Design+Val candidates."""
    t0 = time.time()
    if not OUT_PATH.exists():
        raise FileNotFoundError(f"Phase 1 output not found at {OUT_PATH}; run --phase phase1 first.")
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    frozen_ids: List[str] = payload["frozen_top2_ids"]
    trial_map = {t["id"]: t for t in payload["trials"]}

    print(f"\n=== PHASE 2: ONE-TIME BLIND 2026 HOLDOUT UNLOCK FOR {frozen_ids} ===")
    df_m15_full, _ = load_dataset("M15", split="full", holdout_unlocked=True, include_htf=True)
    feat_m15_full = compute_academic_orb_imom_features(df_m15_full, rvol_days=20, rvol_min_days=3, bvc_window=20, ofi_window=4, yz_window=20)
    masks_m15 = _build_full_masks(df_m15_full)

    need_m5 = any(trial_map[cid]["tf"] == "M5" for cid in frozen_ids)
    df_m5_full = feat_m5_full = masks_m5 = None
    if need_m5:
        df_m5_full, _ = load_dataset("M5", split="full", holdout_unlocked=True, include_htf=True)
        feat_m5_full = compute_academic_orb_imom_features(df_m5_full, rvol_days=20, rvol_min_days=3, bvc_window=60, ofi_window=12, yz_window=20)
        masks_m5 = _build_full_masks(df_m5_full)

    combos = [
        ("USD_RAW_15", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], SAFER_RCFG),
        ("USD_RAW_UNHALTED", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], SAFER_RCFG_UNHALTED),
        ("USD_STD_XM", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["STD_XM"], SAFER_RCFG),
        ("USD_RAW_STRESS_1_5X", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_STRESS_1_5X"], SAFER_RCFG),
        ("CENT_RAW_15", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["RAW_15"], SAFER_RCFG),
        ("CENT_STD_XM", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["STD_XM"], SAFER_RCFG),
    ]

    frozen_audit: Dict[str, Any] = {}
    plateau_audit: Dict[str, List[Dict[str, Any]]] = {}

    for cid in frozen_ids:
        trec = trial_map[cid]
        tf = trec["tf"]
        cfg = _restore_cfg(trec["cfg"])
        if tf == "M15":
            df_use, feat_use, masks_use = df_m15_full, feat_m15_full, masks_m15
        else:
            df_use, feat_use, masks_use = df_m5_full, feat_m5_full, masks_m5

        sig = generate_track2_signals(df_use, feat_use, cfg)
        res_block: Dict[str, Any] = {"tf": tf, "cfg": cfg}
        for label, acct, cost, rc in combos:
            sp_out = {}
            for sp_name in ("train", "val", "holdout", "full"):
                r = run_backtest(df_use, sig, masks_use[sp_name], cost=cost, acct=acct, rcfg=rc, n_trials_dsr=N_COMBINED_DSR)
                sp_out[sp_name] = _strip(r)
            res_block[label] = sp_out
        frozen_audit[cid] = res_block

        h_raw = res_block["USD_RAW_15"]["holdout"]
        h_std = res_block["USD_STD_XM"]["holdout"]
        h_str = res_block["USD_RAW_STRESS_1_5X"]["holdout"]
        c_raw = res_block["CENT_RAW_15"]["holdout"]
        c_std = res_block["CENT_STD_XM"]["holdout"]
        f_unh = res_block["USD_RAW_UNHALTED"]["full"]
        print(
            f"{cid:28s} ({tf}) | HO26 RAW: PF={h_raw['pf']:4.2f} Ret={h_raw['total_ret_pct']:+6.1f}% DD={h_raw['max_dd_pct']:+5.1f}% "
            f"n={h_raw['trades']:3d} ({h_raw['trades_per_day']:.2f}/d) p={h_raw['p_boot']:.4f} | "
            f"STD PF={h_std['pf']:4.2f} | 1.5x PF={h_str['pf']:4.2f} | CENT_RAW PF={c_raw['pf']:4.2f} | CENT_STD PF={c_std['pf']:4.2f} | "
            f"UNHALT FULL: PF={f_unh['pf']:4.2f} CAGR={f_unh['cagr_pct']:+5.1f}% DD={f_unh['max_dd_pct']:+5.1f}% "
            f"Cal={f_unh['calmar']:+4.2f} n={f_unh['trades']:3d} DSR48={f_unh['dsr']:.4f}"
        )

        # +-20% Parameter Plateau
        p_rows: List[Dict[str, Any]] = []
        for pname, pcfg in _plateau_grid(cfg):
            psig = generate_track2_signals(df_use, feat_use, pcfg)
            rv = _strip(run_backtest(df_use, psig, masks_use["val"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            rh = _strip(run_backtest(df_use, psig, masks_use["holdout"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            rf = _strip(run_backtest(df_use, psig, masks_use["full"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG_UNHALTED, n_trials_dsr=N_COMBINED_DSR))
            p_rows.append({"param": pname, "val": rv, "holdout": rh, "full_unhalted": rf})
        plateau_audit[cid] = p_rows
        pass_ho = sum(1 for row in p_rows if row["holdout"]["pf"] >= 1.0)
        pass_full = sum(1 for row in p_rows if row["full_unhalted"]["pf"] >= 1.0)
        print(f"  Plateau (+-20%) {cid}: HO26 PF>=1.0 {pass_ho}/{len(p_rows)}, Full Unhalted PF>=1.0 {pass_full}/{len(p_rows)}")

    payload["holdout_unlocked"] = True
    payload["blind_holdout_2026_audit"] = {
        "audited_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "holdout_window": "2026-01-08 00:00:00 -> 2026-11-23 23:59:59",
        "n_combined_dsr": N_COMBINED_DSR,
        "frozen_candidates": frozen_audit,
        "parameter_plateau": plateau_audit,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved complete Track 2 audit to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Sniper v5.2 Track 2: Academic ORB+RVOL & IMOM Research")
    parser.add_argument("--phase", choices=("phase1", "phase2"), default="phase1")
    args = parser.parse_args()
    if args.phase == "phase1":
        run_phase1()
    else:
        run_phase2()


if __name__ == "__main__":
    main()
