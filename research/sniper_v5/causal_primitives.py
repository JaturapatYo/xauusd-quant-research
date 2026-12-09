"""Strictly causal, scale-free primitives for Sniper v5 ablation research.

Four independent pillars sharing a common causal feature base:
  - Pillar A (SMC): Causal L/R-shifted Swings -> BOS/CHoCH -> One-Shot Order Block
  - Pillar B (ICT): Causal Asian Range + PDH/PDL + Swing Liquidity -> Killzone Sweep -> 3-Bar FVG
  - Pillar C (Order Flow Proxy): CLV Tick-Volume Delta, CVD Divergence, Effort-vs-Result Absorption, Initiative Flow
  - Pillar D (Quant Math): Scale-free core/quant_math features (ATR, EWMA sigma, VWAP z, Hurst/VR, spread/ATR, HTF EMA/DP)

Every calculation at bar t depends strictly on bars 0..t (verified by prefix-invariance unit tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from core.quant_math.scale_free_features import compute_scale_free_features


# ---------------------------------------------------------------------------
# Pillar D: Quant Math & Causal Session Liquidity Base
# ---------------------------------------------------------------------------

def compute_quant_math_layer(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal scale-free math features reusing core.quant_math."""
    base = compute_scale_free_features(df)
    work = df.reset_index(drop=True)
    t = pd.to_datetime(work["time"])
    o = work["open"].astype(float)
    h = work["high"].astype(float)
    l = work["low"].astype(float)
    c = work["close"].astype(float)
    vol = work["tick_volume"].astype(float).clip(lower=1.0)

    out = base.copy()
    out["ema20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    out["ema50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
    out["ema20_slope_atr"] = (out["ema20"] - out["ema20"].shift(4)) / out["atr"].replace(0.0, np.nan)

    # Local dealing-range position [0, 1] over 48 bars
    hi48 = h.rolling(48, min_periods=20).max()
    lo48 = l.rolling(48, min_periods=20).min()
    out["dealing_pos_48"] = (c - lo48) / (hi48 - lo48).replace(0.0, np.nan)

    # Causal intraday session VWAP resetting at 01:00 XM server time
    sday = (t - pd.Timedelta(hours=1)).dt.floor("D")
    tp = (h + l + c) / 3.0
    tpv = tp * vol
    tp2v = (tp ** 2) * vol
    cum_vol = vol.groupby(sday).cumsum()
    cum_tpv = tpv.groupby(sday).cumsum()
    cum_tp2v = tp2v.groupby(sday).cumsum()
    bar_in_day = vol.groupby(sday).cumcount() + 1

    svwap = cum_tpv / cum_vol.replace(0.0, np.nan)
    svar = np.maximum(0.0, cum_tp2v / cum_vol.replace(0.0, np.nan) - svwap ** 2)
    ssd = np.sqrt(svar)
    svwap_z = (c - svwap) / ssd.replace(0.0, np.nan)
    out["session_vwap"] = np.where(bar_in_day >= 6, svwap, np.nan)
    out["session_vwap_z"] = np.where(bar_in_day >= 6, svwap_z, np.nan)

    # Preserve HTF context columns if present on df
    for col in work.columns:
        if col.startswith(("h1_", "h4_", "d1_")):
            out[col] = work[col].to_numpy()

    out["hour"] = t.dt.hour.to_numpy(dtype=np.int32)
    out["minute"] = t.dt.minute.to_numpy(dtype=np.int32)
    out.index = df.index
    return out


def detect_causal_swings(
    high: np.ndarray,
    low: np.ndarray,
    left: int = 3,
    right: int = 3,
) -> Dict[str, np.ndarray]:
    """Strictly causal swing high/low detector.

    A pivot at index p = t - right is confirmed ONLY at bar t = p + right.
    No bar index > t is ever read when filling values at row t.
    """
    n = len(high)
    last_sh = np.full(n, np.nan, dtype=np.float64)
    last_sh_idx = np.full(n, -1, dtype=np.int32)
    prev_sh = np.full(n, np.nan, dtype=np.float64)
    last_sl = np.full(n, np.nan, dtype=np.float64)
    last_sl_idx = np.full(n, -1, dtype=np.int32)
    prev_sl = np.full(n, np.nan, dtype=np.float64)
    new_sh = np.zeros(n, dtype=bool)
    new_sl = np.zeros(n, dtype=bool)

    cur_sh = np.nan
    cur_sh_i = -1
    prv_sh = np.nan
    cur_sl = np.nan
    cur_sl_i = -1
    prv_sl = np.nan

    min_t = left + right
    for t in range(n):
        if t >= min_t:
            p = t - right
            # Strictly > on left, >= on right across [p - left .. p + right]
            # Notice p + right == t, so max index accessed is t!
            h_p = high[p]
            if h_p > np.max(high[p - left : p]) and h_p >= np.max(high[p + 1 : t + 1]):
                prv_sh = cur_sh
                cur_sh = h_p
                cur_sh_i = p
                new_sh[t] = True

            l_p = low[p]
            if l_p < np.min(low[p - left : p]) and l_p <= np.min(low[p + 1 : t + 1]):
                prv_sl = cur_sl
                cur_sl = l_p
                cur_sl_i = p
                new_sl[t] = True

        last_sh[t] = cur_sh
        last_sh_idx[t] = cur_sh_i
        prev_sh[t] = prv_sh
        last_sl[t] = cur_sl
        last_sl_idx[t] = cur_sl_i
        prev_sl[t] = prv_sl

    return {
        "last_sh": last_sh,
        "last_sh_idx": last_sh_idx,
        "prev_sh": prev_sh,
        "last_sl": last_sl,
        "last_sl_idx": last_sl_idx,
        "prev_sl": prev_sl,
        "new_sh": new_sh,
        "new_sl": new_sl,
    }


def compute_causal_liquidity_levels(
    times: pd.Series,
    high: np.ndarray,
    low: np.ndarray,
    asian_start_hr: int = 1,
    asian_end_hr: int = 8,
) -> Dict[str, np.ndarray]:
    """Accumulate Asian H/L (01:00..08:00) and Previous Day H/L strictly causally."""
    t_dt = pd.to_datetime(times)
    sdays = (t_dt - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    hours = t_dt.dt.hour.to_numpy(dtype=np.int32)
    n = len(high)

    pdh = np.full(n, np.nan, dtype=np.float64)
    pdl = np.full(n, np.nan, dtype=np.float64)
    asian_hi = np.full(n, np.nan, dtype=np.float64)
    asian_lo = np.full(n, np.nan, dtype=np.float64)
    asian_ready = np.zeros(n, dtype=bool)

    prev_day = None
    cur_day_hi = -np.inf
    cur_day_lo = np.inf
    cur_pdh = np.nan
    cur_pdl = np.nan

    a_hi = -np.inf
    a_lo = np.inf
    a_cnt = 0

    for t in range(n):
        d = sdays[t]
        hr = hours[t]
        if prev_day is None or d != prev_day:
            if prev_day is not None and np.isfinite(cur_day_hi):
                cur_pdh = cur_day_hi
                cur_pdl = cur_day_lo
            prev_day = d
            cur_day_hi = high[t]
            cur_day_lo = low[t]
            a_hi = -np.inf
            a_lo = np.inf
            a_cnt = 0
        else:
            if high[t] > cur_day_hi:
                cur_day_hi = high[t]
            if low[t] < cur_day_lo:
                cur_day_lo = low[t]

        if asian_start_hr <= hr < asian_end_hr:
            if high[t] > a_hi:
                a_hi = high[t]
            if low[t] < a_lo:
                a_lo = low[t]
            a_cnt += 1

        pdh[t] = cur_pdh
        pdl[t] = cur_pdl
        if hr >= asian_end_hr and a_cnt >= 4 and np.isfinite(a_hi) and np.isfinite(a_lo):
            asian_hi[t] = a_hi
            asian_lo[t] = a_lo
            asian_ready[t] = True

    return {
        "pdh": pdh,
        "pdl": pdl,
        "asian_hi": asian_hi,
        "asian_lo": asian_lo,
        "asian_ready": asian_ready,
    }


def compute_orderflow_features(df: pd.DataFrame, math_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Compute strictly causal MT5 Order-Flow proxy features from OHLC + tick_volume."""
    work = df.reset_index(drop=True)
    o = work["open"].astype(float)
    h = work["high"].astype(float)
    l = work["low"].astype(float)
    c = work["close"].astype(float)
    vol = work["tick_volume"].astype(float).clip(lower=1.0)

    rng = (h - l).clip(lower=1e-6)
    clv = ((c - l) - (h - c)) / rng  # Close Location Value in [-1, +1]
    body = (c - o).abs()
    body_ratio = body / rng
    wick_low_ratio = (np.minimum(o, c) - l) / rng
    wick_high_ratio = (h - np.maximum(o, c)) / rng

    bar_delta = clv * vol
    delta_mean = bar_delta.rolling(96, min_periods=32).mean()
    delta_std = bar_delta.rolling(96, min_periods=32).std().replace(0.0, np.nan)
    delta_z = (bar_delta - delta_mean) / delta_std

    cvd_24 = bar_delta.rolling(24, min_periods=8).sum()
    cvd_48 = bar_delta.rolling(48, min_periods=16).sum()

    # Volume efficiency (volume per dollar moved, high = absorption/climax)
    if math_df is not None and "atr" in math_df.columns:
        atr = math_df["atr"].astype(float).reset_index(drop=True)
        tick_vol_z = math_df["tick_vol_z"].astype(float).reset_index(drop=True)
    else:
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        lv = np.log(vol)
        tick_vol_z = (lv - lv.rolling(96).mean()) / lv.rolling(96).std()

    body_atr = body / atr.replace(0.0, np.nan)
    range_atr = rng / atr.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "clv": clv,
            "body_ratio": body_ratio,
            "wick_low_ratio": wick_low_ratio,
            "wick_high_ratio": wick_high_ratio,
            "bar_delta": bar_delta,
            "delta_z": delta_z,
            "cvd_24": cvd_24,
            "cvd_48": cvd_48,
            "tick_vol_z": tick_vol_z,
            "body_atr": body_atr,
            "range_atr": range_atr,
        },
        index=df.index,
    )
    return out


# ---------------------------------------------------------------------------
# Signal Frame Schema & Helpers
# ---------------------------------------------------------------------------

def empty_signal_frame(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sig_dir": np.zeros(n, dtype=np.int8),
            "entry_mode": np.full(n, "", dtype=object),
            "entry_price": np.full(n, np.nan, dtype=np.float64),
            "ttl_bars": np.zeros(n, dtype=np.int32),
            "sl_price": np.full(n, np.nan, dtype=np.float64),
            "tp_price": np.full(n, np.nan, dtype=np.float64),
            "risk_tier": np.ones(n, dtype=np.int8),  # 2=A+, 1=B
            "setup_tag": np.full(n, "", dtype=object),
            "be_r": np.full(n, np.nan, dtype=np.float64),
            "trail_start_r": np.full(n, np.nan, dtype=np.float64),
            "max_hold_bars": np.zeros(n, dtype=np.int32),
        }
    )


def _session_allowed(hour: int, mode: str) -> bool:
    if mode == "killzones":
        return (9 <= hour < 12) or (15 <= hour < 18)
    if mode == "london_ny":
        return 8 <= hour < 19
    if mode == "no_rollover":
        return 2 <= hour < 22
    if mode == "ny_only":
        return 14 <= hour < 19
    return True


def _sl_bounds_ok(sl_dist: float, atr_val: float, cfg: Dict[str, Any]) -> bool:
    if not np.isfinite(sl_dist) or not np.isfinite(atr_val) or atr_val <= 0:
        return False
    min_pts = float(cfg.get("min_sl_dollars", 2.0))
    max_pts = float(cfg.get("max_sl_dollars", 25.0))
    min_atr = float(cfg.get("min_sl_atr", 0.5))
    max_atr = float(cfg.get("max_sl_atr", 2.5))
    return (sl_dist >= max(min_pts, min_atr * atr_val)) and (sl_dist <= min(max_pts, max_atr * atr_val))


# ---------------------------------------------------------------------------
# Pillar A: Standalone SMC (Causal BOS/CHoCH + One-Shot Order Block)
# ---------------------------------------------------------------------------

def generate_smc_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Standalone SMC strategy: Causal Swings -> BOS/CHoCH Displacement -> One-Shot OB."""
    n = len(df)
    sig = empty_signal_frame(n)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    htf_dir = math_df["h4_ema50_dir"].to_numpy(dtype=np.float64) if "h4_ema50_dir" in math_df else np.zeros(n)
    htf_dp = math_df["h4_dealing_pos"].to_numpy(dtype=np.float64) if "h4_dealing_pos" in math_df else np.full(n, 0.5)

    left = int(cfg.get("swing_left", 3))
    right = int(cfg.get("swing_right", 3))
    swings = detect_causal_swings(h, l, left=left, right=right)
    last_sh = swings["last_sh"]
    last_sl = swings["last_sl"]

    disp_atr = float(cfg.get("disp_atr", 0.9))
    ob_lookback = int(cfg.get("ob_lookback", 6))
    ob_ttl = int(cfg.get("ob_ttl", 16))
    entry_style = str(cfg.get("entry_style", "ob_retest"))  # ob_retest | bos_pullback_confirm
    session_mode = str(cfg.get("session_mode", "london_ny"))
    use_htf_bias = bool(cfg.get("use_htf_bias", True))
    use_dp = bool(cfg.get("use_discount_premium", True))
    rr = float(cfg.get("rr", 2.5))
    sl_buf_atr = float(cfg.get("sl_buf_atr", 0.25))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.35))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 96))

    last_broken_sh = np.nan
    last_broken_sl = np.nan
    struct_bias = 0

    # Active pending pullback confirmation OB (for bos_pullback_confirm)
    act_dir = 0
    act_hi = np.nan
    act_lo = np.nan
    act_exp = -1

    warmup = max(60, left + right + 10)
    for t in range(warmup, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue

        # 1. If in bos_pullback_confirm mode, check if bar t dipped into active OB & closed in OB dir
        if entry_style == "bos_pullback_confirm" and act_dir != 0:
            if t > act_exp:
                act_dir = 0
            elif act_dir == 1 and l[t] <= act_hi and c[t] > act_lo and c[t] > o[t]:
                sl_px = act_lo - sl_buf_atr * a
                sl_dist = c[t] - sl_px
                if _session_allowed(int(hours[t]), session_mode) and spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = 1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] + rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if (not use_htf_bias or htf_dir[t] >= 0) else 1
                    sig.at[t, "setup_tag"] = "SMC_OB_CONF"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold
                act_dir = 0  # one-shot
            elif act_dir == -1 and h[t] >= act_lo and c[t] < act_hi and c[t] < o[t]:
                sl_px = act_hi + sl_buf_atr * a
                sl_dist = sl_px - c[t]
                if _session_allowed(int(hours[t]), session_mode) and spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = -1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] - rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if (not use_htf_bias or htf_dir[t] <= 0) else 1
                    sig.at[t, "setup_tag"] = "SMC_OB_CONF"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold
                act_dir = 0

        # 2. Check new BOS / CHoCH displacement at bar t close
        sh = last_sh[t]
        sl = last_sl[t]
        bull_break = (
            np.isfinite(sh)
            and (not np.isfinite(last_broken_sh) or sh != last_broken_sh)
            and c[t] > sh
            and c[t - 1] <= sh
            and (c[t] - o[t]) >= disp_atr * a
        )
        bear_break = (
            np.isfinite(sl)
            and (not np.isfinite(last_broken_sl) or sl != last_broken_sl)
            and c[t] < sl
            and c[t - 1] >= sl
            and (o[t] - c[t]) >= disp_atr * a
        )

        if bull_break:
            is_choch = struct_bias == -1
            last_broken_sh = sh
            struct_bias = 1
            # Locate last bearish candle before displacement as Causal Order Block
            ob_i = -1
            for j in range(t - 1, max(-1, t - ob_lookback - 1), -1):
                if c[j] < o[j]:
                    ob_i = j
                    break
            if ob_i < 0:
                ob_i = t - 1
            ob_hi = max(o[ob_i], h[ob_i] - 0.1 * (h[ob_i] - l[ob_i]))
            ob_lo = l[ob_i]
            if (not use_htf_bias or htf_dir[t] > 0) and (not use_dp or not np.isfinite(htf_dp[t]) or htf_dp[t] <= 0.65):
                if entry_style == "bos_pullback_confirm":
                    act_dir, act_hi, act_lo, act_exp = 1, ob_hi, ob_lo, t + ob_ttl
                else:
                    sl_px = ob_lo - sl_buf_atr * a
                    sl_dist = ob_hi - sl_px
                    if _session_allowed(int(hours[t]), session_mode) and spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                        sig.at[t, "sig_dir"] = 1
                        sig.at[t, "entry_mode"] = "limit"
                        sig.at[t, "entry_price"] = ob_hi
                        sig.at[t, "ttl_bars"] = ob_ttl
                        sig.at[t, "sl_price"] = sl_px
                        sig.at[t, "tp_price"] = ob_hi + rr * sl_dist
                        sig.at[t, "risk_tier"] = 2 if is_choch else 1
                        sig.at[t, "setup_tag"] = "SMC_CHOCH_OB" if is_choch else "SMC_BOS_OB"
                        sig.at[t, "be_r"] = be_r
                        sig.at[t, "trail_start_r"] = trail_r
                        sig.at[t, "max_hold_bars"] = max_hold

        elif bear_break:
            is_choch = struct_bias == 1
            last_broken_sl = sl
            struct_bias = -1
            ob_i = -1
            for j in range(t - 1, max(-1, t - ob_lookback - 1), -1):
                if c[j] > o[j]:
                    ob_i = j
                    break
            if ob_i < 0:
                ob_i = t - 1
            ob_hi = h[ob_i]
            ob_lo = min(o[ob_i], l[ob_i] + 0.1 * (h[ob_i] - l[ob_i]))
            if (not use_htf_bias or htf_dir[t] < 0) and (not use_dp or not np.isfinite(htf_dp[t]) or htf_dp[t] >= 0.35):
                if entry_style == "bos_pullback_confirm":
                    act_dir, act_hi, act_lo, act_exp = -1, ob_hi, ob_lo, t + ob_ttl
                else:
                    sl_px = ob_hi + sl_buf_atr * a
                    sl_dist = sl_px - ob_lo
                    if _session_allowed(int(hours[t]), session_mode) and spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                        sig.at[t, "sig_dir"] = -1
                        sig.at[t, "entry_mode"] = "limit"
                        sig.at[t, "entry_price"] = ob_lo
                        sig.at[t, "ttl_bars"] = ob_ttl
                        sig.at[t, "sl_price"] = sl_px
                        sig.at[t, "tp_price"] = ob_lo - rr * sl_dist
                        sig.at[t, "risk_tier"] = 2 if is_choch else 1
                        sig.at[t, "setup_tag"] = "SMC_CHOCH_OB" if is_choch else "SMC_BOS_OB"
                        sig.at[t, "be_r"] = be_r
                        sig.at[t, "trail_start_r"] = trail_r
                        sig.at[t, "max_hold_bars"] = max_hold

    return sig


# ---------------------------------------------------------------------------
# Pillar B: Standalone ICT (Asian/PDH/Swing Liquidity Sweep + Causal 3-Bar FVG)
# ---------------------------------------------------------------------------

def detect_ict_liquidity_sweeps(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    sweep_min_atr: float = 0.12,
    use_swings: bool = True,
    swing_lr: int = 4,
) -> pd.DataFrame:
    """Compute strictly causal liquidity sweep events + causal 3-bar FVG zones."""
    n = len(df)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)

    liq = compute_causal_liquidity_levels(df["time"], h, l)
    swings = detect_causal_swings(h, l, left=swing_lr, right=swing_lr)

    bull_sweep = np.zeros(n, dtype=bool)
    bear_sweep = np.zeros(n, dtype=bool)
    sweep_extreme = np.full(n, np.nan, dtype=np.float64)
    sweep_pool = np.full(n, "", dtype=object)

    # Track one-shot swing sweep so the same swing level isn't swept twice
    used_sh = np.nan
    used_sl = np.nan

    # Track Asian/PDH daily one-shot
    t_dt = pd.to_datetime(df["time"])
    sdays = (t_dt - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    prev_day = None
    day_used_al = False
    day_used_ah = False
    day_used_pdl = False
    day_used_pdh = False

    for t in range(3, n):
        d = sdays[t]
        if prev_day is None or d != prev_day:
            prev_day = d
            day_used_al = False
            day_used_ah = False
            day_used_pdl = False
            day_used_pdh = False

        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        buf = sweep_min_atr * a

        # Bullish SSL Sweep checks: Asian Low, PDL, Causal Swing Low
        b_pool = ""
        if liq["asian_ready"][t] and not day_used_al:
            al = liq["asian_lo"][t]
            if l[t] <= al - buf and c[t] > al:
                b_pool = "ASIAN_L"
                day_used_al = True
        if not b_pool and np.isfinite(liq["pdl"][t]) and not day_used_pdl:
            pdl_v = liq["pdl"][t]
            if l[t] <= pdl_v - buf and c[t] > pdl_v:
                b_pool = "PDL"
                day_used_pdl = True
        if not b_pool and use_swings and np.isfinite(swings["last_sl"][t]):
            ssl = swings["last_sl"][t]
            if ssl != used_sl and l[t] <= ssl - buf and c[t] > ssl:
                b_pool = "SWING_SSL"
                used_sl = ssl

        if b_pool:
            bull_sweep[t] = True
            sweep_extreme[t] = l[t]
            sweep_pool[t] = b_pool

        # Bearish BSL Sweep checks: Asian High, PDH, Causal Swing High
        s_pool = ""
        if liq["asian_ready"][t] and not day_used_ah:
            ah = liq["asian_hi"][t]
            if h[t] >= ah + buf and c[t] < ah:
                s_pool = "ASIAN_H"
                day_used_ah = True
        if not s_pool and np.isfinite(liq["pdh"][t]) and not day_used_pdh:
            pdh_v = liq["pdh"][t]
            if h[t] >= pdh_v + buf and c[t] < pdh_v:
                s_pool = "PDH"
                day_used_pdh = True
        if not s_pool and use_swings and np.isfinite(swings["last_sh"][t]):
            bsl = swings["last_sh"][t]
            if bsl != used_sh and h[t] >= bsl + buf and c[t] < bsl:
                s_pool = "SWING_BSL"
                used_sh = bsl

        if s_pool and not b_pool:
            bear_sweep[t] = True
            sweep_extreme[t] = h[t]
            sweep_pool[t] = s_pool

    # Strictly causal 3-bar FVG known at bar t close (compares bar t vs bar t-2)
    bull_fvg = np.zeros(n, dtype=bool)
    bear_fvg = np.zeros(n, dtype=bool)
    fvg_prox = np.full(n, np.nan, dtype=np.float64)
    fvg_dist = np.full(n, np.nan, dtype=np.float64)
    fvg_size_atr = np.full(n, 0.0, dtype=np.float64)

    for t in range(2, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if l[t] > h[t - 2] and c[t - 1] > o[t - 1]:
            gap = l[t] - h[t - 2]
            bull_fvg[t] = True
            fvg_prox[t] = l[t]
            fvg_dist[t] = h[t - 2]
            fvg_size_atr[t] = gap / a
        elif h[t] < l[t - 2] and c[t - 1] < o[t - 1]:
            gap = l[t - 2] - h[t]
            bear_fvg[t] = True
            fvg_prox[t] = h[t]
            fvg_dist[t] = l[t - 2]
            fvg_size_atr[t] = gap / a

    return pd.DataFrame(
        {
            "bull_sweep": bull_sweep,
            "bear_sweep": bear_sweep,
            "sweep_extreme": sweep_extreme,
            "sweep_pool": sweep_pool,
            "bull_fvg": bull_fvg,
            "bear_fvg": bear_fvg,
            "fvg_prox": fvg_prox,
            "fvg_dist": fvg_dist,
            "fvg_size_atr": fvg_size_atr,
            "asian_hi": liq["asian_hi"],
            "asian_lo": liq["asian_lo"],
            "pdh": liq["pdh"],
            "pdl": liq["pdl"],
        },
        index=df.index,
    )


def generate_ict_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Standalone ICT strategy: Killzone Sweep -> Immediate Reclaim OR Causal FVG Retest."""
    n = len(df)
    sig = empty_signal_frame(n)

    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)

    ict = detect_ict_liquidity_sweeps(
        df,
        math_df,
        sweep_min_atr=float(cfg.get("sweep_min_atr", 0.12)),
        use_swings=bool(cfg.get("use_swings", True)),
        swing_lr=int(cfg.get("swing_lr", 4)),
    )

    entry_style = str(cfg.get("entry_style", "sweep_fvg_retest"))  # sweep_fvg_retest | sweep_reclaim_close
    session_mode = str(cfg.get("session_mode", "killzones"))
    fvg_min_atr = float(cfg.get("fvg_min_atr", 0.25))
    mss_window = int(cfg.get("mss_window", 4))
    fvg_ttl = int(cfg.get("fvg_ttl", 8))
    ce_entry = bool(cfg.get("fvg_ce_50", False))
    rr = float(cfg.get("rr", 2.5))
    sl_buf_atr = float(cfg.get("sl_buf_atr", 0.20))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.35))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 64))

    bull_sw = ict["bull_sweep"].to_numpy()
    bear_sw = ict["bear_sweep"].to_numpy()
    sw_ext = ict["sweep_extreme"].to_numpy()
    sw_pool = ict["sweep_pool"].to_numpy()
    b_fvg = ict["bull_fvg"].to_numpy()
    s_fvg = ict["bear_fvg"].to_numpy()
    f_prox = ict["fvg_prox"].to_numpy()
    f_dist = ict["fvg_dist"].to_numpy()
    f_sz = ict["fvg_size_atr"].to_numpy()

    last_bull_sw_t = -999
    last_bull_sw_low = np.nan
    last_bull_pool = ""
    last_bear_sw_t = -999
    last_bear_sw_hi = np.nan
    last_bear_pool = ""

    warmup = 60
    for t in range(warmup, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        hr = int(hours[t])
        in_sess = _session_allowed(hr, session_mode)

        if bull_sw[t] and in_sess:
            last_bull_sw_t = t
            last_bull_sw_low = sw_ext[t]
            last_bull_pool = str(sw_pool[t])
            if entry_style == "sweep_reclaim_close":
                sl_px = last_bull_sw_low - sl_buf_atr * a
                sl_dist = c[t] - sl_px
                if spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = 1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] + rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if last_bull_pool in ("ASIAN_L", "PDL") else 1
                    sig.at[t, "setup_tag"] = f"ICT_RECLAIM_{last_bull_pool}"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold

        if bear_sw[t] and in_sess:
            last_bear_sw_t = t
            last_bear_sw_hi = sw_ext[t]
            last_bear_pool = str(sw_pool[t])
            if entry_style == "sweep_reclaim_close":
                sl_px = last_bear_sw_hi + sl_buf_atr * a
                sl_dist = sl_px - c[t]
                if spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = -1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] - rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if last_bear_pool in ("ASIAN_H", "PDH") else 1
                    sig.at[t, "setup_tag"] = f"ICT_RECLAIM_{last_bear_pool}"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold

        if entry_style == "sweep_fvg_retest":
            if b_fvg[t] and f_sz[t] >= fvg_min_atr and (0 <= t - last_bull_sw_t <= mss_window) and in_sess:
                lim = 0.5 * (f_prox[t] + f_dist[t]) if ce_entry else f_prox[t]
                sl_px = last_bull_sw_low - sl_buf_atr * a
                sl_dist = lim - sl_px
                if spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = 1
                    sig.at[t, "entry_mode"] = "limit"
                    sig.at[t, "entry_price"] = lim
                    sig.at[t, "ttl_bars"] = fvg_ttl
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = lim + rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if last_bull_pool in ("ASIAN_L", "PDL") else 1
                    sig.at[t, "setup_tag"] = f"ICT_FVG_{last_bull_pool}"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold
                    last_bull_sw_t = -999  # consume sweep once FVG triggers

            elif s_fvg[t] and f_sz[t] >= fvg_min_atr and (0 <= t - last_bear_sw_t <= mss_window) and in_sess:
                lim = 0.5 * (f_prox[t] + f_dist[t]) if ce_entry else f_prox[t]
                sl_px = last_bear_sw_hi + sl_buf_atr * a
                sl_dist = sl_px - lim
                if spr_atr[t] <= max_spr_atr and _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = -1
                    sig.at[t, "entry_mode"] = "limit"
                    sig.at[t, "entry_price"] = lim
                    sig.at[t, "ttl_bars"] = fvg_ttl
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = lim - rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if last_bear_pool in ("ASIAN_H", "PDH") else 1
                    sig.at[t, "setup_tag"] = f"ICT_FVG_{last_bear_pool}"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold
                    last_bear_sw_t = -999

    return sig


# ---------------------------------------------------------------------------
# Pillar C: Standalone MT5 Order-Flow Math Proxy
# ---------------------------------------------------------------------------

def generate_orderflow_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Standalone Order-Flow Math setups: Absorption Reversal, CVD Divergence, Initiative Flow."""
    n = len(df)
    sig = empty_signal_frame(n)
    of = compute_orderflow_features(df, math_df)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    vwap_z = math_df["vwap_z_40"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)

    clv = of["clv"].to_numpy()
    body_ratio = of["body_ratio"].to_numpy()
    w_lo = of["wick_low_ratio"].to_numpy()
    w_hi = of["wick_high_ratio"].to_numpy()
    vol_z = of["tick_vol_z"].to_numpy()
    cvd = of["cvd_24"].to_numpy()
    body_atr = of["body_atr"].to_numpy()

    setup_type = str(cfg.get("setup_type", "absorption_reversal"))
    session_mode = str(cfg.get("session_mode", "london_ny"))
    vol_z_min = float(cfg.get("vol_z_min", 1.2))
    vwap_ext = float(cfg.get("vwap_z_min", 1.4))
    wick_min = float(cfg.get("wick_min", 0.48))
    div_win = int(cfg.get("div_win", 24))
    rr = float(cfg.get("rr", 2.5))
    sl_buf_atr = float(cfg.get("sl_buf_atr", 0.20))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.35))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 64))

    # State for initiative_flow_pullback
    imp_dir = 0
    imp_mid = np.nan
    imp_sl = np.nan
    imp_exp = -1

    warmup = 100
    for t in range(warmup, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if spr_atr[t] > max_spr_atr or not _session_allowed(int(hours[t]), session_mode):
            if setup_type == "initiative_flow_pullback" and t > imp_exp:
                imp_dir = 0
            continue

        if setup_type == "absorption_reversal":
            # Bullish effort-vs-result absorption at lower extreme
            if (
                np.isfinite(vol_z[t]) and vol_z[t] >= vol_z_min
                and w_lo[t] >= wick_min
                and body_ratio[t] <= 0.42
                and clv[t] >= 0.15
                and ((np.isfinite(vwap_z[t]) and vwap_z[t] <= -vwap_ext) or l[t] <= np.min(l[t - 16 : t]))
            ):
                sl_px = l[t] - sl_buf_atr * a
                sl_dist = c[t] - sl_px
                if _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = 1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] + rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if vol_z[t] >= vol_z_min + 0.5 else 1
                    sig.at[t, "setup_tag"] = "OF_ABSORP"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold

            elif (
                np.isfinite(vol_z[t]) and vol_z[t] >= vol_z_min
                and w_hi[t] >= wick_min
                and body_ratio[t] <= 0.42
                and clv[t] <= -0.15
                and ((np.isfinite(vwap_z[t]) and vwap_z[t] >= vwap_ext) or h[t] >= np.max(h[t - 16 : t]))
            ):
                sl_px = h[t] + sl_buf_atr * a
                sl_dist = sl_px - c[t]
                if _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = -1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] - rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if vol_z[t] >= vol_z_min + 0.5 else 1
                    sig.at[t, "setup_tag"] = "OF_ABSORP"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold

        elif setup_type == "cvd_divergence":
            # Compare bar t extreme against prior window [t - div_win : t - 4] strictly causally
            prev_slice_l = l[t - div_win : t - 4]
            prev_slice_h = h[t - div_win : t - 4]
            i_prev_l = (t - div_win) + int(np.argmin(prev_slice_l))
            i_prev_h = (t - div_win) + int(np.argmax(prev_slice_h))

            if (
                l[t] <= l[i_prev_l] + 0.05 * a
                and c[t] > l[i_prev_l]
                and clv[t] >= 0.25
                and np.isfinite(cvd[t]) and np.isfinite(cvd[i_prev_l])
                and cvd[t] > cvd[i_prev_l]
            ):
                sl_px = min(l[t], l[i_prev_l]) - sl_buf_atr * a
                sl_dist = c[t] - sl_px
                if _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = 1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] + rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if (np.isfinite(vol_z[t]) and vol_z[t] >= 0.8) else 1
                    sig.at[t, "setup_tag"] = "OF_CVD_DIV"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold

            elif (
                h[t] >= h[i_prev_h] - 0.05 * a
                and c[t] < h[i_prev_h]
                and clv[t] <= -0.25
                and np.isfinite(cvd[t]) and np.isfinite(cvd[i_prev_h])
                and cvd[t] < cvd[i_prev_h]
            ):
                sl_px = max(h[t], h[i_prev_h]) + sl_buf_atr * a
                sl_dist = sl_px - c[t]
                if _sl_bounds_ok(sl_dist, a, cfg):
                    sig.at[t, "sig_dir"] = -1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] - rr * sl_dist
                    sig.at[t, "risk_tier"] = 2 if (np.isfinite(vol_z[t]) and vol_z[t] >= 0.8) else 1
                    sig.at[t, "setup_tag"] = "OF_CVD_DIV"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold

        elif setup_type == "initiative_flow_pullback":
            if imp_dir != 0 and t <= imp_exp:
                if imp_dir == 1 and l[t] <= imp_mid and c[t] > imp_sl and clv[t] > 0.1 and c[t] > o[t]:
                    sl_px = min(imp_sl, l[t]) - sl_buf_atr * a
                    sl_dist = c[t] - sl_px
                    if _sl_bounds_ok(sl_dist, a, cfg):
                        sig.at[t, "sig_dir"] = 1
                        sig.at[t, "entry_mode"] = "market"
                        sig.at[t, "entry_price"] = c[t]
                        sig.at[t, "ttl_bars"] = 1
                        sig.at[t, "sl_price"] = sl_px
                        sig.at[t, "tp_price"] = c[t] + rr * sl_dist
                        sig.at[t, "risk_tier"] = 2 if vol_z[t] >= 0.5 else 1
                        sig.at[t, "setup_tag"] = "OF_INIT_PB"
                        sig.at[t, "be_r"] = be_r
                        sig.at[t, "trail_start_r"] = trail_r
                        sig.at[t, "max_hold_bars"] = max_hold
                    imp_dir = 0
                elif imp_dir == -1 and h[t] >= imp_mid and c[t] < imp_sl and clv[t] < -0.1 and c[t] < o[t]:
                    sl_px = max(imp_sl, h[t]) + sl_buf_atr * a
                    sl_dist = sl_px - c[t]
                    if _sl_bounds_ok(sl_dist, a, cfg):
                        sig.at[t, "sig_dir"] = -1
                        sig.at[t, "entry_mode"] = "market"
                        sig.at[t, "entry_price"] = c[t]
                        sig.at[t, "ttl_bars"] = 1
                        sig.at[t, "sl_price"] = sl_px
                        sig.at[t, "tp_price"] = c[t] - rr * sl_dist
                        sig.at[t, "risk_tier"] = 2 if vol_z[t] >= 0.5 else 1
                        sig.at[t, "setup_tag"] = "OF_INIT_PB"
                        sig.at[t, "be_r"] = be_r
                        sig.at[t, "trail_start_r"] = trail_r
                        sig.at[t, "max_hold_bars"] = max_hold
                    imp_dir = 0
            else:
                imp_dir = 0

            # Detect new initiative institutional displacement bar
            if np.isfinite(vol_z[t]) and vol_z[t] >= vol_z_min and body_atr[t] >= 1.1:
                if clv[t] >= 0.65 and c[t] > o[t]:
                    imp_dir = 1
                    imp_mid = 0.5 * (o[t] + c[t])
                    imp_sl = l[t]
                    imp_exp = t + 6
                elif clv[t] <= -0.65 and c[t] < o[t]:
                    imp_dir = -1
                    imp_mid = 0.5 * (o[t] + c[t])
                    imp_sl = h[t]
                    imp_exp = t + 6

    return sig


# ---------------------------------------------------------------------------
# Pillar D Gate & Controlled Cross-Pillar Combinations
# ---------------------------------------------------------------------------

def apply_math_regime_gate(
    sig_df: pd.DataFrame,
    math_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Apply strictly causal Quant Math regime & microstructure gates to a SignalFrame."""
    out = sig_df.copy()
    sdir = out["sig_dir"].to_numpy()
    active_idx = np.where(sdir != 0)[0]
    if len(active_idx) == 0:
        return out

    vr = math_df["vr4_128"].to_numpy(dtype=np.float64)
    hurst = math_df["rs_hurst_proxy"].to_numpy(dtype=np.float64)
    vwap_z = math_df["vwap_z_40"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    h1_dir = math_df["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in math_df else np.zeros(len(math_df))
    d1_dir = math_df["d1_ema50_dir"].to_numpy(dtype=np.float64) if "d1_ema50_dir" in math_df else np.zeros(len(math_df))

    max_spr_atr = float(cfg.get("math_max_spread_atr", 0.30))
    vr_max = cfg.get("math_vr_max", None)
    vr_min = cfg.get("math_vr_min", None)
    hurst_min = cfg.get("math_hurst_min", None)
    min_abs_vwap_z = cfg.get("math_min_abs_vwap_z", None)
    align_h1 = bool(cfg.get("math_align_h1", False))
    align_d1 = bool(cfg.get("math_align_d1", False))

    for t in active_idx:
        d = int(sdir[t])
        keep = True
        if np.isfinite(spr_atr[t]) and spr_atr[t] > max_spr_atr:
            keep = False
        if vr_max is not None and np.isfinite(vr[t]) and vr[t] > float(vr_max):
            keep = False
        if vr_min is not None and np.isfinite(vr[t]) and vr[t] < float(vr_min):
            keep = False
        if hurst_min is not None and np.isfinite(hurst[t]) and hurst[t] < float(hurst_min):
            keep = False
        if min_abs_vwap_z is not None:
            # Counter-trend MR setup wants price displaced away from VWAP in entry's opposite direction
            if not np.isfinite(vwap_z[t]) or (-d * vwap_z[t]) < float(min_abs_vwap_z):
                keep = False
        if align_h1 and h1_dir[t] != 0 and h1_dir[t] != d:
            keep = False
        if align_d1 and d1_dir[t] != 0 and d1_dir[t] != d:
            keep = False

        if not keep:
            out.at[t, "sig_dir"] = 0
            out.at[t, "entry_mode"] = ""
            out.at[t, "setup_tag"] = ""

    return out


def _safe_nanmax(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.max(valid)) if len(valid) > 0 else float("nan")


def combine_ict_orderflow_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    ict_sig: pd.DataFrame,
    of_features: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Require ICT Sweep/FVG setup to carry causal Order-Flow Delta/Absorption confirmation.

    Only signals that also align with Order Flow qualify as Tier 2 (A+ = 3.0% risk),
    or non-confirmed signals are filtered out completely if require_of=True.
    """
    out = ict_sig.copy()
    sdir = out["sig_dir"].to_numpy()
    clv = of_features["clv"].to_numpy()
    vol_z = of_features["tick_vol_z"].to_numpy()
    delta_z = of_features["delta_z"].to_numpy()
    w_lo = of_features["wick_low_ratio"].to_numpy()
    w_hi = of_features["wick_high_ratio"].to_numpy()

    require_of = bool(cfg.get("require_of", True))
    vol_z_min = float(cfg.get("of_vol_z_min", 0.5))
    clv_min = float(cfg.get("of_clv_min", 0.15))

    for t in np.where(sdir != 0)[0]:
        d = int(sdir[t])
        # Recent 3-bar window for sweep bar absorption/delta shift
        w_start = max(0, t - 2)
        vz_max = _safe_nanmax(vol_z[w_start : t + 1])
        if d == 1:
            of_ok = (
                (clv[t] >= clv_min or _safe_nanmax(w_lo[w_start : t + 1]) >= 0.42)
                and ((np.isfinite(vz_max) and vz_max >= vol_z_min) or (np.isfinite(delta_z[t]) and delta_z[t] >= 0.3))
            )
        else:
            of_ok = (
                (clv[t] <= -clv_min or _safe_nanmax(w_hi[w_start : t + 1]) >= 0.42)
                and ((np.isfinite(vz_max) and vz_max >= vol_z_min) or (np.isfinite(delta_z[t]) and delta_z[t] <= -0.3))
            )

        if not of_ok:
            if require_of:
                out.at[t, "sig_dir"] = 0
                out.at[t, "setup_tag"] = ""
            else:
                out.at[t, "risk_tier"] = 1
        else:
            out.at[t, "risk_tier"] = 2
            out.at[t, "setup_tag"] = str(out.at[t, "setup_tag"]) + "+OF"

    return out
