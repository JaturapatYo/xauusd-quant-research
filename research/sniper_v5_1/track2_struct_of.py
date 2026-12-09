"""Sniper v5.1 Track 2: Structural Pullback (pb_ema20 + OrderFlow + SMC BOS) & Regime-Gated MR.

Solves Round 8's structural failures on XM GOLD:
  1. Safer 1.0%-1.5% risk (2.0% A+ / 1.0% B) with causal ATR-clamped Sniper SL (500-1,200 pts).
  2. Round 7's M15 pb_ema20 London-NY (08:00-18:00) + D1 EMA50 pullback combined with
     causal Order-Flow (Delta/Absorption/Initiative) and/or causal SMC BOS alignment.
  3. Regime-Gated M15/M5 CVD Divergence / Absorption strictly gated to non-trending regimes
     (vr4_128 < 1.0, |vwap_z_40| >= 1.6, SL >= 500 pts, 1.0% risk).

Strict Protocol:
  - 16 pre-registered trials evaluated on Design (<=2025-02-28) + Val (2025-03-08..2025-12-31)
    FIRST with holdout_unlocked=False.
  - Freeze Top 2 candidates strictly from Design+Val BEFORE unlocking Blind 2026 Holdout ONCE.
  - Honest DSR(N_combined=48), Bootstrap p, Parameter Plateau (+-20%), and all 6 Cost/Acct combos.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    compute_orderflow_features,
    compute_quant_math_layer,
    detect_causal_swings,
    empty_signal_frame,
)
from research.sniper_v5.data_loader import load_dataset, merge_htf_causal

OUT_PATH = ROOT / "data" / "multi_asset" / "sniper_v5_1_track2_struct_of.json"
N_TRACK_TRIALS = 16
N_COMBINED_DSR = 48


# ---------------------------------------------------------------------------
# Causal Primitives (Track 2 New Primitives — All Prefix-Invariant)
# ---------------------------------------------------------------------------

def compute_causal_sl_dist(
    atr_arr: np.ndarray,
    atr_mult: float,
    min_sl_dollars: float = 5.0,
    max_sl_dollars: float = 12.0,
) -> np.ndarray:
    """Compute strictly causal ATR-clamped Sniper SL distance in price dollars ($5-$12 = 500-1,200 pts)."""
    arr = np.asarray(atr_arr, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = np.clip(arr[valid] * float(atr_mult), float(min_sl_dollars), float(max_sl_dollars))
    return out


def compute_causal_smc_state(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    left: int = 3,
    right: int = 3,
    disp_atr: float = 0.0,
) -> pd.DataFrame:
    """Compute strictly causal SMC BOS/CHoCH structural state at every bar t.

    Uses detect_causal_swings (pivot p confirmed only at t = p + right) so row t
    never reads any bar > t.
    """
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)

    swings = detect_causal_swings(h, l, left=left, right=right)
    last_sh = swings["last_sh"]
    last_sl = swings["last_sl"]

    smc_bias = np.zeros(n, dtype=np.int8)
    bos_age = np.full(n, 9999, dtype=np.int32)
    bos_level = np.full(n, np.nan, dtype=np.float64)
    is_choch = np.zeros(n, dtype=bool)

    cur_bias = 0
    last_bos_bar = -9999
    cur_bos_lvl = np.nan
    last_broken_sh = np.nan
    last_broken_sl = np.nan

    for t in range(1, n):
        a = atr[t]
        sh = last_sh[t]
        sl = last_sl[t]
        choch_now = False

        bull_disp_ok = True if disp_atr <= 0.0 else (np.isfinite(a) and a > 0 and (c[t] - o[t]) >= disp_atr * a)
        bear_disp_ok = True if disp_atr <= 0.0 else (np.isfinite(a) and a > 0 and (o[t] - c[t]) >= disp_atr * a)

        bull_break = (
            np.isfinite(sh)
            and (not np.isfinite(last_broken_sh) or sh != last_broken_sh)
            and c[t] > sh
            and c[t - 1] <= sh
            and bull_disp_ok
        )
        bear_break = (
            np.isfinite(sl)
            and (not np.isfinite(last_broken_sl) or sl != last_broken_sl)
            and c[t] < sl
            and c[t - 1] >= sl
            and bear_disp_ok
        )

        if bull_break:
            choch_now = cur_bias == -1
            cur_bias = 1
            last_broken_sh = sh
            last_bos_bar = t
            cur_bos_lvl = sh
        elif bear_break:
            choch_now = cur_bias == 1
            cur_bias = -1
            last_broken_sl = sl
            last_bos_bar = t
            cur_bos_lvl = sl

        smc_bias[t] = cur_bias
        bos_age[t] = t - last_bos_bar if last_bos_bar >= 0 else 9999
        bos_level[t] = cur_bos_lvl
        is_choch[t] = choch_now

    return pd.DataFrame(
        {
            "smc_bias": smc_bias,
            "bos_age": bos_age,
            "bos_level": bos_level,
            "is_choch": is_choch,
            "last_sh": last_sh,
            "last_sl": last_sl,
        },
        index=df.index,
    )


def _session_ok(hour: int, mode: str) -> bool:
    if mode == "london_ny_r7":
        return 8 <= hour < 18
    if mode == "london_ny":
        return 8 <= hour < 19
    if mode == "no_rollover":
        return 2 <= hour < 22
    if mode == "all":
        return True
    return 8 <= hour < 18


def generate_pb_ema20_of_smc_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    of_df: pd.DataFrame,
    smc_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Causal Round-7 M15 pb_ema20 + D1 EMA50 pullback enhanced with Order-Flow & SMC BOS.

    Strictly causal: decisions at bar t close depend ONLY on bars 0..t.
    """
    n = len(df)
    sig = empty_signal_frame(n)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    atr = math_df["atr"].to_numpy(dtype=np.float64)
    ema20 = math_df["ema20"].to_numpy(dtype=np.float64)
    ema50 = math_df["ema50"].to_numpy(dtype=np.float64)
    dp48 = math_df["dealing_pos_48"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    d1_dir = math_df["d1_ema50_dir"].to_numpy(dtype=np.float64) if "d1_ema50_dir" in math_df else np.zeros(n)
    h1_dir = math_df["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in math_df else np.zeros(n)

    clv = of_df["clv"].to_numpy(dtype=np.float64)
    delta_z = of_df["delta_z"].to_numpy(dtype=np.float64)
    vol_z = of_df["tick_vol_z"].to_numpy(dtype=np.float64)
    w_lo = of_df["wick_low_ratio"].to_numpy(dtype=np.float64)
    w_hi = of_df["wick_high_ratio"].to_numpy(dtype=np.float64)
    cvd24 = of_df["cvd_24"].to_numpy(dtype=np.float64)
    body_atr = of_df["body_atr"].to_numpy(dtype=np.float64)

    smc_bias = smc_df["smc_bias"].to_numpy(dtype=np.int8)
    bos_age = smc_df["bos_age"].to_numpy(dtype=np.int32)

    sl_mult = float(cfg.get("sl_atr_mult", 1.8))
    min_sl = float(cfg.get("min_sl_dollars", 5.0))
    max_sl = float(cfg.get("max_sl_dollars", 12.0))
    sl_dists = compute_causal_sl_dist(atr, sl_mult, min_sl, max_sl)

    session_mode = str(cfg.get("session_mode", "london_ny_r7"))
    use_d1 = bool(cfg.get("use_d1_ema50", True))
    use_h1 = bool(cfg.get("use_h1_ema50", False))
    use_ema_align = bool(cfg.get("use_m15_ema_align", True))
    pb_tol_atr = float(cfg.get("pb_tol_atr", 0.0))

    of_mode = str(cfg.get("of_mode", "none"))        # none | delta | initiative
    smc_mode = str(cfg.get("smc_mode", "none"))      # none | bos
    tier_mode = str(cfg.get("tier_mode", "uniform")) # uniform | of_smc_aplus

    clv_min = float(cfg.get("clv_min", 0.25))
    delta_z_min = float(cfg.get("delta_z_min", 0.25))
    wick_min = float(cfg.get("wick_min", 0.35))
    vol_z_min = float(cfg.get("vol_z_min", 0.40))
    init_lookback = int(cfg.get("init_lookback", 8))

    max_bos_age = int(cfg.get("max_bos_age", 32))
    max_dp = float(cfg.get("max_dp", 0.78))

    rr = float(cfg.get("rr", 2.5))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 96))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.35))
    cooldown_bars = int(cfg.get("cooldown_bars", 4))

    last_sig_t = -9999
    warmup = 100

    for t in range(warmup, n):
        if (t - last_sig_t) < cooldown_bars:
            continue
        a = atr[t]
        sld = sl_dists[t]
        if not np.isfinite(a) or a <= 0.0 or not np.isfinite(sld):
            continue
        if not np.isfinite(ema20[t]) or not np.isfinite(ema50[t]):
            continue
        if np.isfinite(spr_atr[t]) and spr_atr[t] > max_spr_atr:
            continue
        if not _session_ok(int(hours[t]), session_mode):
            continue

        # Determine directional pb_ema20 setup
        d = 0
        if l[t] <= ema20[t] + pb_tol_atr * a and c[t] > ema20[t] and c[t] > o[t]:
            if (not use_ema_align or ema20[t] > ema50[t]) and (not use_d1 or d1_dir[t] == 1) and (not use_h1 or h1_dir[t] == 1):
                d = 1
        elif h[t] >= ema20[t] - pb_tol_atr * a and c[t] < ema20[t] and c[t] < o[t]:
            if (not use_ema_align or ema20[t] < ema50[t]) and (not use_d1 or d1_dir[t] == -1) and (not use_h1 or h1_dir[t] == -1):
                d = -1

        if d == 0:
            continue

        # Order-Flow confirmation check (causal at bar t)
        if d == 1:
            of_delta_ok = (
                np.isfinite(clv[t]) and clv[t] >= clv_min
                and (
                    (np.isfinite(delta_z[t]) and delta_z[t] >= delta_z_min)
                    or (w_lo[t] >= wick_min and np.isfinite(vol_z[t]) and vol_z[t] >= vol_z_min)
                )
            )
            w0 = max(0, t - init_lookback)
            has_init = bool(
                np.any(
                    (vol_z[w0 : t + 1] >= vol_z_min)
                    & (body_atr[w0 : t + 1] >= 0.8)
                    & (clv[w0 : t + 1] >= 0.50)
                )
            )
            cvd_rising = np.isfinite(cvd24[t]) and np.isfinite(cvd24[t - 4]) and (cvd24[t] > cvd24[t - 4])
            of_init_ok = np.isfinite(clv[t]) and clv[t] >= clv_min and (has_init or cvd_rising)
            smc_ok = (
                int(smc_bias[t]) == 1
                and int(bos_age[t]) <= max_bos_age
                and (not np.isfinite(dp48[t]) or dp48[t] <= max_dp)
            )
        else:
            of_delta_ok = (
                np.isfinite(clv[t]) and clv[t] <= -clv_min
                and (
                    (np.isfinite(delta_z[t]) and delta_z[t] <= -delta_z_min)
                    or (w_hi[t] >= wick_min and np.isfinite(vol_z[t]) and vol_z[t] >= vol_z_min)
                )
            )
            w0 = max(0, t - init_lookback)
            has_init = bool(
                np.any(
                    (vol_z[w0 : t + 1] >= vol_z_min)
                    & (body_atr[w0 : t + 1] >= 0.8)
                    & (clv[w0 : t + 1] <= -0.50)
                )
            )
            cvd_falling = np.isfinite(cvd24[t]) and np.isfinite(cvd24[t - 4]) and (cvd24[t] < cvd24[t - 4])
            of_init_ok = np.isfinite(clv[t]) and clv[t] <= -clv_min and (has_init or cvd_falling)
            smc_ok = (
                int(smc_bias[t]) == -1
                and int(bos_age[t]) <= max_bos_age
                and (not np.isfinite(dp48[t]) or dp48[t] >= (1.0 - max_dp))
            )

        if of_mode == "delta" and not of_delta_ok:
            continue
        if of_mode == "initiative" and not of_init_ok:
            continue
        if smc_mode == "bos" and not smc_ok:
            continue

        # Risk tier assignment
        if tier_mode == "of_smc_aplus":
            aplus = bool(of_delta_ok and smc_ok and (h1_dir[t] == d or h1_dir[t] == 0))
            tier = 2 if aplus else 1
        elif tier_mode == "bos_fresh_aplus":
            aplus = bool(smc_ok and int(bos_age[t]) <= 16 and np.isfinite(vol_z[t]) and vol_z[t] >= 0.5)
            tier = 2 if aplus else 1
        else:
            tier = 1

        sl_px = c[t] - d * sld
        tp_px = c[t] + d * rr * sld

        sig.at[t, "sig_dir"] = d
        sig.at[t, "entry_mode"] = "market"
        sig.at[t, "entry_price"] = c[t]
        sig.at[t, "ttl_bars"] = 1
        sig.at[t, "sl_price"] = sl_px
        sig.at[t, "tp_price"] = tp_px
        sig.at[t, "risk_tier"] = tier
        sig.at[t, "setup_tag"] = f"PB_EMA20_{of_mode}_{smc_mode}".upper()
        sig.at[t, "be_r"] = be_r
        sig.at[t, "trail_start_r"] = trail_r
        sig.at[t, "max_hold_bars"] = max_hold
        last_sig_t = t

    return sig


def generate_regime_gated_of_mr(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    of_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Regime-Gated M15/M5 CVD Divergence & Absorption Mean-Reversion Signal Generator.

    Strictly gated to non-trending regimes:
      - vr4_128 < vr_max (strictly < 1.0)
      - |vwap_z_40| >= vwap_z_min (1.6) in the reversal direction (-d * vwap_z_40 >= 1.6)
      - ATR-clamped Sniper SL in [5.0, 12.0] ($500-1,200 pts)
      - Cooldown between signals to avoid consecutive-bar clustering.
    """
    n = len(df)
    sig = empty_signal_frame(n)

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    atr = math_df["atr"].to_numpy(dtype=np.float64)
    vr = math_df["vr4_128"].to_numpy(dtype=np.float64)
    vwap_z = math_df["vwap_z_40"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)

    clv = of_df["clv"].to_numpy(dtype=np.float64)
    br = of_df["body_ratio"].to_numpy(dtype=np.float64)
    w_lo = of_df["wick_low_ratio"].to_numpy(dtype=np.float64)
    w_hi = of_df["wick_high_ratio"].to_numpy(dtype=np.float64)
    vol_z = of_df["tick_vol_z"].to_numpy(dtype=np.float64)
    cvd = of_df["cvd_24"].to_numpy(dtype=np.float64)

    mr_mode = str(cfg.get("mr_mode", "both"))  # cvd_div | absorption | both
    session_mode = str(cfg.get("session_mode", "london_ny"))
    vr_max = float(cfg.get("vr_max", 1.0))
    vwap_z_min = float(cfg.get("vwap_z_min", 1.6))
    div_win = int(cfg.get("div_win", 24))
    vol_z_min = float(cfg.get("vol_z_min", 1.0))
    wick_min = float(cfg.get("wick_min", 0.42))
    sl_mult = float(cfg.get("sl_atr_mult", 1.8))
    min_sl = float(cfg.get("min_sl_dollars", 5.0))
    max_sl = float(cfg.get("max_sl_dollars", 12.0))
    sl_dists = compute_causal_sl_dist(atr, sl_mult, min_sl, max_sl)

    rr = float(cfg.get("rr", 2.0))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 64))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.35))
    cooldown_bars = int(cfg.get("cooldown_bars", 4))

    last_sig_t = -9999
    warmup = max(100, div_win + 10)

    for t in range(warmup, n):
        if (t - last_sig_t) < cooldown_bars:
            continue
        a = atr[t]
        sld = sl_dists[t]
        if not np.isfinite(a) or a <= 0.0 or not np.isfinite(sld):
            continue
        if np.isfinite(spr_atr[t]) and spr_atr[t] > max_spr_atr:
            continue
        if not _session_ok(int(hours[t]), session_mode):
            continue
        if not np.isfinite(vr[t]) or vr[t] >= vr_max:
            continue
        if not np.isfinite(vwap_z[t]):
            continue

        d = 0
        tag = ""
        if vwap_z[t] <= -vwap_z_min:
            # Bullish MR checks
            is_div = False
            is_abs = False
            if mr_mode in ("cvd_div", "both"):
                pl = l[t - div_win : t - 4]
                ip = (t - div_win) + int(np.argmin(pl))
                if (
                    l[t] <= l[ip] + 0.05 * a
                    and c[t] > l[ip]
                    and clv[t] >= 0.25
                    and np.isfinite(cvd[t])
                    and np.isfinite(cvd[ip])
                    and cvd[t] > cvd[ip]
                ):
                    is_div = True
            if mr_mode in ("absorption", "both"):
                if (
                    np.isfinite(vol_z[t])
                    and vol_z[t] >= vol_z_min
                    and w_lo[t] >= wick_min
                    and br[t] <= 0.45
                    and clv[t] >= 0.15
                ):
                    is_abs = True
            if is_div or is_abs:
                d = 1
                tag = "RG_MR_DIV+ABS" if (is_div and is_abs) else ("RG_MR_CVDDIV" if is_div else "RG_MR_ABS")

        elif vwap_z[t] >= vwap_z_min:
            # Bearish MR checks
            is_div = False
            is_abs = False
            if mr_mode in ("cvd_div", "both"):
                ph = h[t - div_win : t - 4]
                ip = (t - div_win) + int(np.argmax(ph))
                if (
                    h[t] >= h[ip] - 0.05 * a
                    and c[t] < h[ip]
                    and clv[t] <= -0.25
                    and np.isfinite(cvd[t])
                    and np.isfinite(cvd[ip])
                    and cvd[t] < cvd[ip]
                ):
                    is_div = True
            if mr_mode in ("absorption", "both"):
                if (
                    np.isfinite(vol_z[t])
                    and vol_z[t] >= vol_z_min
                    and w_hi[t] >= wick_min
                    and br[t] <= 0.45
                    and clv[t] <= -0.15
                ):
                    is_abs = True
            if is_div or is_abs:
                d = -1
                tag = "RG_MR_DIV+ABS" if (is_div and is_abs) else ("RG_MR_CVDDIV" if is_div else "RG_MR_ABS")

        if d == 0:
            continue

        sig.at[t, "sig_dir"] = d
        sig.at[t, "entry_mode"] = "market"
        sig.at[t, "entry_price"] = c[t]
        sig.at[t, "ttl_bars"] = 1
        sig.at[t, "sl_price"] = c[t] - d * sld
        sig.at[t, "tp_price"] = c[t] + d * rr * sld
        sig.at[t, "risk_tier"] = 1
        sig.at[t, "setup_tag"] = tag
        sig.at[t, "be_r"] = be_r
        sig.at[t, "trail_start_r"] = trail_r
        sig.at[t, "max_hold_bars"] = max_hold
        last_sig_t = t

    return sig


# ---------------------------------------------------------------------------
# Prefix-Invariance Self-Check for New Primitives
# ---------------------------------------------------------------------------

def run_prefix_invariance_self_check() -> Dict[str, Any]:
    """Verify exact prefix invariance of all Track 2 primitives on synthetic OHLCV bars."""
    rng = np.random.default_rng(2026)
    n = 360
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.0014, size=n)
    close = 2400.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 2400.0
    high = np.maximum(open_, close) + rng.uniform(0.5, 3.5, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.5, 3.5, size=n)
    df_full = pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(300, 2000, size=n),
            "spread": rng.integers(15, 45, size=n),
        }
    )
    h1 = df_full.iloc[::4].copy().reset_index(drop=True)
    h1["time"] = pd.date_range("2024-06-03 00:00:00", periods=len(h1), freq="1h")
    df_full = merge_htf_causal(df_full, h1, "M15", "H1", "h1")
    df_full = merge_htf_causal(df_full, h1, "M15", "H1", "d1")

    m_full = compute_quant_math_layer(df_full)
    of_full = compute_orderflow_features(df_full, m_full)
    smc_full = compute_causal_smc_state(df_full, m_full, left=3, right=3)
    sl_full = compute_causal_sl_dist(m_full["atr"].to_numpy(), 1.8, 5.0, 12.0)

    pb_cfg = {
        "session_mode": "all",
        "use_d1_ema50": False,
        "use_m15_ema_align": False,
        "of_mode": "delta",
        "smc_mode": "bos",
        "tier_mode": "of_smc_aplus",
        "clv_min": 0.1,
        "delta_z_min": 0.0,
        "cooldown_bars": 2,
    }
    mr_cfg = {
        "mr_mode": "both",
        "session_mode": "all",
        "vr_max": 1.2,
        "vwap_z_min": 1.0,
        "vol_z_min": 0.5,
        "wick_min": 0.3,
        "cooldown_bars": 2,
    }
    sig_pb_full = generate_pb_ema20_of_smc_signals(df_full, m_full, of_full, smc_full, pb_cfg)
    sig_mr_full = generate_regime_gated_of_mr(df_full, m_full, of_full, mr_cfg)

    checked_cutoffs = [160, 220, 290, 359]
    max_abs_diff = 0.0
    for k in checked_cutoffs:
        sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
        m_sub = compute_quant_math_layer(sub)
        of_sub = compute_orderflow_features(sub, m_sub)
        smc_sub = compute_causal_smc_state(sub, m_sub, left=3, right=3)
        sl_sub = compute_causal_sl_dist(m_sub["atr"].to_numpy(), 1.8, 5.0, 12.0)

        for col in ("smc_bias", "bos_age"):
            assert int(smc_sub.loc[k, col]) == int(smc_full.loc[k, col]), f"SMC {col} leak at k={k}"
        if np.isfinite(sl_full[k]) or np.isfinite(sl_sub[k]):
            diff = abs(float(sl_sub[k]) - float(sl_full[k]))
            max_abs_diff = max(max_abs_diff, diff)
            assert diff < 1e-12, f"SL dist leak at k={k}"

        sig_pb_sub = generate_pb_ema20_of_smc_signals(sub, m_sub, of_sub, smc_sub, pb_cfg)
        sig_mr_sub = generate_regime_gated_of_mr(sub, m_sub, of_sub, mr_cfg)
        for name, sf, ss in (("PB", sig_pb_full, sig_pb_sub), ("MR", sig_mr_full, sig_mr_sub)):
            for col in ("sig_dir", "sl_price", "tp_price", "risk_tier"):
                a, b = ss.loc[k, col], sf.loc[k, col]
                if isinstance(a, (float, np.floating)) and np.isnan(a) and np.isnan(b):
                    continue
                assert abs(float(a) - float(b)) < 1e-12, f"{name}.{col} leak at k={k}: {a} vs {b}"

    return {
        "passed": True,
        "cutoffs_checked": checked_cutoffs,
        "max_abs_diff": float(max_abs_diff),
    }


# ---------------------------------------------------------------------------
# Pre-Registered 16-Trial Suite Definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrialSpec:
    id: str
    tf: str
    family: str
    kind: str  # "pb" | "mr"
    cfg: Dict[str, Any]
    risk_cfg: Dict[str, Any]


def get_preregistered_trials() -> List[TrialSpec]:
    """Exactly 16 pre-registered trials covering Risk/SL, pb_ema20+OF/SMC, and Regime-Gated MR."""
    return [
        # --- Group 1: Round 7 pb_ema20 + D1 EMA50 Baseline with Safer Risk & ATR-Clamped SL [500-1200 pts] ---
        TrialSpec(
            "T01_PB_BASE_R10", "M15", "PB_Base", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "none", "smc_mode": "none", "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
             "rr": 2.0, "max_hold_bars": 96, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.010, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T02_PB_BASE_R15_TP25", "M15", "PB_Base", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "none", "smc_mode": "none", "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
             "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.015, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T03_PB_BASE_R125_TP30", "M15", "PB_Base", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "none", "smc_mode": "none", "sl_atr_mult": 2.0, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
             "rr": 3.0, "be_r": 1.5, "max_hold_bars": 192, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.0125, "max_open_risk_pct": 0.030},
        ),

        # --- Group 2: pb_ema20 + D1 EMA50 + Order-Flow & Causal SMC BOS (9 trials) ---
        TrialSpec(
            "T04_PB_OF_DELTA_R15", "M15", "PB_OF", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "delta", "smc_mode": "none", "clv_min": 0.30, "delta_z_min": 0.35, "wick_min": 0.38, "vol_z_min": 0.40,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.015, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T05_PB_OF_INIT_R15", "M15", "PB_OF", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "initiative", "smc_mode": "none", "clv_min": 0.25, "vol_z_min": 0.60, "init_lookback": 8,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.015, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T06_PB_SMC_BOS_R15", "M15", "PB_SMC", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "none", "smc_mode": "bos", "max_bos_age": 32, "max_dp": 0.78,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.015, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T07_PB_SMC_H1_R15", "M15", "PB_SMC", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_h1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "none", "smc_mode": "bos", "max_bos_age": 24, "max_dp": 0.75,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.015, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T08_PB_OF_SMC_TIER", "M15", "PB_OF_SMC", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "none", "smc_mode": "bos", "tier_mode": "of_smc_aplus", "max_bos_age": 32, "max_dp": 0.78,
             "clv_min": 0.25, "delta_z_min": 0.25, "wick_min": 0.35, "vol_z_min": 0.40,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"base_risk_aplus": 0.020, "base_risk_b": 0.010, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T09_PB_OF_SMC_STR25", "M15", "PB_OF_SMC", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "delta", "smc_mode": "bos", "max_bos_age": 32, "max_dp": 0.78,
             "clv_min": 0.25, "delta_z_min": 0.25, "wick_min": 0.35, "vol_z_min": 0.40,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.015, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T10_PB_OF_SMC_STR30", "M15", "PB_OF_SMC", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "delta", "smc_mode": "bos", "max_bos_age": 32, "max_dp": 0.78,
             "clv_min": 0.25, "delta_z_min": 0.25, "wick_min": 0.35, "vol_z_min": 0.40,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 3.0, "be_r": 1.5, "trail_start_r": 2.2, "max_hold_bars": 192, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.0125, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T11_PB_OF_SMC_H1_TR", "M15", "PB_OF_SMC", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": True, "use_h1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "delta", "smc_mode": "bos", "tier_mode": "bos_fresh_aplus", "max_bos_age": 32, "max_dp": 0.75,
             "clv_min": 0.25, "delta_z_min": 0.25, "wick_min": 0.35, "vol_z_min": 0.40, "max_spread_atr": 0.28,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"base_risk_aplus": 0.020, "base_risk_b": 0.010, "max_open_risk_pct": 0.030},
        ),
        TrialSpec(
            "T12_PB_H1_OF_SMC_NOD1", "M15", "PB_OF_SMC", "pb",
            {"session_mode": "london_ny_r7", "use_d1_ema50": False, "use_h1_ema50": True, "use_m15_ema_align": True,
             "of_mode": "delta", "smc_mode": "bos", "max_bos_age": 24, "max_dp": 0.75,
             "clv_min": 0.25, "delta_z_min": 0.25, "wick_min": 0.35, "vol_z_min": 0.40,
             "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0, "rr": 2.5, "be_r": 1.5, "max_hold_bars": 128, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.0125, "max_open_risk_pct": 0.030},
        ),

        # --- Group 3: Regime-Gated M15/M5 CVD Divergence / Absorption MR (4 trials, vr<1.0, |vwap_z|>=1.6, SL>=500, 1.0% risk) ---
        TrialSpec(
            "T13_M15_MR_CVDDIV_ABS", "M15", "RegimeMR", "mr",
            {"mr_mode": "both", "session_mode": "london_ny", "vr_max": 1.0, "vwap_z_min": 1.6,
             "div_win": 24, "vol_z_min": 1.0, "wick_min": 0.42, "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
             "rr": 2.0, "max_hold_bars": 48, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.010, "max_open_risk_pct": 0.020},
        ),
        TrialSpec(
            "T14_M15_MR_ABS_25R", "M15", "RegimeMR", "mr",
            {"mr_mode": "absorption", "session_mode": "no_rollover", "vr_max": 0.95, "vwap_z_min": 1.6,
             "vol_z_min": 1.0, "wick_min": 0.42, "sl_atr_mult": 1.8, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
             "rr": 2.5, "be_r": 1.2, "max_hold_bars": 64, "cooldown_bars": 4},
            {"uniform_risk_pct": 0.010, "max_open_risk_pct": 0.020},
        ),
        TrialSpec(
            "T15_M5_MR_CVDDIV_R10", "M5", "RegimeMR", "mr",
            {"mr_mode": "cvd_div", "session_mode": "london_ny", "vr_max": 1.0, "vwap_z_min": 1.6,
             "div_win": 36, "sl_atr_mult": 3.0, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
             "rr": 2.0, "max_hold_bars": 72, "cooldown_bars": 12},
            {"uniform_risk_pct": 0.010, "max_open_risk_pct": 0.020},
        ),
        TrialSpec(
            "T16_M5_MR_BOTH_R10", "M5", "RegimeMR", "mr",
            {"mr_mode": "both", "session_mode": "london_ny", "vr_max": 1.0, "vwap_z_min": 1.6,
             "div_win": 36, "vol_z_min": 1.1, "wick_min": 0.44, "sl_atr_mult": 3.0, "min_sl_dollars": 5.0, "max_sl_dollars": 12.0,
             "rr": 2.5, "be_r": 1.2, "max_hold_bars": 96, "cooldown_bars": 12},
            {"uniform_risk_pct": 0.010, "max_open_risk_pct": 0.020},
        ),
    ]


def _make_rcfg(risk_cfg: Dict[str, Any], dd_halt: float = -0.25) -> RiskThrottleConfig:
    return RiskThrottleConfig(
        base_risk_aplus=float(risk_cfg.get("base_risk_aplus", 0.020)),
        base_risk_b=float(risk_cfg.get("base_risk_b", 0.010)),
        uniform_risk_pct=risk_cfg.get("uniform_risk_pct", None),
        max_open_risk_pct=float(risk_cfg.get("max_open_risk_pct", 0.030)),
        dd_halt=float(dd_halt),
    )


def _build_signal(spec: TrialSpec, df: pd.DataFrame, math_df: pd.DataFrame, of_df: pd.DataFrame, smc_df: pd.DataFrame) -> pd.DataFrame:
    if spec.kind == "pb":
        return generate_pb_ema20_of_smc_signals(df, math_df, of_df, smc_df, spec.cfg)
    if spec.kind == "mr":
        return generate_regime_gated_of_mr(df, math_df, of_df, spec.cfg)
    raise ValueError(f"Unknown trial kind: {spec.kind}")


def _strip(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "daily_returns"}


def _score_design_val(rec: Dict[str, Any]) -> Tuple[bool, float]:
    """Deterministic Design+Val selection rule (NEVER touches 2026 Holdout).

    Requires meaningful sample sizes in both Design (>=40) and Val (>=25),
    non-halted equity in Design & Val, positive Design survival (Train RAW PF >= 1.00
    and Train STD PF >= 0.95), and profitable Val (Val RAW PF >= 1.10 & STD PF >= 1.05).
    """
    tr_r = rec["metrics"]["RAW_15"]["train"]
    va_r = rec["metrics"]["RAW_15"]["val"]
    tr_s = rec["metrics"]["STD_XM"]["train"]
    va_s = rec["metrics"]["STD_XM"]["val"]

    if tr_r["trades"] < 40 or va_r["trades"] < 25:
        return False, -999.0 + va_r["trades"] * 0.01

    eligible = (
        not tr_r["halted"]
        and not va_r["halted"]
        and not tr_s["halted"]
        and not va_s["halted"]
        and tr_r["pf"] >= 1.00
        and tr_s["pf"] >= 0.95
        and va_r["pf"] >= 1.10
        and va_s["pf"] >= 1.05
    )

    min_pf = min(float(tr_s["pf"]), float(va_s["pf"]))
    avg_cal = 0.5 * (float(tr_s["calmar"]) + float(va_s["calmar"]))
    dd_pen = 0.03 * max(0.0, max(abs(tr_s["max_dd_pct"]), abs(va_s["max_dd_pct"])) - 15.0)
    base_score = min_pf + 0.6 * avg_cal + 0.25 * (float(va_r["pf"]) - 1.0) - dd_pen
    if not eligible:
        return False, -50.0 + base_score
    return True, float(base_score)


def _print_dv_row(r: Dict[str, Any]) -> None:
    tr_r = r["metrics"]["RAW_15"]["train"]
    va_r = r["metrics"]["RAW_15"]["val"]
    tr_s = r["metrics"]["STD_XM"]["train"]
    va_s = r["metrics"]["STD_XM"]["val"]
    elig = "ELIG" if r["eligible"] else "FAIL"
    print(
        f"{r['id']:22s} | {r['tf']:3s} | {elig} {r['score']:+6.2f} | "
        f"TR STD: PF={tr_s['pf']:4.2f} CAGR={tr_s['cagr_pct']:+5.1f}% DD={tr_s['max_dd_pct']:+5.1f}% n={tr_s['trades']:3d} | "
        f"VAL RAW: PF={va_r['pf']:4.2f} CAGR={va_r['cagr_pct']:+5.1f}% DD={va_r['max_dd_pct']:+5.1f}% SL={va_r['avg_sl_pts']:4.0f} n={va_r['trades']:3d} ({va_r['trades_per_day']:.2f}/d) | "
        f"VAL STD: PF={va_s['pf']:4.2f} CAGR={va_s['cagr_pct']:+5.1f}% DD={va_s['max_dd_pct']:+5.1f}% | TR RAW PF={tr_r['pf']:4.2f}"
    )


def _build_full_masks(df: pd.DataFrame, max_holdout_time: str = "2026-11-23 15:00:00") -> Dict[str, np.ndarray]:
    t = pd.to_datetime(df["time"])
    tr = (t <= pd.Timestamp(TRAIN_END)).to_numpy(dtype=bool)
    va = ((t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END))).to_numpy(dtype=bool)
    ho = ((t >= pd.Timestamp(HOLDOUT_START)) & (t <= pd.Timestamp(max_holdout_time))).to_numpy(dtype=bool)
    e1 = ((t >= pd.Timestamp(EMBARGO_1_START)) & (t <= pd.Timestamp(EMBARGO_1_END))).to_numpy(dtype=bool)
    e2 = ((t >= pd.Timestamp(EMBARGO_2_START)) & (t <= pd.Timestamp(EMBARGO_2_END))).to_numpy(dtype=bool)
    full = (~(e1 | e2)) & (t <= pd.Timestamp(max_holdout_time)).to_numpy(dtype=bool)
    return {"train": tr, "val": va, "holdout": ho, "full": full}


def run_phase_design_val() -> Dict[str, Any]:
    t0 = time.time()
    print("Running prefix-invariance self-check on Track 2 primitives...")
    pi_check = run_prefix_invariance_self_check()
    print(f"Prefix-invariance self-check PASSED (max_abs_diff={pi_check['max_abs_diff']:.2e}).")

    print("\nLoading M15 and M5 datasets with holdout_unlocked=False (Blind 2026 physically blocked)...")
    df_m15, val_m15 = load_dataset("M15", split="val", holdout_unlocked=False, include_htf=True)
    _, tr_m15_sub = load_dataset("M15", split="train", holdout_unlocked=False, include_htf=False)
    tr_m15 = np.zeros(len(df_m15), dtype=bool)
    tr_m15[: len(tr_m15_sub)] = tr_m15_sub

    df_m5, val_m5 = load_dataset("M5", split="val", holdout_unlocked=False, include_htf=True)
    _, tr_m5_sub = load_dataset("M5", split="train", holdout_unlocked=False, include_htf=False)
    tr_m5 = np.zeros(len(df_m5), dtype=bool)
    tr_m5[: len(tr_m5_sub)] = tr_m5_sub

    math_m15 = compute_quant_math_layer(df_m15)
    of_m15 = compute_orderflow_features(df_m15, math_m15)
    smc_m15 = compute_causal_smc_state(df_m15, math_m15, left=3, right=3)

    math_m5 = compute_quant_math_layer(df_m5)
    of_m5 = compute_orderflow_features(df_m5, math_m5)
    smc_m5 = compute_causal_smc_state(df_m5, math_m5, left=3, right=3)

    specs = get_preregistered_trials()
    assert len(specs) <= N_TRACK_TRIALS

    acct = ACCOUNT_PROFILES["USD_1000"]
    trials_out: List[Dict[str, Any]] = []

    print(f"\n=== RUNNING {len(specs)} PRE-REGISTERED TRIALS ON DESIGN + VAL ONLY ===")
    for spec in specs:
        df_x, m_x, of_x, smc_x, tm, vm = (
            (df_m15, math_m15, of_m15, smc_m15, tr_m15, val_m15)
            if spec.tf == "M15"
            else (df_m5, math_m5, of_m5, smc_m5, tr_m5, val_m5)
        )
        sig = _build_signal(spec, df_x, m_x, of_x, smc_x)
        rcfg = _make_rcfg(spec.risk_cfg, dd_halt=-0.25)

        metrics: Dict[str, Any] = {}
        for cost_key in ("RAW_15", "STD_XM"):
            cost = COST_PROFILES[cost_key]
            tr = _strip(run_backtest(df_x, sig, tm, cost=cost, acct=acct, rcfg=rcfg, n_trials_dsr=N_COMBINED_DSR))
            va = _strip(run_backtest(df_x, sig, vm, cost=cost, acct=acct, rcfg=rcfg, n_trials_dsr=N_COMBINED_DSR))
            metrics[cost_key] = {"train": tr, "val": va}

        rec: Dict[str, Any] = {
            "id": spec.id,
            "tf": spec.tf,
            "family": spec.family,
            "kind": spec.kind,
            "cfg": spec.cfg,
            "risk_cfg": spec.risk_cfg,
            "metrics": metrics,
        }
        elig, score = _score_design_val(rec)
        rec["eligible"] = elig
        rec["score"] = round(score, 4)
        trials_out.append(rec)
        _print_dv_row(rec)

    ranked = sorted(trials_out, key=lambda r: r["score"], reverse=True)
    frozen_top2 = [r["id"] for r in ranked[:2]]

    print("\n=== DESIGN + VAL RANKING (BLIND 2026 UNTOUCHED) ===")
    for i, r in enumerate(ranked[:6], 1):
        print(f"  #{i}: {r['id']} | elig={r['eligible']} | score={r['score']:+.4f}")
    print(f"FROZEN TOP 2 FROM DESIGN+VAL: {frozen_top2}")

    payload = {
        "track": "track2_struct_of",
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "prefix_invariance_self_check": pi_check,
        "n_trials_track": len(trials_out),
        "n_trials_dsr": N_COMBINED_DSR,
        "holdout_unlocked": False,
        "selection_rule": "Deterministic Design+Val composite (Train RAW PF>=1.00, Train STD PF>=0.95, Val RAW PF>=1.10, Val STD PF>=1.05, Train n>=40, Val n>=25, no halt)",
        "frozen_top2_ids": frozen_top2,
        "trials": trials_out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Saved Design+Val results to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def _run_plateau_20pct(
    spec: TrialSpec,
    df_x: pd.DataFrame,
    m_x: pd.DataFrame,
    of_x: pd.DataFrame,
    smc_x: pd.DataFrame,
    masks: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Run +-20% parameter sensitivity plateau around a frozen candidate."""
    base = dict(spec.cfg)
    rcfg = _make_rcfg(spec.risk_cfg, dd_halt=-0.25)
    rcfg_unh = _make_rcfg(spec.risk_cfg, dd_halt=-999.0)

    perturbs: List[Tuple[str, Dict[str, Any]]] = []
    slm = float(base.get("sl_atr_mult", 1.8))
    rr = float(base.get("rr", 2.5))
    cd = int(base.get("cooldown_bars", 4))

    perturbs.append(("base", {}))
    perturbs.append((f"sl_mult={slm*0.8:.2f} (-20%)", {"sl_atr_mult": round(slm * 0.8, 3)}))
    perturbs.append((f"sl_mult={slm*1.2:.2f} (+20%)", {"sl_atr_mult": round(slm * 1.2, 3)}))
    perturbs.append((f"rr={rr*0.8:.2f} (-20%)", {"rr": round(rr * 0.8, 2)}))
    perturbs.append((f"rr={rr*1.2:.2f} (+20%)", {"rr": round(rr * 1.2, 2)}))
    perturbs.append((f"cooldown={max(1, int(round(cd*0.8)))} (-20%)", {"cooldown_bars": max(1, int(round(cd * 0.8)))}))
    perturbs.append((f"cooldown={max(1, int(round(cd*1.2)))} (+20%)", {"cooldown_bars": max(1, int(round(cd * 1.2)))}))

    if spec.kind == "pb":
        if "max_bos_age" in base and base.get("smc_mode") == "bos":
            ba = int(base["max_bos_age"])
            perturbs.append((f"bos_age={int(round(ba*0.8))} (-20%)", {"max_bos_age": max(8, int(round(ba * 0.8)))}))
            perturbs.append((f"bos_age={int(round(ba*1.2))} (+20%)", {"max_bos_age": int(round(ba * 1.2))}))
        else:
            mh = int(base.get("max_hold_bars", 96))
            perturbs.append((f"max_hold={int(round(mh*0.8))} (-20%)", {"max_hold_bars": int(round(mh * 0.8))}))
            perturbs.append((f"max_hold={int(round(mh*1.2))} (+20%)", {"max_hold_bars": int(round(mh * 1.2))}))
    else:
        vz = float(base.get("vwap_z_min", 1.6))
        perturbs.append((f"vwap_z={vz*0.8:.2f} (-20%)", {"vwap_z_min": round(vz * 0.8, 2)}))
        perturbs.append((f"vwap_z={vz*1.2:.2f} (+20%)", {"vwap_z_min": round(vz * 1.2, 2)}))

    rows: List[Dict[str, Any]] = []
    for pname, overrides in perturbs:
        p_spec = TrialSpec(spec.id, spec.tf, spec.family, spec.kind, {**base, **overrides}, spec.risk_cfg)
        sig = _build_signal(p_spec, df_x, m_x, of_x, smc_x)
        rv = _strip(run_backtest(df_x, sig, masks["val"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=N_COMBINED_DSR))
        rh = _strip(run_backtest(df_x, sig, masks["holdout"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=N_COMBINED_DSR))
        rf_unh = _strip(run_backtest(df_x, sig, masks["full"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg_unh, n_trials_dsr=N_COMBINED_DSR))
        rows.append({"param": pname, "val": rv, "holdout": rh, "full_unhalted": rf_unh})
        print(
            f"  [{spec.id}] {pname:24s} | VAL PF={rv['pf']:4.2f} ({rv['total_ret_pct']:+5.1f}%) | "
            f"HO26 PF={rh['pf']:4.2f} ({rh['total_ret_pct']:+5.1f}%) | FULL_UNH PF={rf_unh['pf']:4.2f} ({rf_unh['cagr_pct']:+5.1f}%)"
        )
    return rows


def run_phase_holdout() -> Dict[str, Any]:
    """Unlock Blind 2026 Holdout ONCE for the Top 2 frozen candidates from Design+Val."""
    if not OUT_PATH.exists():
        raise FileNotFoundError(f"Run Design+Val phase first so frozen_top2_ids exist at {OUT_PATH}")
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    if payload.get("holdout_unlocked"):
        raise RuntimeError(
            f"Blind 2026 Holdout was ALREADY unlocked in {OUT_PATH}! Refusing to re-unlock."
        )

    frozen_ids: List[str] = list(payload["frozen_top2_ids"])
    specs_map = {s.id: s for s in get_preregistered_trials()}
    frozen_specs = [specs_map[cid] for cid in frozen_ids]
    needed_tfs = {s.tf for s in frozen_specs}

    t0 = time.time()
    print(f"\nUnlocking Blind 2026 Holdout ONCE for frozen Top 2: {frozen_ids} ...")

    datasets: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]] = {}
    for tf in needed_tfs:
        df_x, _ = load_dataset(tf, split="full", holdout_unlocked=True, include_htf=True)
        m_x = compute_quant_math_layer(df_x)
        of_x = compute_orderflow_features(df_x, m_x)
        smc_x = compute_causal_smc_state(df_x, m_x, left=3, right=3)
        mk = _build_full_masks(df_x)
        datasets[tf] = (df_x, m_x, of_x, smc_x, mk)

    frozen_audit: Dict[str, Any] = {}
    plateau_audit: Dict[str, Any] = {}

    for spec in frozen_specs:
        df_x, m_x, of_x, smc_x, mk = datasets[spec.tf]
        sig = _build_signal(spec, df_x, m_x, of_x, smc_x)

        rcfg = _make_rcfg(spec.risk_cfg, dd_halt=-0.25)
        rcfg_unhalted = _make_rcfg(spec.risk_cfg, dd_halt=-999.0)

        combos = [
            ("USD_RAW_15", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], rcfg),
            ("USD_RAW_UNHALTED", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], rcfg_unhalted),
            ("USD_STD_XM", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["STD_XM"], rcfg),
            ("USD_RAW_STRESS_1_5X", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_STRESS_1_5X"], rcfg),
            ("CENT_RAW_15", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["RAW_15"], rcfg),
            ("CENT_STD_XM", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["STD_XM"], rcfg),
        ]
        res_block: Dict[str, Any] = {"tf": spec.tf, "family": spec.family, "cfg": spec.cfg, "risk_cfg": spec.risk_cfg}
        for label, acct, cost, rc in combos:
            sp_out = {}
            for sp_name in ("train", "val", "holdout", "full"):
                r = run_backtest(df_x, sig, mk[sp_name], cost=cost, acct=acct, rcfg=rc, n_trials_dsr=N_COMBINED_DSR)
                sp_out[sp_name] = _strip(r)
            res_block[label] = sp_out
        frozen_audit[spec.id] = res_block

        h_raw = res_block["USD_RAW_15"]["holdout"]
        h_std = res_block["USD_STD_XM"]["holdout"]
        h_str = res_block["USD_RAW_STRESS_1_5X"]["holdout"]
        h_cent = res_block["CENT_RAW_15"]["holdout"]
        h_cent_std = res_block["CENT_STD_XM"]["holdout"]
        f_unh = res_block["USD_RAW_UNHALTED"]["full"]
        print(
            f"\n{spec.id} ({spec.tf}) | "
            f"HO26 RAW: PF={h_raw['pf']:.3f} Ret={h_raw['total_ret_pct']:+.1f}% DD={h_raw['max_dd_pct']:+.1f}% SL={h_raw['avg_sl_pts']:.0f} n={h_raw['trades']} ({h_raw['trades_per_day']:.2f}/d) p={h_raw['p_boot']:.4f} | "
            f"STD PF={h_std['pf']:.3f} ({h_std['total_ret_pct']:+.1f}%) | 1.5x PF={h_str['pf']:.3f} | "
            f"CENT_RAW PF={h_cent['pf']:.3f} ({h_cent['total_ret_pct']:+.1f}%) | CENT_STD PF={h_cent_std['pf']:.3f} ({h_cent_std['total_ret_pct']:+.1f}%) | "
            f"FULL_UNHALT: PF={f_unh['pf']:.3f} CAGR={f_unh['cagr_pct']:+.1f}% DD={f_unh['max_dd_pct']:+.1f}% n={f_unh['trades']} DSR(48)={f_unh['dsr']:.4f}"
        )
        print(f"\n--- Parameter Sensitivity Plateau (+-20%) for {spec.id} ---")
        plateau_audit[spec.id] = _run_plateau_20pct(spec, df_x, m_x, of_x, smc_x, mk)

    payload["holdout_unlocked"] = True
    payload["blind_holdout_2026_audit"] = {
        "audited_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "holdout_window": "2026-01-08 01:00:00 -> 2026-11-23 15:00:00",
        "n_trials_dsr": N_COMBINED_DSR,
        "frozen_candidates": frozen_audit,
        "parameter_plateau_20pct": plateau_audit,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved complete Blind 2026 Holdout audit to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Sniper v5.1 Track 2: Structural Pullback + OF/SMC & Regime-Gated MR")
    parser.add_argument("--phase", choices=["design_val", "holdout", "all"], default="design_val")
    args = parser.parse_args()

    if args.phase == "design_val":
        run_phase_design_val()
    elif args.phase == "holdout":
        run_phase_holdout()
    elif args.phase == "all":
        run_phase_design_val()
        run_phase_holdout()


if __name__ == "__main__":
    main()
