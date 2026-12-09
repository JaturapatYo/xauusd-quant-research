"""Sniper v5.2 Track 1: Academic Microstructure — BVC, Volume-Clock VPIN,
Kyle's Lambda, Amihud Illiquidity, and Carol Osler Stop-Loss Clustering Cascades.

Strictly implements verified published academic formulas (zero invented folklore):
  1. Bulk Volume Classification (BVC) & Volume-Clock VPIN
     (Easley, Lopez de Prado & O'Hara, 2012, Review of Financial Studies):
       - dP[t] = C[t] - C[t-1]
       - Causal rolling volume-weighted sigma_dP[t]
       - V_buy[t] = V[t] * Phi(dP[t] / sigma_dP[t]),  V_sell[t] = V[t] - V_buy[t]
       - Q_bvc[t] = V_buy[t] - V_sell[t]
       - V_bucket calibrated STRICTLY on Train (<= 2025-02-28) median daily tick_volume / 50
       - VPIN[t] = sum_{tau=m-N+1}^{m} |V_tau^B - V_tau^S| / (N * V_bucket)
  2. Kyle's Lambda (Kyle, 1985, Econometrica) & Amihud Illiquidity (Amihud, 2002, JFM):
       - Rolling causal no-intercept OLS: dP = lambda * Q_bvc
         lambda_hat = sum(dP * Q_bvc) / sum(Q_bvc^2)
       - Amihud Illiquidity: |ln(C[t] / C[t-1])| / (V[t] * C[t])
       - Range-Lambda: ln(H[t] / L[t]) / (V[t] * C[t])
  3. Carol Osler Stop-Loss Clustering Price Cascades vs TP-at-Round-Number Fade
     (Osler, 2003, Journal of Finance; Osler, 2005, JIMF):
       - Stop-loss breakout cascades JUST BEYOND GOLD round numbers ($10/$25/$50)
         and causal S/R (PDH/PDL, Asian H/L, causal swings) confirmed by BVC imbalance,
         elevated VPIN / Kyle's lambda, and HTF EMA50 alignment.
       - Honest A/B contrast against Osler (2003) TP-at-round-number rejection fade.

Strict Blind Vault Protocol:
  - Phase 1 (--phase phase1): runs <= 16 pre-registered trials strictly on Design
    (<= 2025-02-28) + Val (2025-03-08..2025-12-31) with holdout_unlocked=False,
    and freezes top 2 candidates strictly from Design+Val.
  - Phase 2 (--phase phase2): unlocks Blind 2026 Holdout (2026-01-08..2026-11-23) ONCE
    for the frozen top 2 candidates, reporting USD_RAW_15, USD_RAW_UNHALTED, USD_STD_XM,
    USD_RAW_STRESS_1_5X, CENT_RAW_15, CENT_STD_XM, +-20% Parameter Plateau, Bootstrap p,
    and Honest DSR(N_combined=48).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtr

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
    _session_allowed,
    compute_causal_liquidity_levels,
    compute_quant_math_layer,
    detect_causal_swings,
    empty_signal_frame,
)
from research.sniper_v5.data_loader import load_dataset, merge_htf_causal

OUT_PATH = ROOT / "data" / "multi_asset" / "sniper_v5_2_track1_osler_vpin.json"
N_TRACK_BUDGET = 16
N_COMBINED_DSR = 48  # Combined pre-registered trial budget across all 3 v5.2 tracks (16 * 3)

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
# 1. Published Academic Microstructure Primitives (Strictly Causal)
# ---------------------------------------------------------------------------

def calibrate_train_v_bucket(
    df: pd.DataFrame,
    train_end: str = TRAIN_END,
    buckets_per_day: int = 50,
) -> float:
    """Calibrate fixed VPIN volume bucket size strictly on Train (<= train_end).

    Following Easley, Lopez de Prado & O'Hara (2012, RFS):
        V_bucket = median(daily tick_volume on Train) / 50
    Never touches Val or Holdout rows.
    """
    t = pd.to_datetime(df["time"])
    tr_mask = t <= pd.Timestamp(train_end)
    tr = df.loc[tr_mask]
    if tr.empty:
        raise ValueError(f"No Train bars found with time <= {train_end!r} for V_bucket calibration.")
    sday = (pd.to_datetime(tr["time"]) - pd.Timedelta(hours=1)).dt.floor("D")
    daily_vol = tr["tick_volume"].astype(float).clip(lower=1.0).groupby(sday).sum()
    v_bucket = float(daily_vol.median() / float(buckets_per_day))
    if not np.isfinite(v_bucket) or v_bucket <= 0.0:
        raise ValueError(f"Invalid calibrated V_bucket={v_bucket}")
    return v_bucket


def compute_bvc_vpin_features(
    df: pd.DataFrame,
    v_bucket: float,
    sigma_window: int = 96,
    n_buckets: int = 50,
    cdf_window: int = 480,
) -> pd.DataFrame:
    """Compute strictly causal Bulk Volume Classification (BVC) & Volume-Clock VPIN.

    Reference: Easley, Lopez de Prado & O'Hara (2012), Review of Financial Studies.
      - dP[t] = C[t] - C[t-1]
      - Causal rolling volume-weighted sigma_dP[t] over `sigma_window` bars
      - V_buy[t] = V[t] * Phi(dP[t] / sigma_dP[t])
      - V_sell[t] = V[t] - V_buy[t]
      - Q_bvc[t] = V_buy[t] - V_sell[t]
      - Volume-clock bucketing with fixed Train-calibrated `v_bucket` and `n_buckets` window:
        VPIN[t] = sum_{tau=m-N+1}^{m} |V_tau^B - V_tau^S| / (N * V_bucket)
    """
    if not np.isfinite(v_bucket) or v_bucket <= 0.0:
        raise ValueError(f"v_bucket must be finite and positive, got {v_bucket}")

    work = df.reset_index(drop=True)
    n = len(work)
    c = work["close"].to_numpy(dtype=np.float64)
    v = work["tick_volume"].to_numpy(dtype=np.float64)
    v = np.clip(v, 1.0, None)

    dp = np.empty(n, dtype=np.float64)
    dp[0] = np.nan
    if n > 1:
        dp[1:] = c[1:] - c[:-1]

    # Causal rolling volume-weighted sigma_dP (masking bar 0 where dP is NaN so weights align)
    min_p = min(32, max(8, sigma_window // 3))
    s_dp = pd.Series(dp)
    s_v_valid = pd.Series(v).where(s_dp.notna())
    sum_v = s_v_valid.rolling(sigma_window, min_periods=min_p).sum()
    sum_v_dp = (s_v_valid * s_dp).rolling(sigma_window, min_periods=min_p).sum()
    sum_v_dp2 = (s_v_valid * s_dp * s_dp).rolling(sigma_window, min_periods=min_p).sum()

    vw_mean = sum_v_dp / sum_v
    vw_var = (sum_v_dp2 / sum_v) - (vw_mean * vw_mean)
    sigma_dp = np.sqrt(np.maximum(vw_var.to_numpy(dtype=np.float64), 1e-12))
    sigma_dp = np.where(sum_v.notna().to_numpy(), sigma_dp, np.nan)

    z_bvc = dp / sigma_dp
    p_buy = np.where(np.isfinite(z_bvc), ndtr(z_bvc), np.nan)
    v_buy = v * p_buy
    v_sell = v - v_buy
    q_bvc = v_buy - v_sell
    bvc_imb = np.where(np.isfinite(p_buy), 2.0 * p_buy - 1.0, np.nan)

    # 3-bar causal BVC order-flow imbalance
    s_q = pd.Series(q_bvc)
    s_v_q = pd.Series(v).where(s_q.notna())
    bvc_imb_3 = (s_q.rolling(3, min_periods=2).sum() / s_v_q.rolling(3, min_periods=2).sum()).to_numpy(dtype=np.float64)

    # Strictly causal sequential Volume-Clock VPIN
    vpin = np.full(n, np.nan, dtype=np.float64)
    vpin_signed = np.full(n, np.nan, dtype=np.float64)
    bucket_count = np.zeros(n, dtype=np.int64)

    buf_abs = np.zeros(n_buckets, dtype=np.float64)
    buf_sgn = np.zeros(n_buckets, dtype=np.float64)
    b_idx = 0
    b_cnt = 0
    sum_abs = 0.0
    sum_sgn = 0.0
    acc_v = 0.0
    acc_vb = 0.0
    acc_vs = 0.0
    denom_vpin = float(n_buckets) * float(v_bucket)

    for i in range(n):
        pb = p_buy[i]
        if not np.isfinite(pb):
            bucket_count[i] = b_cnt
            continue
        rem = v[i]
        ps = 1.0 - pb
        while acc_v + rem >= v_bucket:
            take = v_bucket - acc_v
            acc_vb += take * pb
            acc_vs += take * ps
            diff = acc_vb - acc_vs
            adiff = abs(diff)
            if b_cnt >= n_buckets:
                sum_abs -= buf_abs[b_idx]
                sum_sgn -= buf_sgn[b_idx]
            buf_abs[b_idx] = adiff
            buf_sgn[b_idx] = diff
            sum_abs += adiff
            sum_sgn += diff
            b_idx = (b_idx + 1) % n_buckets
            b_cnt += 1
            rem -= take
            acc_v = 0.0
            acc_vb = 0.0
            acc_vs = 0.0
        if rem > 0.0:
            acc_v += rem
            acc_vb += rem * pb
            acc_vs += rem * ps

        bucket_count[i] = b_cnt
        if b_cnt >= n_buckets:
            # Clamp numerically to [0, 1] / [-1, 1] against floating-point epsilon
            vpin[i] = min(1.0, max(0.0, sum_abs / denom_vpin))
            vpin_signed[i] = min(1.0, max(-1.0, sum_sgn / denom_vpin))

    # Causal empirical CDF (rolling percentile rank) of VPIN (ELO 2012)
    cdf_min = min(96, max(24, cdf_window // 5))
    vpin_cdf = pd.Series(vpin).rolling(cdf_window, min_periods=cdf_min).rank(pct=True).to_numpy(dtype=np.float64)

    return pd.DataFrame(
        {
            "dp": dp,
            "sigma_dp": sigma_dp,
            "z_bvc": z_bvc,
            "p_buy": p_buy,
            "v_buy": v_buy,
            "v_sell": v_sell,
            "q_bvc": q_bvc,
            "bvc_imb": bvc_imb,
            "bvc_imb_3": bvc_imb_3,
            "vpin": vpin,
            "vpin_signed": vpin_signed,
            "vpin_cdf": vpin_cdf,
            "vpin_buckets": bucket_count,
        },
        index=df.index,
    )


def compute_kyle_amihud_features(
    df: pd.DataFrame,
    bvc_df: pd.DataFrame,
    kyle_window: int = 48,
    amihud_window: int = 24,
    norm_window: int = 480,
) -> pd.DataFrame:
    """Compute strictly causal Kyle's Lambda (1985), Amihud Illiquidity (2002), and Range-Lambda.

    - Kyle's Lambda (1985, Econometrica): rolling causal no-intercept OLS of dP = lambda * Q_bvc
        kyle_lambda[t] = sum_{j} (dP[j] * Q_bvc[j]) / sum_{j} (Q_bvc[j]^2)
    - Amihud Illiquidity (2002, JFM):
        amihud_bar[t] = |ln(C[t] / C[t-1])| / (V[t] * C[t])
    - Range-Lambda:
        range_lambda_bar[t] = ln(H[t] / L[t]) / (V[t] * C[t])
    Plus causal rolling-median normalized ratios for scale-free regime comparison across 2022-2026.
    """
    work = df.reset_index(drop=True)
    n = len(work)
    h = work["high"].to_numpy(dtype=np.float64)
    l = work["low"].to_numpy(dtype=np.float64)
    c = work["close"].to_numpy(dtype=np.float64)
    v = np.clip(work["tick_volume"].to_numpy(dtype=np.float64), 1.0, None)

    dp = bvc_df["dp"].to_numpy(dtype=np.float64)
    q_bvc = bvc_df["q_bvc"].to_numpy(dtype=np.float64)

    # 1. Kyle's Lambda (no-intercept OLS: dP = lambda * Q_bvc)
    k_min = min(24, max(8, kyle_window // 2))
    s_dp = pd.Series(dp)
    s_q = pd.Series(q_bvc)
    valid_kq = s_dp.notna() & s_q.notna()
    s_dp_v = s_dp.where(valid_kq)
    s_q_v = s_q.where(valid_kq)

    num_kyle = (s_dp_v * s_q_v).rolling(kyle_window, min_periods=k_min).sum()
    den_kyle = (s_q_v * s_q_v).rolling(kyle_window, min_periods=k_min).sum()
    kyle_lambda = (num_kyle / den_kyle.where(den_kyle > 1e-12)).to_numpy(dtype=np.float64)

    # 2. Amihud Illiquidity (2002): |ln(C[t]/C[t-1])| / (V * C)
    lret = np.empty(n, dtype=np.float64)
    lret[0] = np.nan
    if n > 1:
        lret[1:] = np.log(np.maximum(c[1:], 1e-9) / np.maximum(c[:-1], 1e-9))
    dollar_vol = v * np.maximum(c, 1e-9)
    amihud_bar = np.abs(lret) / dollar_vol

    # 3. Range-Lambda: ln(H / L) / (V * C)
    range_lambda_bar = np.log(np.maximum(h, 1e-9) / np.maximum(l, 1e-9)) / dollar_vol

    a_min = min(12, max(6, amihud_window // 2))
    amihud = pd.Series(amihud_bar).rolling(amihud_window, min_periods=a_min).mean().to_numpy(dtype=np.float64)
    range_lambda = pd.Series(range_lambda_bar).rolling(amihud_window, min_periods=a_min).mean().to_numpy(dtype=np.float64)

    # Scale-free causal ratios relative to trailing median over norm_window
    n_min = min(96, max(24, norm_window // 5))
    kyle_med = pd.Series(kyle_lambda).rolling(norm_window, min_periods=n_min).median().to_numpy(dtype=np.float64)
    amihud_med = pd.Series(amihud).rolling(norm_window, min_periods=n_min).median().to_numpy(dtype=np.float64)
    rlam_med = pd.Series(range_lambda).rolling(norm_window, min_periods=n_min).median().to_numpy(dtype=np.float64)

    kyle_lambda_ratio = kyle_lambda / np.where(kyle_med > 1e-18, kyle_med, np.nan)
    amihud_ratio = amihud / np.where(amihud_med > 1e-18, amihud_med, np.nan)
    range_lambda_ratio = range_lambda / np.where(rlam_med > 1e-18, rlam_med, np.nan)

    return pd.DataFrame(
        {
            "kyle_lambda": kyle_lambda,
            "kyle_lambda_ratio": kyle_lambda_ratio,
            "amihud_bar": amihud_bar,
            "amihud": amihud,
            "amihud_ratio": amihud_ratio,
            "range_lambda_bar": range_lambda_bar,
            "range_lambda": range_lambda,
            "range_lambda_ratio": range_lambda_ratio,
        },
        index=df.index,
    )


def compute_academic_microstructure_layer(
    df: pd.DataFrame,
    v_bucket: float,
    tf: str = "M15",
) -> pd.DataFrame:
    """Compute combined strictly causal BVC, VPIN, Kyle's Lambda, Amihud, and Range-Lambda layer."""
    mult = 3 if tf.upper() == "M5" else 1
    bvc_df = compute_bvc_vpin_features(
        df,
        v_bucket=v_bucket,
        sigma_window=96 * mult,
        n_buckets=50,
        cdf_window=480 * mult,
    )
    ka_df = compute_kyle_amihud_features(
        df,
        bvc_df=bvc_df,
        kyle_window=48 * mult,
        amihud_window=24 * mult,
        norm_window=480 * mult,
    )
    return pd.concat([bvc_df, ka_df], axis=1)


# ---------------------------------------------------------------------------
# 2. Carol Osler (2003 JF / 2005 JIMF) Stop-Loss Cascade vs TP-Fade Generator
# ---------------------------------------------------------------------------

def _htf_aligned(direction: int, htf_mode: str, h1_dir: float, h4_dir: float) -> bool:
    if htf_mode == "none":
        return True
    if htf_mode == "h1":
        return np.isfinite(h1_dir) and int(h1_dir) == direction
    if htf_mode == "h1_h4":
        return (
            np.isfinite(h1_dir)
            and np.isfinite(h4_dir)
            and int(h1_dir) == direction
            and int(h4_dir) == direction
        )
    raise ValueError(f"Unsupported htf_mode: {htf_mode!r}")


def generate_osler_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    micro_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Generate strictly causal Osler (2003/2005) round-number + S/R cascade or fade signals.

    Modes:
      - mode == "cascade" (Osler 2005 JIMF):
          Breakout JUST BEYOND a GOLD round number ($10/$25/$50) and/or causal S/R level
          (PDH/PDL, Asian H/L, causal swings strictly known at bar t-1), confirmed by
          BVC order-flow imbalance + elevated VPIN / Kyle's lambda / Amihud + HTF EMA50.
      - mode == "fade" (Honest A/B Contrast — Osler 2003 JF):
          Price touches/stalls AT a GOLD round number ($10/$25/$50) and rejects back inside,
          confirmed by reversing BVC flow and bounded/non-toxic VPIN or absorption.
    """
    n = len(df)
    sig = empty_signal_frame(n)

    mode = str(cfg.get("mode", "cascade"))
    rn_step = float(cfg.get("rn_step", 25.0))
    use_sr = bool(cfg.get("use_sr", False))
    swing_lr = int(cfg.get("swing_lr", 3))
    session_mode = str(cfg.get("session_mode", "no_rollover"))
    htf_mode = str(cfg.get("htf_mode", "h1"))

    stop_buf_atr = float(cfg.get("stop_buf_atr", 0.12))
    max_ext_atr = float(cfg.get("max_ext_atr", 1.25))
    touch_tol_atr = float(cfg.get("touch_tol_atr", 0.15))
    max_pierce_atr = float(cfg.get("max_pierce_atr", 0.55))

    min_bvc_imb = float(cfg.get("min_bvc_imb", 0.45))
    require_bvc3 = bool(cfg.get("require_bvc3", False))

    min_vpin = cfg.get("min_vpin", None)
    max_vpin = cfg.get("max_vpin", None)
    min_vpin_cdf = cfg.get("min_vpin_cdf", None)
    require_vpin_signed = bool(cfg.get("require_vpin_signed", False))

    min_kyle_ratio = cfg.get("min_kyle_ratio", None)
    max_kyle_ratio = cfg.get("max_kyle_ratio", None)
    min_amihud_ratio = cfg.get("min_amihud_ratio", None)
    max_amihud_ratio = cfg.get("max_amihud_ratio", None)
    min_rlam_ratio = cfg.get("min_rlam_ratio", None)

    entry_mode = str(cfg.get("entry_mode", "market"))
    retest_atr = float(cfg.get("retest_atr", 0.05))
    limit_ttl = int(cfg.get("limit_ttl", 6))

    sl_pad_atr = float(cfg.get("sl_pad_atr", 0.50))
    min_sl_atr = float(cfg.get("min_sl_atr", 1.2))
    max_sl_atr = float(cfg.get("max_sl_atr", 2.8))
    min_sl_dollars = float(cfg.get("min_sl_dollars", 1.5))
    max_sl_dollars = float(cfg.get("max_sl_dollars", 60.0))
    max_spread_atr = float(cfg.get("max_spread_atr", 0.18))
    min_atr_pct = cfg.get("min_atr_pct", None)

    rr = float(cfg.get("rr", 2.5))
    be_r = float(cfg.get("be_r", np.nan)) if cfg.get("be_r") is not None else np.nan
    trail_start_r = float(cfg.get("trail_start_r", np.nan)) if cfg.get("trail_start_r") is not None else np.nan
    max_hold_bars = int(cfg.get("max_hold_bars", 72))
    cooldown_bars = int(cfg.get("cooldown_bars", 4))

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    atr = math_df["atr"].to_numpy(dtype=np.float64)
    atr_pct = math_df["atr_pct"].to_numpy(dtype=np.float64)
    spread_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    h1_dir = math_df["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in math_df else np.zeros(n)
    h4_dir = math_df["h4_ema50_dir"].to_numpy(dtype=np.float64) if "h4_ema50_dir" in math_df else np.zeros(n)

    bvc_imb = micro_df["bvc_imb"].to_numpy(dtype=np.float64)
    bvc_imb_3 = micro_df["bvc_imb_3"].to_numpy(dtype=np.float64)
    vpin = micro_df["vpin"].to_numpy(dtype=np.float64)
    vpin_signed = micro_df["vpin_signed"].to_numpy(dtype=np.float64)
    vpin_cdf = micro_df["vpin_cdf"].to_numpy(dtype=np.float64)
    kyle_rat = micro_df["kyle_lambda_ratio"].to_numpy(dtype=np.float64)
    ami_rat = micro_df["amihud_ratio"].to_numpy(dtype=np.float64)
    rlam_rat = micro_df["range_lambda_ratio"].to_numpy(dtype=np.float64)

    if use_sr:
        liq = compute_causal_liquidity_levels(df["time"], h, l)
        swings = detect_causal_swings(h, l, left=swing_lr, right=swing_lr)
        pdh = liq["pdh"]
        pdl = liq["pdl"]
        asian_hi = liq["asian_hi"]
        asian_lo = liq["asian_lo"]
        asian_ready = liq["asian_ready"]
        last_sh = swings["last_sh"]
        last_sl = swings["last_sl"]
    else:
        pdh = pdl = asian_hi = asian_lo = last_sh = last_sl = np.full(n, np.nan)
        asian_ready = np.zeros(n, dtype=bool)

    last_sig_bar = -10_000
    last_level_fired = np.nan
    last_dir_fired = 0

    for t in range(4, n):
        if (t - last_sig_bar) < cooldown_bars:
            continue
        if not _session_allowed(int(hours[t]), session_mode):
            continue

        a = atr[t]
        if not np.isfinite(a) or a <= 0.0:
            continue
        if np.isfinite(spread_atr[t]) and spread_atr[t] > max_spread_atr:
            continue
        if min_atr_pct is not None and (not np.isfinite(atr_pct[t]) or atr_pct[t] < float(min_atr_pct)):
            continue

        bi = bvc_imb[t]
        vp = vpin[t]
        if not (np.isfinite(bi) and np.isfinite(vp)):
            continue

        # Microstructure toxicity / price-impact regime gates (strictly causal at bar t)
        if min_vpin is not None and vp < float(min_vpin):
            continue
        if max_vpin is not None and vp > float(max_vpin):
            continue
        if min_vpin_cdf is not None:
            vc = vpin_cdf[t]
            if not np.isfinite(vc) or vc < float(min_vpin_cdf):
                continue
        if min_kyle_ratio is not None:
            kr = kyle_rat[t]
            if not np.isfinite(kr) or kr < float(min_kyle_ratio):
                continue
        if max_kyle_ratio is not None:
            kr = kyle_rat[t]
            if not np.isfinite(kr) or kr > float(max_kyle_ratio):
                continue
        if min_amihud_ratio is not None:
            ar = ami_rat[t]
            if not np.isfinite(ar) or ar < float(min_amihud_ratio):
                continue
        if max_amihud_ratio is not None:
            ar = ami_rat[t]
            if not np.isfinite(ar) or ar > float(max_amihud_ratio):
                continue
        if min_rlam_ratio is not None:
            rr_val = rlam_rat[t]
            if not np.isfinite(rr_val) or rr_val < float(min_rlam_ratio):
                continue

        direction = 0
        level_px = np.nan
        tag = ""
        confluence_sr = False

        if mode == "cascade":
            stop_buf = stop_buf_atr * a
            max_ext = max_ext_atr * a
            c_prev = c[t - 1]
            c_cur = c[t]
            c_min3 = min(c[t - 3], c[t - 2], c_prev)
            c_max3 = max(c[t - 3], c[t - 2], c_prev)

            # Check bullish round-number stop-loss cascade JUST BEYOND L
            if bi >= min_bvc_imb and (not require_bvc3 or (np.isfinite(bvc_imb_3[t]) and bvc_imb_3[t] > 0.0)):
                if (not require_vpin_signed) or (np.isfinite(vpin_signed[t]) and vpin_signed[t] > 0.0):
                    if _htf_aligned(1, htf_mode, h1_dir[t], h4_dir[t]):
                        rn_hit = np.nan
                        if rn_step > 0:
                            cand_rn = math.floor((c_cur - stop_buf) / rn_step) * rn_step
                            if c_prev < cand_rn + stop_buf and c_min3 <= cand_rn and (c_cur - cand_rn) <= max_ext:
                                rn_hit = cand_rn

                        sr_hit = np.nan
                        sr_lbl = ""
                        if use_sr:
                            # Use strictly prior-bar known S/R levels (t - 1)
                            sr_cands = []
                            if np.isfinite(pdh[t - 1]):
                                sr_cands.append(("PDH", pdh[t - 1]))
                            if asian_ready[t - 1] and np.isfinite(asian_hi[t - 1]):
                                sr_cands.append(("ASIAN_H", asian_hi[t - 1]))
                            if np.isfinite(last_sh[t - 1]):
                                sr_cands.append(("SWING_H", last_sh[t - 1]))
                            for lbl, lvl in sr_cands:
                                if c_prev < lvl + stop_buf and c_min3 <= lvl and c_cur >= lvl + stop_buf and (c_cur - lvl) <= max_ext:
                                    sr_hit = lvl
                                    sr_lbl = lbl
                                    break

                        if np.isfinite(rn_hit) and np.isfinite(sr_hit):
                            direction = 1
                            level_px = max(rn_hit, sr_hit)
                            tag = f"CASC_RN{int(rn_step)}_{sr_lbl}"
                            confluence_sr = True
                        elif np.isfinite(rn_hit):
                            direction = 1
                            level_px = rn_hit
                            tag = f"CASC_RN{int(rn_step)}"
                        elif np.isfinite(sr_hit):
                            direction = 1
                            level_px = sr_hit
                            tag = f"CASC_{sr_lbl}"

            # Check bearish round-number / S/R stop-loss cascade JUST BELOW L
            if direction == 0 and bi <= -min_bvc_imb and (not require_bvc3 or (np.isfinite(bvc_imb_3[t]) and bvc_imb_3[t] < 0.0)):
                if (not require_vpin_signed) or (np.isfinite(vpin_signed[t]) and vpin_signed[t] < 0.0):
                    if _htf_aligned(-1, htf_mode, h1_dir[t], h4_dir[t]):
                        rn_hit = np.nan
                        if rn_step > 0:
                            cand_rn = math.ceil((c_cur + stop_buf) / rn_step) * rn_step
                            if c_prev > cand_rn - stop_buf and c_max3 >= cand_rn and (cand_rn - c_cur) <= max_ext:
                                rn_hit = cand_rn

                        sr_hit = np.nan
                        sr_lbl = ""
                        if use_sr:
                            sr_cands = []
                            if np.isfinite(pdl[t - 1]):
                                sr_cands.append(("PDL", pdl[t - 1]))
                            if asian_ready[t - 1] and np.isfinite(asian_lo[t - 1]):
                                sr_cands.append(("ASIAN_L", asian_lo[t - 1]))
                            if np.isfinite(last_sl[t - 1]):
                                sr_cands.append(("SWING_L", last_sl[t - 1]))
                            for lbl, lvl in sr_cands:
                                if c_prev > lvl - stop_buf and c_max3 >= lvl and c_cur <= lvl - stop_buf and (lvl - c_cur) <= max_ext:
                                    sr_hit = lvl
                                    sr_lbl = lbl
                                    break

                        if np.isfinite(rn_hit) and np.isfinite(sr_hit):
                            direction = -1
                            level_px = min(rn_hit, sr_hit)
                            tag = f"CASC_RN{int(rn_step)}_{sr_lbl}"
                            confluence_sr = True
                        elif np.isfinite(rn_hit):
                            direction = -1
                            level_px = rn_hit
                            tag = f"CASC_RN{int(rn_step)}"
                        elif np.isfinite(sr_hit):
                            direction = -1
                            level_px = sr_hit
                            tag = f"CASC_{sr_lbl}"

        elif mode == "fade":
            # Honest A/B Contrast: Osler (2003 JF) TP-at-Round-Number Rejection Fade
            tol = touch_tol_atr * a
            max_p = max_pierce_atr * a
            c_prev = c[t - 1]
            c_cur = c[t]

            # Resistance round number above c_prev -> Bearish Fade
            rn_up = math.ceil(c_prev / rn_step) * rn_step
            if rn_up <= c_prev + 1e-9:
                rn_up += rn_step
            if (
                bi <= -min_bvc_imb
                and h[t] >= rn_up - tol
                and h[t] <= rn_up + max_p
                and c_cur < rn_up - 0.05 * a
                and _htf_aligned(-1, htf_mode, h1_dir[t], h4_dir[t])
            ):
                direction = -1
                level_px = rn_up
                tag = f"FADE_RN{int(rn_step)}_RES"

            # Support round number below c_prev -> Bullish Fade
            if direction == 0:
                rn_dn = math.floor(c_prev / rn_step) * rn_step
                if rn_dn >= c_prev - 1e-9:
                    rn_dn -= rn_step
                if (
                    bi >= min_bvc_imb
                    and l[t] <= rn_dn + tol
                    and l[t] >= rn_dn - max_p
                    and c_cur > rn_dn + 0.05 * a
                    and _htf_aligned(1, htf_mode, h1_dir[t], h4_dir[t])
                ):
                    direction = 1
                    level_px = rn_dn
                    tag = f"FADE_RN{int(rn_step)}_SUP"
        else:
            raise ValueError(f"Unsupported Osler signal mode: {mode!r}")

        if direction == 0:
            continue

        # Anti-whipsaw deduplication on the exact same level & direction within 16 bars
        if (
            direction == last_dir_fired
            and np.isfinite(last_level_fired)
            and abs(level_px - last_level_fired) < 0.25 * a
            and (t - last_sig_bar) < max(16, cooldown_bars * 3)
        ):
            continue

        # Compute scale-free SL / TP
        if mode == "cascade":
            if entry_mode == "limit":
                lim_px = (level_px + retest_atr * a) if direction == 1 else (level_px - retest_atr * a)
                if (direction == 1 and lim_px >= c[t] - 0.05 * a) or (direction == -1 and lim_px <= c[t] + 0.05 * a):
                    continue
                ref_px = lim_px
                raw_sl_dist = (retest_atr + sl_pad_atr) * a
            else:
                ref_px = c[t]
                raw_sl_dist = abs(c[t] - level_px) + sl_pad_atr * a
        else:
            ref_px = c[t]
            raw_sl_dist = ((h[t] - c[t]) if direction == -1 else (c[t] - l[t])) + sl_pad_atr * a

        sl_dist = min(max(raw_sl_dist, min_sl_atr * a), max_sl_atr * a)
        if sl_dist < min_sl_dollars or sl_dist > max_sl_dollars:
            continue

        sl_px = (ref_px - sl_dist) if direction == 1 else (ref_px + sl_dist)
        tp_px = (ref_px + rr * sl_dist) if direction == 1 else (ref_px - rr * sl_dist)

        # Tier 2 (A+ = 2.0%) when strong academic confluence; Tier 1 (B = 1.0%) otherwise
        strong_bvc = abs(bi) >= 0.65
        strong_tox = (np.isfinite(vpin_cdf[t]) and vpin_cdf[t] >= 0.65) or (np.isfinite(kyle_rat[t]) and kyle_rat[t] >= 1.25)
        tier = 2 if (confluence_sr or (strong_bvc and strong_tox)) else 1

        sig.iat[t, 0] = direction
        sig.iat[t, 1] = entry_mode
        sig.iat[t, 2] = ref_px
        sig.iat[t, 3] = limit_ttl if entry_mode == "limit" else 1
        sig.iat[t, 4] = sl_px
        sig.iat[t, 5] = tp_px
        sig.iat[t, 6] = tier
        sig.iat[t, 7] = tag
        sig.iat[t, 8] = be_r
        sig.iat[t, 9] = trail_start_r
        sig.iat[t, 10] = max_hold_bars

        last_sig_bar = t
        last_level_fired = level_px
        last_dir_fired = direction

    return sig


# ---------------------------------------------------------------------------
# 3. Pre-Registered 16-Trial Matrix (14 M15 + 2 M5 Cross-TF Check)
# ---------------------------------------------------------------------------

def get_preregistered_trials() -> List[Tuple[str, str, str, Dict[str, Any]]]:
    """Return exact 16 pre-registered Track 1 configurations (id, axis, tf, cfg)."""
    base_casc = {
        "mode": "cascade",
        "rn_step": 25.0,
        "use_sr": False,
        "swing_lr": 3,
        "session_mode": "no_rollover",
        "htf_mode": "h1",
        "stop_buf_atr": 0.12,
        "max_ext_atr": 1.25,
        "min_bvc_imb": 0.45,
        "require_bvc3": False,
        "entry_mode": "market",
        "sl_pad_atr": 0.50,
        "min_sl_atr": 1.2,
        "max_sl_atr": 2.8,
        "min_sl_dollars": 1.5,
        "max_sl_dollars": 60.0,
        "max_spread_atr": 0.18,
        "rr": 2.5,
        "be_r": None,
        "trail_start_r": None,
        "max_hold_bars": 72,
        "cooldown_bars": 4,
    }
    base_fade = {
        "mode": "fade",
        "rn_step": 25.0,
        "use_sr": False,
        "session_mode": "no_rollover",
        "htf_mode": "h1",
        "touch_tol_atr": 0.15,
        "max_pierce_atr": 0.55,
        "min_bvc_imb": 0.35,
        "entry_mode": "market",
        "sl_pad_atr": 0.35,
        "min_sl_atr": 1.0,
        "max_sl_atr": 2.5,
        "min_sl_dollars": 1.5,
        "max_sl_dollars": 60.0,
        "max_spread_atr": 0.18,
        "rr": 2.5,
        "be_r": None,
        "trail_start_r": None,
        "max_hold_bars": 48,
        "cooldown_bars": 4,
    }

    return [
        # --- Axis 1: Osler (2005) Round-Number Cascades ($10/$25/$50) + BVC + VPIN + HTF ---
        ("T01_OSLER_RN10_VPIN", "OslerRN_VPIN", "M15", {
            **base_casc, "rn_step": 10.0, "session_mode": "london_ny",
            "min_bvc_imb": 0.45, "min_vpin": 0.30, "htf_mode": "h1", "rr": 2.5,
        }),
        ("T02_OSLER_RN25_VPIN", "OslerRN_VPIN", "M15", {
            **base_casc, "rn_step": 25.0, "session_mode": "no_rollover",
            "min_bvc_imb": 0.45, "min_vpin": 0.30, "htf_mode": "h1", "rr": 2.5,
        }),
        ("T03_OSLER_RN50_VPIN", "OslerRN_VPIN", "M15", {
            **base_casc, "rn_step": 50.0, "session_mode": "no_rollover",
            "min_bvc_imb": 0.40, "min_vpin": 0.28, "htf_mode": "h1", "rr": 3.0,
        }),
        ("T04_OSLER_RN25_VPINCDF_H1H4", "OslerRN_VPIN", "M15", {
            **base_casc, "rn_step": 25.0, "session_mode": "no_rollover",
            "min_bvc_imb": 0.50, "min_vpin_cdf": 0.55, "require_vpin_signed": True,
            "htf_mode": "h1_h4", "rr": 2.5,
        }),
        ("T05_OSLER_RN25_TRAIL", "OslerRN_VPIN", "M15", {
            **base_casc, "rn_step": 25.0, "session_mode": "no_rollover",
            "min_bvc_imb": 0.45, "min_vpin_cdf": 0.50, "htf_mode": "h1",
            "rr": 4.5, "be_r": 1.5, "trail_start_r": 2.0, "max_hold_bars": 96,
        }),

        # --- Axis 2: Osler Round-Number + Causal S/R + Kyle's Lambda & Amihud/Range-Lambda ---
        ("T06_OSLER_SR_KYLE", "OslerSR_Kyle", "M15", {
            **base_casc, "rn_step": 25.0, "use_sr": True, "session_mode": "london_ny",
            "min_bvc_imb": 0.45, "min_kyle_ratio": 1.10, "htf_mode": "h1", "rr": 2.5,
        }),
        ("T07_OSLER_SR_KYLE_VPIN", "OslerSR_Kyle", "M15", {
            **base_casc, "rn_step": 25.0, "use_sr": True, "session_mode": "no_rollover",
            "min_bvc_imb": 0.45, "min_vpin": 0.30, "min_kyle_ratio": 1.00,
            "htf_mode": "h1_h4", "rr": 2.5,
        }),
        ("T08_OSLER_SR_AMIHUD_RLAM", "OslerSR_Amihud", "M15", {
            **base_casc, "rn_step": 25.0, "use_sr": True, "session_mode": "london_ny",
            "min_bvc_imb": 0.50, "min_amihud_ratio": 1.05, "min_rlam_ratio": 1.05,
            "htf_mode": "h1", "rr": 2.5,
        }),
        ("T09_OSLER_SR_LIQ_VPIN", "OslerSR_Amihud", "M15", {
            **base_casc, "rn_step": 25.0, "use_sr": True, "session_mode": "no_rollover",
            "min_bvc_imb": 0.50, "require_bvc3": True, "min_vpin": 0.30,
            "max_amihud_ratio": 1.25, "htf_mode": "h1_h4", "rr": 3.0,
        }),
        ("T10_OSLER_SR_LIM_RETEST", "OslerSR_Kyle", "M15", {
            **base_casc, "rn_step": 25.0, "use_sr": True, "session_mode": "no_rollover",
            "min_bvc_imb": 0.45, "min_vpin": 0.30, "min_kyle_ratio": 1.00,
            "htf_mode": "h1_h4", "entry_mode": "limit", "retest_atr": 0.05, "limit_ttl": 6,
            "min_sl_atr": 1.0, "rr": 2.5,
        }),

        # --- Axis 3: Honest A/B Contrast — Osler (2003 JF) TP-at-Round-Number Fade ---
        ("T11_AB_FADE_RN25_PURE", "AB_OslerFade", "M15", {
            **base_fade, "rn_step": 25.0, "session_mode": "london_ny",
            "htf_mode": "none", "min_bvc_imb": 0.35, "max_vpin": 0.38, "rr": 2.0,
        }),
        ("T12_AB_FADE_RN25_HTF", "AB_OslerFade", "M15", {
            **base_fade, "rn_step": 25.0, "session_mode": "no_rollover",
            "htf_mode": "h1", "min_bvc_imb": 0.35, "max_vpin": 0.38, "rr": 2.5,
        }),
        ("T13_AB_FADE_RN50_ABSORB", "AB_OslerFade", "M15", {
            **base_fade, "rn_step": 50.0, "session_mode": "no_rollover",
            "htf_mode": "h1", "min_bvc_imb": 0.35, "max_amihud_ratio": 1.15, "rr": 2.5,
        }),
        ("T14_AB_FADE_RN10_KZ", "AB_OslerFade", "M15", {
            **base_fade, "rn_step": 10.0, "session_mode": "killzones",
            "htf_mode": "h1", "min_bvc_imb": 0.40, "max_kyle_ratio": 1.15, "rr": 2.0,
        }),

        # --- Axis 4: M5 Cross-Timeframe Check (Cascade vs A/B Fade) ---
        ("T15_M5_OSLER_SR_VPIN_KYLE", "M5_Check", "M5", {
            **base_casc, "rn_step": 25.0, "use_sr": True, "swing_lr": 5,
            "session_mode": "london_ny", "htf_mode": "h1_h4",
            "min_bvc_imb": 0.50, "min_vpin": 0.30, "min_kyle_ratio": 1.05,
            "max_spread_atr": 0.24, "min_sl_atr": 1.4, "max_sl_atr": 3.2,
            "rr": 2.5, "max_hold_bars": 180, "cooldown_bars": 12,
        }),
        ("T16_M5_AB_FADE_RN25_HTF", "M5_Check", "M5", {
            **base_fade, "rn_step": 25.0, "session_mode": "london_ny",
            "htf_mode": "h1", "min_bvc_imb": 0.40, "max_vpin": 0.38,
            "max_spread_atr": 0.24, "min_sl_atr": 1.2, "max_sl_atr": 3.0,
            "rr": 2.5, "max_hold_bars": 144, "cooldown_bars": 12,
        }),
    ]


# ---------------------------------------------------------------------------
# 4. Prefix-Invariance & Academic Formula Fidelity Self-Check
# ---------------------------------------------------------------------------

def verify_prefix_invariance() -> Dict[str, Any]:
    """Verify bit-for-bit prefix invariance (zero lookahead) and formula bounds."""
    rng = np.random.default_rng(20260502)
    n = 720
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.0016, size=n)
    close = 2350.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 2350.0
    wick = 2350.0 * 0.0016
    high = np.maximum(open_, close) + rng.uniform(0.1 * wick, wick, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.1 * wick, wick, size=n)
    df_full = pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(500, 3500, size=n),
            "spread": rng.integers(12, 32, size=n),
        }
    )
    h1 = pd.DataFrame(
        {
            "time": pd.date_range("2024-05-25 00:00:00", periods=260, freq="1h"),
            "open": 2345.0 + np.cumsum(rng.normal(0.0, 2.5, size=260)),
            "high": 0.0,
            "low": 0.0,
            "close": 0.0,
            "tick_volume": rng.integers(1000, 6000, size=260),
        }
    )
    h1["close"] = h1["open"] + rng.normal(0.0, 2.0, size=260)
    h1["high"] = np.maximum(h1["open"], h1["close"]) + 1.5
    h1["low"] = np.minimum(h1["open"], h1["close"]) - 1.5
    df_full = merge_htf_causal(df_full, h1, "M15", "H1", "h1")
    df_full = merge_htf_causal(df_full, h1, "M15", "H1", "h4")

    v_bucket = calibrate_train_v_bucket(df_full, train_end="2024-06-05 23:59:59", buckets_per_day=50)
    math_full = compute_quant_math_layer(df_full)
    micro_full = compute_academic_microstructure_layer(df_full, v_bucket=v_bucket, tf="M15")

    casc_cfg = {
        "mode": "cascade", "rn_step": 10.0, "use_sr": True, "session_mode": "no_rollover",
        "htf_mode": "h1", "min_bvc_imb": 0.25, "min_vpin": 0.10, "min_kyle_ratio": 0.5,
        "max_spread_atr": 0.50, "rr": 2.5,
    }
    fade_cfg = {
        "mode": "fade", "rn_step": 10.0, "use_sr": False, "session_mode": "no_rollover",
        "htf_mode": "none", "min_bvc_imb": 0.20, "max_vpin": 0.90,
        "max_spread_atr": 0.50, "rr": 2.0,
    }
    sig_casc_full = generate_osler_signals(df_full, math_full, micro_full, casc_cfg)
    sig_fade_full = generate_osler_signals(df_full, math_full, micro_full, fade_cfg)

    # Academic conservation & range checks
    valid_bvc = micro_full["v_buy"].notna()
    vol_sum_err = float(np.max(np.abs((micro_full.loc[valid_bvc, "v_buy"] + micro_full.loc[valid_bvc, "v_sell"]) - df_full.loc[valid_bvc, "tick_volume"].astype(float))))
    valid_vpin = micro_full["vpin"].dropna()
    vpin_bounds_ok = bool((valid_vpin >= 0.0).all() and (valid_vpin <= 1.0).all()) if len(valid_vpin) else False
    valid_kyle = micro_full["kyle_lambda"].dropna()
    kyle_nonneg_ok = bool((valid_kyle >= -1e-12).all()) if len(valid_kyle) else False

    max_feat_diff = 0.0
    sig_mismatches = 0
    check_cols = (
        "sigma_dp", "v_buy", "v_sell", "q_bvc", "bvc_imb", "bvc_imb_3",
        "vpin", "vpin_signed", "vpin_cdf", "kyle_lambda", "kyle_lambda_ratio",
        "amihud", "amihud_ratio", "range_lambda", "range_lambda_ratio",
    )
    for k in (260, 420, 580, 719):
        sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
        m_sub = compute_quant_math_layer(sub)
        mic_sub = compute_academic_microstructure_layer(sub, v_bucket=v_bucket, tf="M15")
        for col in check_cols:
            a = float(mic_sub.loc[k, col])
            b = float(micro_full.loc[k, col])
            if np.isnan(a) and np.isnan(b):
                continue
            if np.isnan(a) != np.isnan(b):
                max_feat_diff = float("inf")
            else:
                max_feat_diff = max(max_feat_diff, abs(a - b))

        sc_sub = generate_osler_signals(sub, m_sub, mic_sub, casc_cfg)
        sf_sub = generate_osler_signals(sub, m_sub, mic_sub, fade_cfg)
        for full_s, sub_s in ((sig_casc_full, sc_sub), (sig_fade_full, sf_sub)):
            for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "risk_tier", "setup_tag"):
                va, vb = sub_s.loc[k, col], full_s.loc[k, col]
                if isinstance(va, (float, np.floating)) and isinstance(vb, (float, np.floating)):
                    if np.isnan(va) and np.isnan(vb):
                        continue
                    if abs(float(va) - float(vb)) > 1e-9:
                        sig_mismatches += 1
                elif va != vb:
                    sig_mismatches += 1

    passed = (
        max_feat_diff < 1e-9
        and sig_mismatches == 0
        and vol_sum_err < 1e-9
        and vpin_bounds_ok
        and kyle_nonneg_ok
    )
    return {
        "passed": passed,
        "max_feature_diff": max_feat_diff,
        "signal_mismatches": sig_mismatches,
        "bvc_volume_conservation_err": vol_sum_err,
        "vpin_in_0_1": vpin_bounds_ok,
        "kyle_lambda_nonnegative": kyle_nonneg_ok,
        "synthetic_v_bucket": round(v_bucket, 4),
    }


# ---------------------------------------------------------------------------
# 5. Phase 1 (Design + Val ONLY) & Phase 2 (One-Time Blind 2026 Holdout Unlock)
# ---------------------------------------------------------------------------

def _strip(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "daily_returns"}


def _score_design_val(rec: Dict[str, Any], cost_key: str = "RAW_15") -> float:
    """Rank strictly from Design + Val metrics (NO 2026 touched).

    Requires sensible sample size on both Train and Val, rewards balanced min(Train PF, Val PF),
    mean Calmar, and practical trade frequency, while penalizing negative splits.
    """
    tr = rec["metrics"][cost_key]["train"]
    va = rec["metrics"][cost_key]["val"]
    if tr["trades"] < 25 or va["trades"] < 20:
        return -999.0 + 0.01 * (tr["trades"] + va["trades"])
    min_pf = min(float(tr["pf"]), float(va["pf"]))
    if tr["pf"] < 1.00 or va["pf"] < 1.00:
        return -50.0 + min_pf + 0.1 * (float(tr["pf"]) + float(va["pf"]))
    mean_cal = 0.5 * (float(tr["calmar"]) + float(va["calmar"]))
    freq_bonus = 0.4 * min(float(va["trades_per_day"]), 1.0)
    std_va_pf = float(rec["metrics"]["STD_XM"]["val"]["pf"])
    std_bonus = 0.4 * max(0.0, std_va_pf - 1.0)
    return 2.0 * (min_pf - 1.0) + 0.35 * mean_cal + freq_bonus + std_bonus


def _print_dv_row(r: Dict[str, Any]) -> None:
    tr = r["metrics"]["RAW_15"]["train"]
    va = r["metrics"]["RAW_15"]["val"]
    st = r["metrics"]["STD_XM"]["val"]
    print(
        f"{r['id']:26s} | {r['tf']:3s} | {r['axis']:14s} | "
        f"TR: PF={tr['pf']:4.2f} Ret={tr['total_ret_pct']:+5.1f}% DD={tr['max_dd_pct']:+5.1f}% n={tr['trades']:4d} ({tr['trades_per_day']:.2f}/d) | "
        f"VAL: PF={va['pf']:4.2f} Ret={va['total_ret_pct']:+5.1f}% DD={va['max_dd_pct']:+5.1f}% Cal={va['calmar']:+5.2f} n={va['trades']:3d} ({va['trades_per_day']:.2f}/d) | "
        f"STD VAL PF={st['pf']:4.2f}"
    )


def _build_split_masks(df: pd.DataFrame, max_holdout_time: str = "2026-11-23 23:59:59") -> Dict[str, np.ndarray]:
    t = pd.to_datetime(df["time"])
    tr = (t <= pd.Timestamp(TRAIN_END)).to_numpy(dtype=bool)
    va = ((t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END))).to_numpy(dtype=bool)
    ho = ((t >= pd.Timestamp(HOLDOUT_START)) & (t <= pd.Timestamp(max_holdout_time))).to_numpy(dtype=bool)
    e1 = ((t >= pd.Timestamp(EMBARGO_1_START)) & (t <= pd.Timestamp(EMBARGO_1_END))).to_numpy(dtype=bool)
    e2 = ((t >= pd.Timestamp(EMBARGO_2_START)) & (t <= pd.Timestamp(EMBARGO_2_END))).to_numpy(dtype=bool)
    full = (~(e1 | e2)) & (t <= pd.Timestamp(max_holdout_time)).to_numpy(dtype=bool)
    return {"train": tr, "val": va, "holdout": ho, "full": full}


def run_phase1() -> Dict[str, Any]:
    """Execute <= 16 pre-registered trials strictly on Design + Val with holdout_unlocked=False."""
    t0 = time.time()
    print("=== TRACK 1 (OSLER + BVC/VPIN + KYLE/AMIHUD) PREFIX-INVARIANCE SELF-CHECK ===")
    pi_res = verify_prefix_invariance()
    print("Prefix-invariance self-check:", pi_res)
    if not pi_res["passed"]:
        raise RuntimeError(f"Prefix-invariance self-check FAILED: {pi_res}")

    print("\n=== PHASE 1: DESIGN + VAL ONLY (holdout_unlocked=False) ===")
    datasets: Dict[str, Dict[str, Any]] = {}
    for tf in ("M15", "M5"):
        df_tf, val_mask = load_dataset(tf, split="val", holdout_unlocked=False, include_htf=True)
        # Explicitly verify zero holdout leakage
        assert (pd.to_datetime(df_tf["time"]) <= pd.Timestamp(VAL_END)).all(), f"{tf} holdout leak!"
        train_mask = (pd.to_datetime(df_tf["time"]) <= pd.Timestamp(TRAIN_END)).to_numpy(dtype=bool)
        v_bucket = calibrate_train_v_bucket(df_tf, train_end=TRAIN_END, buckets_per_day=50)
        math_tf = compute_quant_math_layer(df_tf)
        micro_tf = compute_academic_microstructure_layer(df_tf, v_bucket=v_bucket, tf=tf)
        datasets[tf] = {
            "df": df_tf,
            "train_mask": train_mask,
            "val_mask": val_mask,
            "v_bucket": v_bucket,
            "math": math_tf,
            "micro": micro_tf,
        }
        print(f"Loaded {tf}: rows={len(df_tf)} (Train={int(train_mask.sum())}, Val={int(val_mask.sum())}), Train-calibrated V_bucket={v_bucket:.2f}")

    specs = get_preregistered_trials()
    assert len(specs) <= N_TRACK_BUDGET, f"Exceeded {N_TRACK_BUDGET} trial cap!"

    acct = ACCOUNT_PROFILES["USD_1000"]
    trials: List[Dict[str, Any]] = []
    for tid, axis, tf, cfg in specs:
        ds = datasets[tf]
        sig = generate_osler_signals(ds["df"], ds["math"], ds["micro"], cfg)
        metrics: Dict[str, Any] = {}
        for cost_key in ("RAW_15", "STD_XM"):
            cost = COST_PROFILES[cost_key]
            tr_res = _strip(run_backtest(ds["df"], sig, ds["train_mask"], cost=cost, acct=acct, rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            va_res = _strip(run_backtest(ds["df"], sig, ds["val_mask"], cost=cost, acct=acct, rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            metrics[cost_key] = {"train": tr_res, "val": va_res}
        rec = {"id": tid, "axis": axis, "tf": tf, "cfg": cfg, "metrics": metrics}
        rec["score_dv"] = round(_score_design_val(rec, "RAW_15"), 4)
        trials.append(rec)
        _print_dv_row(rec)

    ranked = sorted(trials, key=lambda r: r["score_dv"], reverse=True)
    frozen_top2 = [ranked[0]["id"], ranked[1]["id"]]
    print(f"\nFrozen Top 2 strictly from Design+Val: {frozen_top2}")

    # Honest A/B summary: Cascade vs Fade on M15 Design+Val
    casc_trials = [r for r in trials if r["tf"] == "M15" and r["cfg"]["mode"] == "cascade"]
    fade_trials = [r for r in trials if r["tf"] == "M15" and r["cfg"]["mode"] == "fade"]
    ab_summary = {
        "m15_cascade_count": len(casc_trials),
        "m15_cascade_mean_train_pf": round(float(np.mean([r["metrics"]["RAW_15"]["train"]["pf"] for r in casc_trials])), 3),
        "m15_cascade_mean_val_pf": round(float(np.mean([r["metrics"]["RAW_15"]["val"]["pf"] for r in casc_trials])), 3),
        "m15_cascade_best_id": max(casc_trials, key=lambda r: r["score_dv"])["id"],
        "m15_fade_count": len(fade_trials),
        "m15_fade_mean_train_pf": round(float(np.mean([r["metrics"]["RAW_15"]["train"]["pf"] for r in fade_trials])), 3),
        "m15_fade_mean_val_pf": round(float(np.mean([r["metrics"]["RAW_15"]["val"]["pf"] for r in fade_trials])), 3),
        "m15_fade_best_id": max(fade_trials, key=lambda r: r["score_dv"])["id"],
    }
    print("A/B Contrast Summary (M15 Design+Val):", ab_summary)

    payload: Dict[str, Any] = {
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "track": "track1_osler_bvc_vpin",
        "academic_references": [
            "Easley, Lopez de Prado & O'Hara (2012, RFS) — BVC & Volume-Clock VPIN",
            "Kyle (1985, Econometrica) — No-Intercept OLS Price Impact Lambda",
            "Amihud (2002, JFM) — Return-to-Volume Illiquidity & Range-Lambda",
            "Osler (2003, JF; 2005, JIMF) — Round-Number Stop-Loss Cascades vs TP Clustering Fade",
        ],
        "prefix_invariance": pi_res,
        "train_calibrated_v_bucket": {
            "M15": round(datasets["M15"]["v_bucket"], 6),
            "M5": round(datasets["M5"]["v_bucket"], 6),
            "calibration_rule": "median(daily tick_volume strictly on Train <= 2025-02-28) / 50",
        },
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
        "ab_contrast_design_val": ab_summary,
        "ranked_design_val_ids": [r["id"] for r in ranked],
        "frozen_top2_ids": frozen_top2,
        "trials": trials,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Saved Phase 1 Design+Val results to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def _plateau_grid(base_cfg: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Generate +-20% parameter plateau perturbations around a frozen candidate."""
    grid: List[Tuple[str, Dict[str, Any]]] = [("base", dict(base_cfg))]
    cand_keys = (
        "min_bvc_imb",
        "min_vpin",
        "max_vpin",
        "min_vpin_cdf",
        "min_kyle_ratio",
        "max_kyle_ratio",
        "min_amihud_ratio",
        "max_amihud_ratio",
        "stop_buf_atr",
        "min_sl_atr",
        "rr",
        "max_spread_atr",
    )
    for key in cand_keys:
        val = base_cfg.get(key)
        if val is None or not isinstance(val, (int, float)) or val <= 0 or not np.isfinite(val):
            continue
        for mult_lbl, mult in (("-20%", 0.8), ("+20%", 1.2)):
            c = dict(base_cfg)
            new_v = round(float(val) * mult, 5)
            if key in ("min_bvc_imb", "min_vpin", "max_vpin", "min_vpin_cdf"):
                new_v = min(0.95, max(0.05, new_v))
            c[key] = new_v
            grid.append((f"{key}{mult_lbl}", c))
    return grid


def run_phase2() -> Dict[str, Any]:
    """Unlock Blind 2026 Holdout ONCE for the top 2 frozen Design+Val candidates."""
    t0 = time.time()
    if not OUT_PATH.exists():
        raise FileNotFoundError(f"Phase 1 output not found at {OUT_PATH}; run --phase phase1 first.")
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    frozen_ids: List[str] = payload["frozen_top2_ids"]
    trial_map = {t["id"]: t for t in payload["trials"]}
    needed_tfs = sorted({trial_map[cid]["tf"] for cid in frozen_ids})

    print(f"\n=== PHASE 2: ONE-TIME BLIND 2026 HOLDOUT UNLOCK FOR {frozen_ids} ===")
    full_datasets: Dict[str, Dict[str, Any]] = {}
    v_bucket_checks: Dict[str, Any] = {}
    for tf in needed_tfs:
        df_full, _ = load_dataset(tf, split="full", holdout_unlocked=True, include_htf=True)
        # Re-verify V_bucket strictly on Train <= TRAIN_END matches Phase 1 identically
        vb_p1 = float(payload["train_calibrated_v_bucket"][tf])
        vb_p2 = calibrate_train_v_bucket(df_full, train_end=TRAIN_END, buckets_per_day=50)
        if abs(vb_p1 - vb_p2) > 1e-4:
            raise RuntimeError(f"V_bucket mismatch for {tf}: Phase1={vb_p1} vs Phase2={vb_p2}")
        v_bucket_checks[tf] = {"phase1_v_bucket": vb_p1, "phase2_train_v_bucket": round(vb_p2, 6), "diff": abs(vb_p1 - vb_p2)}

        math_full = compute_quant_math_layer(df_full)
        micro_full = compute_academic_microstructure_layer(df_full, v_bucket=vb_p2, tf=tf)
        masks = _build_split_masks(df_full)
        full_datasets[tf] = {
            "df": df_full,
            "math": math_full,
            "micro": micro_full,
            "masks": masks,
        }
        print(f"Loaded FULL {tf}: rows={len(df_full)}, HO26 bars={int(masks['holdout'].sum())}, V_bucket parity diff={abs(vb_p1 - vb_p2):.2e}")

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
        cfg = trec["cfg"]
        ds = full_datasets[tf]
        sig = generate_osler_signals(ds["df"], ds["math"], ds["micro"], cfg)

        res_block: Dict[str, Any] = {"tf": tf, "axis": trec["axis"], "cfg": cfg}
        for label, acct, cost, rc in combos:
            sp_out = {}
            for sp_name in ("train", "val", "holdout", "full"):
                r = run_backtest(ds["df"], sig, ds["masks"][sp_name], cost=cost, acct=acct, rcfg=rc, n_trials_dsr=N_COMBINED_DSR)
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
            f"{cid:26s} | HO26 RAW: PF={h_raw['pf']:4.2f} Ret={h_raw['total_ret_pct']:+5.1f}% DD={h_raw['max_dd_pct']:+5.1f}% "
            f"n={h_raw['trades']:3d} ({h_raw['trades_per_day']:.2f}/d) p={h_raw['p_boot']:.4f} | "
            f"STD PF={h_std['pf']:4.2f} | 1.5x PF={h_str['pf']:4.2f} | CENT_RAW PF={c_raw['pf']:4.2f} | CENT_STD PF={c_std['pf']:4.2f} | "
            f"UNHALT FULL: PF={f_unh['pf']:4.2f} CAGR={f_unh['cagr_pct']:+5.1f}% DD={f_unh['max_dd_pct']:+5.1f}% "
            f"Cal={f_unh['calmar']:+4.2f} n={f_unh['trades']:4d} p={f_unh['p_boot']:.4f} DSR48={f_unh['dsr']:.4f}"
        )

        # +-20% Parameter Plateau around frozen candidate
        p_rows: List[Dict[str, Any]] = []
        for pname, pcfg in _plateau_grid(cfg):
            psig = generate_osler_signals(ds["df"], ds["math"], ds["micro"], pcfg)
            rv = _strip(run_backtest(ds["df"], psig, ds["masks"]["val"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            rh = _strip(run_backtest(ds["df"], psig, ds["masks"]["holdout"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            rf = _strip(run_backtest(ds["df"], psig, ds["masks"]["full"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG_UNHALTED, n_trials_dsr=N_COMBINED_DSR))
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
        "v_bucket_train_parity": v_bucket_checks,
        "frozen_candidates": frozen_audit,
        "parameter_plateau": plateau_audit,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved complete Track 1 audit to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sniper v5.2 Track 1: Academic Microstructure — Osler Cascades + BVC/VPIN + Kyle/Amihud"
    )
    parser.add_argument("--phase", choices=("phase1", "phase2"), default="phase1")
    args = parser.parse_args()
    if args.phase == "phase1":
        run_phase1()
    else:
        run_phase2()


if __name__ == "__main__":
    main()
