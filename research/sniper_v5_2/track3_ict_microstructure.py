"""Sniper v5.2 Track 3: Causal ICT + Academic Microstructure & Multi-Mechanism GOLD Portfolio Fusion.

Builds directly on Round 9's verified survivor T04_VOL_ATR09_VR75 (Full Unhalted PF 1.494,
DD -13.69%, 0.15 tr/d) and tests <= 16 pre-registered trials strictly on GOLD M15 Design+Val
(holdout_unlocked=False) applying ONLY verified published academic microstructure math:

  1. Causal Rolling Yang-Zhang Volatility (Yang & Zhang 2000, matching
     core/quant_math/volatility_garch.py) as a scale-free volatility regime gate.
  2. Bulk Volume Classification (BVC) + Volume-Clock VPIN (Easley, Lopez de Prado & O'Hara
     2012 RFS, with V_bucket calibrated STRICTLY on Train <= 2025-02-28) & Kyle's Lambda
     (1985 Econometrica) / Amihud Illiquidity (2002 JFM) to confirm institutional FVG
     displacement or block toxic counter-trend / thin-book traps.
  3. Carol Osler (2003 JF / 2005 JIMF) Round-Number ($25 / $50) stop-loss/liquidity levels
     alongside Asian/PDH/Swing liquidity sweeps.
  4. Multi-Mechanism GOLD Portfolio Fusion combining T04 / ICT-Micro with academic
     COMEX+London Opening Range Breakout + Same-Hour RVOL (Zarattini, Barbon & Aziz 2024
     SSRN) and Intraday Momentum IMOM (Gao, Han, Li & Zhou 2018 JFE; Baltussen, Da, Lammers
     & Martens 2021 JFE) inside a single risk-capped portfolio (max open risk <= 3.0%,
     1.0%-2.0% risk, Gentle DD Throttle 1.0/0.75/0.50/Halt -25%), reporting pairwise daily
     PnL correlation across sleeves.

Strict Blind Vault Protocol:
  - Phase 1 (--phase phase1): runs ONLY on Design (<= 2025-02-28) + Val (2025-03-08..2025-12-31)
    with holdout_unlocked=False; calibrates V_bucket strictly on Train; freezes Top 2 strictly
    from Design+Val.
  - Phase 2 (--phase phase2): unlocks Blind 2026 Holdout (2026-01-08..2026-11-23) ONCE for
    the frozen Top 2 candidates, reporting USD_RAW_15, USD_RAW_UNHALTED, USD_STD_XM,
    USD_RAW_STRESS_1_5X, CENT_RAW_15, CENT_STD_XM, +-20% Parameter Plateau, Bootstrap p,
    Honest DSR(N_combined=48), pairwise daily PnL correlations, and prefix-invariance self-check.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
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
    AccountProfile,
    CostProfile,
    RiskThrottleConfig,
    _OpenPos,
    _PendingOrder,
    _slip_px,
    _spread_px_at,
    compute_dd_throttle_mult,
    run_backtest,
    size_position,
    summarize_backtest,
)
from research.sniper_v5.causal_primitives import (
    _session_allowed,
    _sl_bounds_ok,
    compute_quant_math_layer,
    detect_causal_swings,
    empty_signal_frame,
)
from research.sniper_v5.data_loader import load_dataset

OUT_PATH = ROOT / "data" / "multi_asset" / "sniper_v5_2_track3_ict_micro.json"
N_TRACK_BUDGET = 16
N_COMBINED_DSR = 48  # Combined pre-registered trial budget across all 3 v5.2 tracks (16 * 3)

# Gentle DD Throttle: 1.00 (> -10%) / 0.75 (-16%..-10%) / 0.50 (-25%..-16%) / Halt (-25%)
# 2.0% A+ / 1.0% B, max open risk <= 3.0%, daily loss stop -4.5%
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
# Portfolio risk config: 1.5% A+ / 1.0% B so up to 2-3 concurrent sleeves stay under 3.0% open risk cap
PORTFOLIO_RCFG = RiskThrottleConfig(
    base_risk_aplus=0.015,
    base_risk_b=0.010,
    dd_tier1=-0.10,
    dd_tier2=-0.16,
    dd_tier3=-0.25,
    dd_halt=-0.25,
    max_open_risk_pct=0.030,
    daily_loss_stop_pct=-0.045,
)
PORTFOLIO_RCFG_UNHALTED = RiskThrottleConfig(
    base_risk_aplus=0.015,
    base_risk_b=0.010,
    dd_tier1=-0.10,
    dd_tier2=-0.16,
    dd_tier3=-0.25,
    dd_halt=-999.0,
    max_open_risk_pct=0.030,
    daily_loss_stop_pct=-0.045,
)


# ---------------------------------------------------------------------------
# Published Academic Microstructure Primitives (Strictly Causal)
# ---------------------------------------------------------------------------

def compute_rolling_yang_zhang_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Causal rolling Yang-Zhang (2000) drift-independent range volatility.

    Exact vectorized equivalent of core/quant_math/volatility_garch.py:compute_yang_zhang_volatility:
      Given window W bars [t-W+1 .. t], there are n = W - 1 bar-to-bar transitions:
        k       = 0.34 / (1.34 + (n + 1) / (n - 1))
        v_open  = Var(ln(O_i) - ln(C_{i-1}), ddof=1)
        v_close = Var(ln(C_i) - ln(O_i), ddof=1)
        v_rs    = Mean(u_i * (u_i - cc_i) + d_i * (d_i - cc_i))
        sigma   = sqrt(max(0, v_open + k * v_close + (1 - k) * v_rs))
    """
    if window < 6:
        raise ValueError("Yang-Zhang window must be >= 6")
    o = np.log(df["open"].astype(float).clip(lower=1e-12))
    h = np.log(df["high"].astype(float).clip(lower=1e-12))
    l = np.log(df["low"].astype(float).clip(lower=1e-12))
    c = np.log(df["close"].astype(float).clip(lower=1e-12))

    n = window - 1
    k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))

    oc = o - c.shift(1)
    co = c - o
    u = h - o
    d = l - o
    rs_bar = u * (u - co) + d * (d - co)

    v_open = oc.rolling(n, min_periods=n).var(ddof=1)
    v_close = co.rolling(n, min_periods=n).var(ddof=1)
    v_rs = rs_bar.rolling(n, min_periods=n).mean()

    yz_var = v_open + k * v_close + (1.0 - k) * v_rs
    yz_vol = np.sqrt(np.maximum(0.0, yz_var))
    yz_vol.index = df.index
    return yz_vol


def calibrate_vpin_bucket_train_only(
    df_train: pd.DataFrame,
    n_buckets_per_day: int = 50,
) -> Dict[str, Any]:
    """Calibrate fixed volume-bucket size V_bucket STRICTLY on Train (<= 2025-02-28).

    Easley, Lopez de Prado & O'Hara (2012 RFS): V = median daily volume / 50.
    Raises AssertionError if any row beyond TRAIN_END is passed.
    """
    times = pd.to_datetime(df_train["time"])
    assert (times <= pd.Timestamp(TRAIN_END)).all(), (
        f"V_bucket calibration leak: max time {times.max()} > TRAIN_END {TRAIN_END}"
    )
    sdays = (times - pd.Timedelta(hours=1)).dt.floor("D")
    daily_vol = df_train["tick_volume"].astype(float).clip(lower=1.0).groupby(sdays).sum()
    med_daily_vol = float(daily_vol.median())
    v_bucket = float(med_daily_vol / float(n_buckets_per_day))
    return {
        "train_rows": int(len(df_train)),
        "train_days": int(len(daily_vol)),
        "train_max_time": str(times.max()),
        "median_daily_tick_volume": round(med_daily_vol, 2),
        "n_buckets_per_day": int(n_buckets_per_day),
        "v_bucket": round(v_bucket, 4),
    }


def compute_bvc_vpin_kyle_amihud(
    df: pd.DataFrame,
    v_bucket: float,
    bvc_sigma_window: int = 96,
    vpin_buckets: int = 50,
    kyle_window: int = 48,
    amihud_window: int = 20,
    ratio_window: int = 192,
) -> pd.DataFrame:
    """Strictly causal BVC + Volume-Clock VPIN (ELO 2012), Kyle's Lambda (1985), Amihud (2002).

    Formulas:
      - BVC (Easley, Lopez de Prado & O'Hara 2012 RFS):
          dP[t]       = C[t] - C[t-1]
          sigma_dP[t] = causal rolling volume-weighted std of dP over bvc_sigma_window bars
          p_buy[t]    = Phi(dP[t] / sigma_dP[t])
          V_buy[t]    = V[t] * p_buy[t],  V_sell[t] = V[t] - V_buy[t]
          Q_bvc[t]    = V_buy[t] - V_sell[t],  bvc_imb[t] = 2 * p_buy[t] - 1 in [-1, +1]
      - Volume-Clock VPIN (ELO 2012 RFS):
          Sequential buckets of fixed Train-calibrated volume v_bucket:
          VPIN[t] = sum_{tau=1..N} |Vb_tau - Vs_tau| / (N * v_bucket)
      - Kyle's Lambda (Kyle 1985 Econometrica):
          Causal rolling no-intercept OLS of dP = lambda * Q_bvc over kyle_window bars:
          kyle_lambda[t] = sum(Q_bvc * dP) / sum(Q_bvc^2)
          kyle_ratio[t]  = kyle_lambda[t] / causal rolling median(kyle_lambda, ratio_window)
      - Amihud Illiquidity (Amihud 2002 JFM):
          amihud_bar[t]   = |ln(C[t] / C[t-1])| / (V[t] * C[t])
          amihud[t]       = rolling_mean(amihud_bar, amihud_window)
          amihud_ratio[t] = amihud[t] / causal rolling median(amihud, ratio_window)
          range_lambda[t] = ln(H[t] / L[t]) / (V[t] * C[t])
    """
    if v_bucket <= 0 or not np.isfinite(v_bucket):
        raise ValueError(f"v_bucket must be positive finite, got {v_bucket}")

    n = len(df)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = np.maximum(df["tick_volume"].to_numpy(dtype=np.float64), 1.0)

    dp = np.diff(c, prepend=np.nan)
    rlog = np.diff(np.log(np.maximum(c, 1e-12)), prepend=np.nan)

    # Causal rolling volume-weighted sigma_dP
    s_v = pd.Series(v)
    s_dp = pd.Series(dp)
    min_p = min(24, max(5, bvc_sigma_window // 4))
    v_sum = s_v.rolling(bvc_sigma_window, min_periods=min_p).sum()
    v_dp = (s_v * s_dp).rolling(bvc_sigma_window, min_periods=min_p).sum()
    v_dp2 = (s_v * (s_dp ** 2)).rolling(bvc_sigma_window, min_periods=min_p).sum()
    mu_dp = v_dp / v_sum.replace(0.0, np.nan)
    var_dp = np.maximum(0.0, v_dp2 / v_sum.replace(0.0, np.nan) - mu_dp ** 2)
    sigma_dp = np.sqrt(var_dp).replace(0.0, np.nan).to_numpy(dtype=np.float64)

    z = np.where(np.isfinite(sigma_dp) & (sigma_dp > 1e-12), dp / sigma_dp, np.nan)
    p_buy = np.where(np.isfinite(z), ndtr(z), 0.5)
    v_buy = v * p_buy
    v_sell = v - v_buy
    q_bvc = v_buy - v_sell
    bvc_imb = 2.0 * p_buy - 1.0

    # Volume-Clock VPIN (strictly causal bar-by-bar bucket accumulation)
    vpin = np.full(n, np.nan, dtype=np.float64)
    buf = np.zeros(vpin_buckets, dtype=np.float64)
    b_cnt = 0
    b_idx = 0
    cur_vb = 0.0
    cur_vs = 0.0
    cur_v = 0.0
    denom_vpin = float(vpin_buckets) * float(v_bucket)

    for t in range(n):
        rem = v[t]
        pb = p_buy[t]
        ps = 1.0 - pb
        while rem > 1e-12:
            need = v_bucket - cur_v
            take = rem if rem < need else need
            cur_vb += take * pb
            cur_vs += take * ps
            cur_v += take
            rem -= take
            if cur_v >= v_bucket - 1e-9:
                buf[b_idx] = abs(cur_vb - cur_vs)
                b_idx = (b_idx + 1) % vpin_buckets
                b_cnt += 1
                cur_vb = 0.0
                cur_vs = 0.0
                cur_v = 0.0
        if b_cnt >= vpin_buckets:
            vpin[t] = buf.sum() / denom_vpin

    # Kyle's Lambda (1985): rolling causal no-intercept OLS dP = lambda * Q_bvc
    s_q = pd.Series(q_bvc)
    k_min = min(20, max(5, kyle_window // 2))
    kyle_num = (s_q * s_dp).rolling(kyle_window, min_periods=k_min).sum()
    kyle_den = (s_q ** 2).rolling(kyle_window, min_periods=k_min).sum().replace(0.0, np.nan)
    kyle_lambda = (kyle_num / kyle_den)
    r_min = min(48, max(10, ratio_window // 4))
    kyle_med = kyle_lambda.rolling(ratio_window, min_periods=r_min).median().replace(0.0, np.nan)
    kyle_ratio = kyle_lambda / kyle_med

    # Amihud Illiquidity (2002): |ln(C[t]/C[t-1])| / (V * C)
    amihud_bar = pd.Series(np.abs(rlog) / np.maximum(v * c, 1e-12))
    a_min = min(10, max(3, amihud_window // 2))
    amihud = amihud_bar.rolling(amihud_window, min_periods=a_min).mean()
    amihud_med = amihud.rolling(ratio_window, min_periods=r_min).median().replace(0.0, np.nan)
    amihud_ratio = amihud / amihud_med

    range_lambda = np.log(np.maximum(h, 1e-12) / np.maximum(l, 1e-12)) / np.maximum(v * c, 1e-12)

    return pd.DataFrame(
        {
            "sigma_dp": sigma_dp,
            "v_buy": v_buy,
            "v_sell": v_sell,
            "q_bvc": q_bvc,
            "bvc_imb": bvc_imb,
            "vpin": vpin,
            "kyle_lambda": kyle_lambda.to_numpy(dtype=np.float64),
            "kyle_ratio": kyle_ratio.to_numpy(dtype=np.float64),
            "amihud": amihud.to_numpy(dtype=np.float64),
            "amihud_ratio": amihud_ratio.to_numpy(dtype=np.float64),
            "range_lambda": range_lambda,
        },
        index=df.index,
    )


def compute_causal_same_hour_rvol(
    df: pd.DataFrame,
    lookback_days: int = 20,
    min_days: int = 5,
) -> np.ndarray:
    """Strictly causal Same-Hour Relative Volume (Zarattini, Barbon & Aziz 2024 SSRN).

    RVOL[t] = V[t] / median(V at the exact same server (hour, minute) over prior `lookback_days`
    trading days). Only strictly prior days' observations are in the denominator when bar t is
    evaluated; bar t's own volume is appended AFTER RVOL[t] is computed.
    """
    times = pd.to_datetime(df["time"])
    hrs = times.dt.hour.to_numpy(dtype=np.int32)
    mns = times.dt.minute.to_numpy(dtype=np.int32)
    vol = np.maximum(df["tick_volume"].to_numpy(dtype=np.float64), 1.0)
    n = len(df)

    rvol = np.full(n, np.nan, dtype=np.float64)
    deques: Dict[Tuple[int, int], deque] = {}
    for t in range(n):
        key = (int(hrs[t]), int(mns[t]))
        dq = deques.get(key)
        if dq is None:
            dq = deque(maxlen=lookback_days)
            deques[key] = dq
        if len(dq) >= min_days:
            med = float(np.median(dq))
            if med > 0.0:
                rvol[t] = vol[t] / med
        dq.append(float(vol[t]))
    return rvol


def compute_microstructure_feature_layer(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    v_bucket: float,
) -> pd.DataFrame:
    """Compute complete causal academic microstructure layer for Track 3."""
    yz20 = compute_rolling_yang_zhang_volatility(df, window=20)
    yz192 = compute_rolling_yang_zhang_volatility(df, window=192)
    yz_ratio = yz20 / yz192.replace(0.0, np.nan)

    bvk = compute_bvc_vpin_kyle_amihud(df, v_bucket=v_bucket)
    rvol = compute_causal_same_hour_rvol(df, lookback_days=20, min_days=5)

    out = bvk.copy()
    out["yz_vol_20"] = yz20.to_numpy(dtype=np.float64)
    out["yz_vol_192"] = yz192.to_numpy(dtype=np.float64)
    out["yz_ratio_20_192"] = yz_ratio.to_numpy(dtype=np.float64)
    out["rvol_20d"] = rvol
    out.index = df.index
    return out


# ---------------------------------------------------------------------------
# Causal ICT + Osler Round-Number Sweeps & Signal Generators
# ---------------------------------------------------------------------------

def compute_ict_osler_sweeps(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    sweep_min_atr: float = 0.10,
    use_london_pool: bool = False,
    use_ny_pool: bool = False,
    use_swings: bool = True,
    swing_lr: int = 3,
    osler_round_step: float = 0.0,
) -> pd.DataFrame:
    """Strictly causal Multi-Session ICT + Osler (2003/2005) Round-Number liquidity sweeps + 3-bar FVG.

    When osler_round_step == 0.0, matches Round 9 Track 1 compute_multisession_liquidity_sweeps
    bit-for-bit so T04_VOL_ATR09_VR75 reproduces identically.
    When osler_round_step > 0 (e.g. $25 or $50 on GOLD), adds Carol Osler (2003 JF / 2005 JIMF)
    round-number liquidity sweep detection (piercing beyond R +- buf and reclaiming R, one-shot
    per round level per server day).
    """
    n = len(df)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)

    t_dt = pd.to_datetime(df["time"])
    sdays = (t_dt - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    swings = detect_causal_swings(h, l, left=swing_lr, right=swing_lr)

    bull_sweep = np.zeros(n, dtype=bool)
    bear_sweep = np.zeros(n, dtype=bool)
    bull_extreme = np.full(n, np.nan, dtype=np.float64)
    bear_extreme = np.full(n, np.nan, dtype=np.float64)
    bull_pool = np.full(n, "", dtype=object)
    bear_pool = np.full(n, "", dtype=object)
    bull_tier = np.ones(n, dtype=np.int8)
    bear_tier = np.ones(n, dtype=np.int8)

    prev_day = None
    cur_d_hi = -np.inf
    cur_d_lo = np.inf
    pdh = np.nan
    pdl = np.nan
    a_hi, a_lo, a_cnt = -np.inf, np.inf, 0
    lon_hi, lon_lo, lon_cnt = -np.inf, np.inf, 0
    ny_hi, ny_lo, ny_cnt = -np.inf, np.inf, 0
    prev_ny_hi, prev_ny_lo = np.nan, np.nan

    used_al = used_ah = False
    used_ll = used_lh = False
    used_nyl_same = used_nyh_same = False
    used_nyl_prev = used_nyh_prev = False
    used_pdl = used_pdh = False
    used_sh = np.nan
    used_sl = np.nan
    used_osler_bull: set = set()
    used_osler_bear: set = set()

    for t in range(n):
        d = sdays[t]
        hr = int(hours[t])
        if prev_day is None or d != prev_day:
            if prev_day is not None and np.isfinite(cur_d_hi):
                pdh = cur_d_hi
                pdl = cur_d_lo
            if ny_cnt >= 4 and np.isfinite(ny_hi):
                prev_ny_hi = ny_hi
                prev_ny_lo = ny_lo
            prev_day = d
            cur_d_hi = h[t]
            cur_d_lo = l[t]
            a_hi, a_lo, a_cnt = -np.inf, np.inf, 0
            lon_hi, lon_lo, lon_cnt = -np.inf, np.inf, 0
            ny_hi, ny_lo, ny_cnt = -np.inf, np.inf, 0
            used_al = used_ah = False
            used_ll = used_lh = False
            used_nyl_same = used_nyh_same = False
            used_nyl_prev = used_nyh_prev = False
            used_pdl = used_pdh = False
            used_osler_bull.clear()
            used_osler_bear.clear()
        else:
            if h[t] > cur_d_hi:
                cur_d_hi = h[t]
            if l[t] < cur_d_lo:
                cur_d_lo = l[t]

        if 1 <= hr < 8:
            a_hi = max(a_hi, h[t])
            a_lo = min(a_lo, l[t])
            a_cnt += 1
        elif 9 <= hr < 12:
            lon_hi = max(lon_hi, h[t])
            lon_lo = min(lon_lo, l[t])
            lon_cnt += 1
        elif 15 <= hr < 18:
            ny_hi = max(ny_hi, h[t])
            ny_lo = min(ny_lo, l[t])
            ny_cnt += 1

        if t < 3:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        buf = sweep_min_atr * a

        # Bullish SSL sweeps
        bp = ""
        bt = 1
        if hr >= 8 and a_cnt >= 4 and not used_al and l[t] <= a_lo - buf and c[t] > a_lo:
            bp, bt, used_al = "ASIAN_L", 2, True
        if use_london_pool and hr >= 12 and lon_cnt >= 4 and not used_ll and l[t] <= lon_lo - buf and c[t] > lon_lo:
            if not bp:
                bp, bt = "LON_L", 2
            used_ll = True
        if np.isfinite(pdl) and not used_pdl and l[t] <= pdl - buf and c[t] > pdl:
            if not bp:
                bp, bt = "PDL", 2
            used_pdl = True
        if use_ny_pool and hr >= 18 and ny_cnt >= 4 and not used_nyl_same and l[t] <= ny_lo - buf and c[t] > ny_lo:
            if not bp:
                bp, bt = "NY_L", 2
            used_nyl_same = True
        if use_ny_pool and np.isfinite(prev_ny_lo) and not used_nyl_prev and l[t] <= prev_ny_lo - buf and c[t] > prev_ny_lo:
            if not bp:
                bp, bt = "PREV_NY_L", 1
            used_nyl_prev = True
        if use_swings and np.isfinite(swings["last_sl"][t]):
            ssl = swings["last_sl"][t]
            if ssl != used_sl and l[t] <= ssl - buf and c[t] > ssl:
                if not bp:
                    bp, bt = "SWING_SSL", 1
                used_sl = ssl
        if osler_round_step > 0.0:
            # Osler (2003/2005): nearest round level at/below prior bar close swept & reclaimed
            r_lvl = float(np.floor(c[t - 1] / osler_round_step) * osler_round_step)
            if r_lvl not in used_osler_bull and l[t] <= r_lvl - buf and c[t] > r_lvl:
                if not bp:
                    bp = f"OSLER_R{int(round(osler_round_step))}_L"
                    bt = 2 if (int(round(r_lvl)) % 50 == 0) else 1
                used_osler_bull.add(r_lvl)

        if bp:
            bull_sweep[t] = True
            bull_extreme[t] = l[t]
            bull_pool[t] = bp
            bull_tier[t] = bt

        # Bearish BSL sweeps
        sp_lbl = ""
        st = 1
        if hr >= 8 and a_cnt >= 4 and not used_ah and h[t] >= a_hi + buf and c[t] < a_hi:
            sp_lbl, st, used_ah = "ASIAN_H", 2, True
        if use_london_pool and hr >= 12 and lon_cnt >= 4 and not used_lh and h[t] >= lon_hi + buf and c[t] < lon_hi:
            if not sp_lbl:
                sp_lbl, st = "LON_H", 2
            used_lh = True
        if np.isfinite(pdh) and not used_pdh and h[t] >= pdh + buf and c[t] < pdh:
            if not sp_lbl:
                sp_lbl, st = "PDH", 2
            used_pdh = True
        if use_ny_pool and hr >= 18 and ny_cnt >= 4 and not used_nyh_same and h[t] >= ny_hi + buf and c[t] < ny_hi:
            if not sp_lbl:
                sp_lbl, st = "NY_H", 2
            used_nyh_same = True
        if use_ny_pool and np.isfinite(prev_ny_hi) and not used_nyh_prev and h[t] >= prev_ny_hi + buf and c[t] < prev_ny_hi:
            if not sp_lbl:
                sp_lbl, st = "PREV_NY_H", 1
            used_nyh_prev = True
        if use_swings and np.isfinite(swings["last_sh"][t]):
            bsl = swings["last_sh"][t]
            if bsl != used_sh and h[t] >= bsl + buf and c[t] < bsl:
                if not sp_lbl:
                    sp_lbl, st = "SWING_BSL", 1
                used_sh = bsl
        if osler_round_step > 0.0:
            r_lvl = float(np.ceil(c[t - 1] / osler_round_step) * osler_round_step)
            if r_lvl not in used_osler_bear and h[t] >= r_lvl + buf and c[t] < r_lvl:
                if not sp_lbl:
                    sp_lbl = f"OSLER_R{int(round(osler_round_step))}_H"
                    st = 2 if (int(round(r_lvl)) % 50 == 0) else 1
                used_osler_bear.add(r_lvl)

        if sp_lbl:
            bear_sweep[t] = True
            bear_extreme[t] = h[t]
            bear_pool[t] = sp_lbl
            bear_tier[t] = st

    # Strictly causal 3-bar FVG known at bar t close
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
            "bull_extreme": bull_extreme,
            "bear_extreme": bear_extreme,
            "bull_pool": bull_pool,
            "bear_pool": bear_pool,
            "bull_tier": bull_tier,
            "bear_tier": bear_tier,
            "bull_fvg": bull_fvg,
            "bear_fvg": bear_fvg,
            "fvg_prox": fvg_prox,
            "fvg_dist": fvg_dist,
            "fvg_size_atr": fvg_size_atr,
        },
        index=df.index,
    )


def generate_ict_micro_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    micro_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Causal ICT Sweep + FVG gated by Yang-Zhang Vol, BVC/VPIN, Kyle/Amihud & Osler Pools."""
    n = len(df)
    sig = empty_signal_frame(n)

    atr = math_df["atr"].to_numpy(dtype=np.float64)
    atr_pct = math_df["atr_pct"].to_numpy(dtype=np.float64)
    vol_ratio = math_df["vol_ratio_16_192"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    h1_dir = math_df["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in math_df else np.zeros(n)
    h4_dir = math_df["h4_ema50_dir"].to_numpy(dtype=np.float64) if "h4_ema50_dir" in math_df else np.zeros(n)

    yz_vol = micro_df["yz_vol_20"].to_numpy(dtype=np.float64)
    yz_ratio = micro_df["yz_ratio_20_192"].to_numpy(dtype=np.float64)
    bvc_imb = micro_df["bvc_imb"].to_numpy(dtype=np.float64)
    vpin = micro_df["vpin"].to_numpy(dtype=np.float64)
    kyle_ratio = micro_df["kyle_ratio"].to_numpy(dtype=np.float64)
    amihud_ratio = micro_df["amihud_ratio"].to_numpy(dtype=np.float64)

    ict = compute_ict_osler_sweeps(
        df,
        math_df,
        sweep_min_atr=float(cfg.get("sweep_min_atr", 0.10)),
        use_london_pool=bool(cfg.get("use_london_pool", False)),
        use_ny_pool=bool(cfg.get("use_ny_pool", False)),
        use_swings=bool(cfg.get("use_swings", True)),
        swing_lr=int(cfg.get("swing_lr", 3)),
        osler_round_step=float(cfg.get("osler_round_step", 0.0)),
    )

    session_mode = str(cfg.get("session_mode", "no_rollover"))
    htf_mode = str(cfg.get("htf_mode", "h1_h4"))
    fvg_min_atr = float(cfg.get("fvg_min_atr", 0.18))
    mss_window = int(cfg.get("mss_window", 4))
    fvg_ttl = int(cfg.get("fvg_ttl", 8))
    entry_frac = float(cfg.get("fvg_entry_frac", 0.50))
    rr = float(cfg.get("rr", 2.5))
    sl_buf_atr = float(cfg.get("sl_buf_atr", 0.20))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.16))
    min_atr_pct = float(cfg.get("min_atr_pct", 0.0))
    min_vol_ratio = float(cfg.get("min_vol_ratio", 0.0))
    min_yz_vol = float(cfg.get("min_yz_vol", 0.0))
    min_yz_ratio = float(cfg.get("min_yz_ratio", 0.0))
    min_bvc_disp = float(cfg.get("min_bvc_disp", -2.0))
    max_vpin = float(cfg.get("max_vpin", 999.0))
    min_kyle_ratio = float(cfg.get("min_kyle_ratio", 0.0))
    max_amihud_ratio = float(cfg.get("max_amihud_ratio", 999.0))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 64))

    sl_cfg = {
        "min_sl_dollars": float(cfg.get("min_sl_dollars", 1.5)),
        "max_sl_dollars": float(cfg.get("max_sl_dollars", 60.0)),
        "min_sl_atr": float(cfg.get("min_sl_atr", 1.0)),
        "max_sl_atr": float(cfg.get("max_sl_atr", 3.0)),
    }

    bull_sw = ict["bull_sweep"].to_numpy()
    bear_sw = ict["bear_sweep"].to_numpy()
    b_ext = ict["bull_extreme"].to_numpy()
    s_ext = ict["bear_extreme"].to_numpy()
    b_pool = ict["bull_pool"].to_numpy()
    s_pool = ict["bear_pool"].to_numpy()
    b_tier = ict["bull_tier"].to_numpy()
    s_tier = ict["bear_tier"].to_numpy()

    b_fvg = ict["bull_fvg"].to_numpy()
    s_fvg = ict["bear_fvg"].to_numpy()
    f_prox = ict["fvg_prox"].to_numpy()
    f_dist = ict["fvg_dist"].to_numpy()
    f_sz = ict["fvg_size_atr"].to_numpy()

    last_bull_t = -999
    last_bull_lo = np.nan
    last_bull_pool = ""
    last_bull_tier = 1
    last_bear_t = -999
    last_bear_hi = np.nan
    last_bear_pool = ""
    last_bear_tier = 1

    def _htf_ok(idx: int, direction: int) -> bool:
        if htf_mode == "none":
            return True
        if htf_mode == "h1":
            return h1_dir[idx] == 0 or h1_dir[idx] == direction
        if htf_mode == "h1_h4":
            return (h1_dir[idx] == 0 or h1_dir[idx] == direction) and (h4_dir[idx] == 0 or h4_dir[idx] == direction)
        return True

    warmup = 60
    for t in range(warmup, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        hr = int(hours[t])
        in_sess = _session_allowed(hr, session_mode)

        if bull_sw[t] and in_sess:
            last_bull_t = t
            last_bull_lo = b_ext[t]
            last_bull_pool = str(b_pool[t])
            last_bull_tier = int(b_tier[t])
        if bear_sw[t] and in_sess:
            last_bear_t = t
            last_bear_hi = s_ext[t]
            last_bear_pool = str(s_pool[t])
            last_bear_tier = int(s_tier[t])

        if not in_sess:
            continue

        # Spread & Volatility Gates (ATR / Yang-Zhang)
        if not np.isfinite(spr_atr[t]) or spr_atr[t] > max_spr_atr:
            continue
        if min_atr_pct > 0 and (not np.isfinite(atr_pct[t]) or atr_pct[t] < min_atr_pct):
            continue
        if min_vol_ratio > 0 and (not np.isfinite(vol_ratio[t]) or vol_ratio[t] < min_vol_ratio):
            continue
        if min_yz_vol > 0 and (not np.isfinite(yz_vol[t]) or yz_vol[t] < min_yz_vol):
            continue
        if min_yz_ratio > 0 and (not np.isfinite(yz_ratio[t]) or yz_ratio[t] < min_yz_ratio):
            continue

        # VPIN Toxicity Cap & Kyle/Amihud Illiquidity Gates
        if max_vpin < 10.0 and (not np.isfinite(vpin[t]) or vpin[t] > max_vpin):
            continue
        if min_kyle_ratio > 0 and (not np.isfinite(kyle_ratio[t]) or kyle_ratio[t] < min_kyle_ratio):
            continue
        if max_amihud_ratio < 100.0 and (not np.isfinite(amihud_ratio[t]) or amihud_ratio[t] > max_amihud_ratio):
            continue

        # Check causal 3-bar FVG displacement (impulse bar is t-1, confirmed at bar t close)
        if b_fvg[t] and f_sz[t] >= fvg_min_atr and (0 <= t - last_bull_t <= mss_window) and _htf_ok(t, 1):
            if min_bvc_disp > -1.5 and (not np.isfinite(bvc_imb[t - 1]) or bvc_imb[t - 1] < min_bvc_disp):
                continue
            lim = f_prox[t] - entry_frac * (f_prox[t] - f_dist[t])
            sl_px = last_bull_lo - sl_buf_atr * a
            sl_dist = lim - sl_px
            if _sl_bounds_ok(sl_dist, a, sl_cfg):
                sig.at[t, "sig_dir"] = 1
                sig.at[t, "entry_mode"] = "limit"
                sig.at[t, "entry_price"] = lim
                sig.at[t, "ttl_bars"] = fvg_ttl
                sig.at[t, "sl_price"] = sl_px
                sig.at[t, "tp_price"] = lim + rr * sl_dist
                sig.at[t, "risk_tier"] = last_bull_tier
                sig.at[t, "setup_tag"] = f"ICT_MICRO_{last_bull_pool}"
                sig.at[t, "be_r"] = be_r
                sig.at[t, "trail_start_r"] = trail_r
                sig.at[t, "max_hold_bars"] = max_hold
                last_bull_t = -999

        elif s_fvg[t] and f_sz[t] >= fvg_min_atr and (0 <= t - last_bear_t <= mss_window) and _htf_ok(t, -1):
            if min_bvc_disp > -1.5 and (not np.isfinite(bvc_imb[t - 1]) or (-bvc_imb[t - 1]) < min_bvc_disp):
                continue
            lim = f_prox[t] + entry_frac * (f_dist[t] - f_prox[t])
            sl_px = last_bear_hi + sl_buf_atr * a
            sl_dist = sl_px - lim
            if _sl_bounds_ok(sl_dist, a, sl_cfg):
                sig.at[t, "sig_dir"] = -1
                sig.at[t, "entry_mode"] = "limit"
                sig.at[t, "entry_price"] = lim
                sig.at[t, "ttl_bars"] = fvg_ttl
                sig.at[t, "sl_price"] = sl_px
                sig.at[t, "tp_price"] = lim - rr * sl_dist
                sig.at[t, "risk_tier"] = last_bear_tier
                sig.at[t, "setup_tag"] = f"ICT_MICRO_{last_bear_pool}"
                sig.at[t, "be_r"] = be_r
                sig.at[t, "trail_start_r"] = trail_r
                sig.at[t, "max_hold_bars"] = max_hold
                last_bear_t = -999

    return sig


def generate_comex_orb_rvol_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    micro_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Academic Opening Range Breakout + Same-Hour RVOL + BVC (Zarattini, Barbon & Aziz 2024 SSRN).

    Captures institutional breakout flow after empirical XM GOLD liquidity opens:
      - COMEX Open: 15:00 XM (15m OR bar = 15:00..15:15, breakout window 15:15..17:45)
      - Optional London Open: 09:00 XM (15m OR bar = 09:00..09:15, breakout window 09:15..11:45)
    Strictly causal: OR H/L recorded at opening bar close; first breakout bar closing beyond OR
    with Same-Hour RVOL >= min_rvol and directional BVC imbalance >= min_bvc emits market order
    for bar t+1 open. Exits strictly intraday via SL, TP, or max_hold_bars (zero rollover swap).
    """
    n = len(df)
    sig = empty_signal_frame(n)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hrs = math_df["hour"].to_numpy(dtype=np.int32)
    mns = math_df["minute"].to_numpy(dtype=np.int32)
    h1_dir = math_df["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in math_df else np.zeros(n)

    rvol = micro_df["rvol_20d"].to_numpy(dtype=np.float64)
    bvc_imb = micro_df["bvc_imb"].to_numpy(dtype=np.float64)
    yz_vol = micro_df["yz_vol_20"].to_numpy(dtype=np.float64)

    t_dt = pd.to_datetime(df["time"])
    sdays = (t_dt - pd.Timedelta(hours=1)).dt.normalize().to_numpy()

    sessions = list(cfg.get("orb_sessions", [("COMEX", 15, 18), ("LON", 9, 12)]))
    min_rvol = float(cfg.get("min_rvol", 1.15))
    min_bvc = float(cfg.get("min_bvc", 0.25))
    min_yz_vol = float(cfg.get("min_yz_vol", 0.0005))
    align_h1 = bool(cfg.get("align_h1", True))
    align_or_bar = bool(cfg.get("align_or_bar", True))
    sl_atr_mult = float(cfg.get("sl_atr_mult", 1.4))
    rr = float(cfg.get("rr", 2.2))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.16))
    max_hold = int(cfg.get("max_hold_bars", 16))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))

    sl_cfg = {
        "min_sl_dollars": float(cfg.get("min_sl_dollars", 1.5)),
        "max_sl_dollars": float(cfg.get("max_sl_dollars", 40.0)),
        "min_sl_atr": float(cfg.get("min_sl_atr", 0.8)),
        "max_sl_atr": float(cfg.get("max_sl_atr", 2.5)),
    }

    prev_day = None
    # Per-session state reset each XM server day
    or_state: Dict[str, Dict[str, Any]] = {}

    for t in range(60, n):
        d = sdays[t]
        if prev_day is None or d != prev_day:
            prev_day = d
            or_state = {
                lbl: {"ready": False, "fired": False, "hi": np.nan, "lo": np.nan, "dir": 0}
                for lbl, _, _ in sessions
            }

        hr = int(hrs[t])
        mn = int(mns[t])
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue

        for lbl, open_hr, end_hr in sessions:
            st = or_state[lbl]
            if hr == open_hr and mn == 0:
                st["hi"] = h[t]
                st["lo"] = l[t]
                st["dir"] = 1 if c[t] > o[t] else (-1 if c[t] < o[t] else 0)
                st["ready"] = True
                continue

            if not st["ready"] or st["fired"]:
                continue
            if not (open_hr <= hr < end_hr):
                continue

            if not np.isfinite(spr_atr[t]) or spr_atr[t] > max_spr_atr:
                continue
            if min_yz_vol > 0 and (not np.isfinite(yz_vol[t]) or yz_vol[t] < min_yz_vol):
                continue
            if not np.isfinite(rvol[t]) or rvol[t] < min_rvol:
                continue

            # Breakout check at bar t close
            direction = 0
            if c[t] > st["hi"] and c[t - 1] <= st["hi"]:
                if (not align_or_bar or st["dir"] >= 0) and np.isfinite(bvc_imb[t]) and bvc_imb[t] >= min_bvc:
                    if not align_h1 or h1_dir[t] == 0 or h1_dir[t] > 0:
                        direction = 1
            elif c[t] < st["lo"] and c[t - 1] >= st["lo"]:
                if (not align_or_bar or st["dir"] <= 0) and np.isfinite(bvc_imb[t]) and (-bvc_imb[t]) >= min_bvc:
                    if not align_h1 or h1_dir[t] == 0 or h1_dir[t] < 0:
                        direction = -1

            if direction != 0:
                sl_dist = sl_atr_mult * a
                if _sl_bounds_ok(sl_dist, a, sl_cfg):
                    sl_px = (c[t] - sl_dist) if direction == 1 else (c[t] + sl_dist)
                    tp_px = (c[t] + rr * sl_dist) if direction == 1 else (c[t] - rr * sl_dist)
                    sig.at[t, "sig_dir"] = direction
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = tp_px
                    sig.at[t, "risk_tier"] = 2 if (rvol[t] >= min_rvol * 1.25) else 1
                    sig.at[t, "setup_tag"] = f"ORB_{lbl}_RVOL"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold
                    st["fired"] = True
                    break

    return sig


def generate_baltussen_imom_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    micro_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Academic Intraday Momentum IMOM (Gao et al. 2018 JFE; Baltussen et al. 2021 JFE).

    Computes Rest-of-Day return r_ROD = ln(C[t_dec] / C_prev_day_close) up to COMEX/NY overlap
    decision bar (default 15:00 XM), volatility-scaled by causal Yang-Zhang volatility:
      imom_z = r_ROD / (yz_vol_192 * sqrt(bars_in_day))
    When |imom_z| >= min_imom_z (and optional RVOL/BVC/HTF confirmation holds), enters at t_dec+1
    open in sign(r_ROD) direction with scale-free ATR SL and intraday exit before rollover.
    """
    n = len(df)
    sig = empty_signal_frame(n)

    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hrs = math_df["hour"].to_numpy(dtype=np.int32)
    mns = math_df["minute"].to_numpy(dtype=np.int32)
    h1_dir = math_df["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in math_df else np.zeros(n)

    yz_vol_20 = micro_df["yz_vol_20"].to_numpy(dtype=np.float64)
    yz_vol_192 = micro_df["yz_vol_192"].to_numpy(dtype=np.float64)
    rvol = micro_df["rvol_20d"].to_numpy(dtype=np.float64)
    bvc_imb = micro_df["bvc_imb"].to_numpy(dtype=np.float64)

    t_dt = pd.to_datetime(df["time"])
    sdays = (t_dt - pd.Timedelta(hours=1)).dt.normalize().to_numpy()

    dec_hour = int(cfg.get("decision_hour", 15))
    dec_min = int(cfg.get("decision_minute", 0))
    min_imom_z = float(cfg.get("min_imom_z", 0.65))
    min_rvol = float(cfg.get("min_rvol", 0.90))
    min_bvc = float(cfg.get("min_bvc", 0.0))
    min_yz_vol = float(cfg.get("min_yz_vol", 0.0005))
    align_h1 = bool(cfg.get("align_h1", False))
    sl_atr_mult = float(cfg.get("sl_atr_mult", 1.4))
    rr = float(cfg.get("rr", 2.0))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.16))
    max_hold = int(cfg.get("max_hold_bars", 18))
    be_r = float(cfg.get("be_r", np.nan))
    trail_r = float(cfg.get("trail_start_r", np.nan))

    sl_cfg = {
        "min_sl_dollars": float(cfg.get("min_sl_dollars", 1.5)),
        "max_sl_dollars": float(cfg.get("max_sl_dollars", 40.0)),
        "min_sl_atr": float(cfg.get("min_sl_atr", 0.8)),
        "max_sl_atr": float(cfg.get("max_sl_atr", 2.5)),
    }

    prev_day = None
    prev_day_close = np.nan
    bars_in_day = 0

    for t in range(n):
        d = sdays[t]
        if prev_day is None or d != prev_day:
            if prev_day is not None and t > 0:
                prev_day_close = c[t - 1]
            prev_day = d
            bars_in_day = 1
        else:
            bars_in_day += 1

        if t < 200 or not np.isfinite(prev_day_close) or prev_day_close <= 0:
            continue
        if int(hrs[t]) != dec_hour or int(mns[t]) != dec_min:
            continue

        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if not np.isfinite(spr_atr[t]) or spr_atr[t] > max_spr_atr:
            continue
        if not np.isfinite(yz_vol_192[t]) or yz_vol_192[t] <= 0:
            continue
        if min_yz_vol > 0 and (not np.isfinite(yz_vol_20[t]) or yz_vol_20[t] < min_yz_vol):
            continue
        if min_rvol > 0 and (not np.isfinite(rvol[t]) or rvol[t] < min_rvol):
            continue

        r_rod = float(np.log(c[t] / prev_day_close))
        imom_z = r_rod / (yz_vol_192[t] * np.sqrt(float(max(1, bars_in_day))))
        if abs(imom_z) < min_imom_z:
            continue

        direction = 1 if imom_z > 0 else -1
        if min_bvc > 0 and (not np.isfinite(bvc_imb[t]) or (direction * bvc_imb[t]) < min_bvc):
            continue
        if align_h1 and h1_dir[t] != 0 and h1_dir[t] != direction:
            continue

        sl_dist = sl_atr_mult * a
        if not _sl_bounds_ok(sl_dist, a, sl_cfg):
            continue

        sl_px = (c[t] - sl_dist) if direction == 1 else (c[t] + sl_dist)
        tp_px = (c[t] + rr * sl_dist) if direction == 1 else (c[t] - rr * sl_dist)
        sig.at[t, "sig_dir"] = direction
        sig.at[t, "entry_mode"] = "market"
        sig.at[t, "entry_price"] = c[t]
        sig.at[t, "ttl_bars"] = 1
        sig.at[t, "sl_price"] = sl_px
        sig.at[t, "tp_price"] = tp_px
        sig.at[t, "risk_tier"] = 2 if abs(imom_z) >= (min_imom_z * 1.5) else 1
        sig.at[t, "setup_tag"] = "BALT_IMOM"
        sig.at[t, "be_r"] = be_r
        sig.at[t, "trail_start_r"] = trail_r
        sig.at[t, "max_hold_bars"] = max_hold

    return sig


# ---------------------------------------------------------------------------
# Multi-Sleeve Risk-Capped GOLD Portfolio Simulator (Parity with backtest_engine)
# ---------------------------------------------------------------------------

def run_multisleeve_gold_portfolio(
    df: pd.DataFrame,
    sleeve_signals: Dict[str, pd.DataFrame],
    eval_mask: np.ndarray,
    cost: CostProfile = COST_PROFILES["RAW_15"],
    acct: AccountProfile = ACCOUNT_PROFILES["USD_1000"],
    rcfg: RiskThrottleConfig = PORTFOLIO_RCFG,
    n_trials_dsr: int = N_COMBINED_DSR,
) -> Dict[str, Any]:
    """Conservative multi-sleeve GOLD bar-by-bar portfolio simulator.

    Enforces exact parity with research.sniper_v5.backtest_engine.run_backtest:
      - Signals emitted at bar t close fill strictly at bar t+1+.
      - Independent pending order slot per sleeve so limit orders (ICT FVG) and market
        orders (ORB/IMOM) do not overwrite one another.
      - Shared portfolio equity, shared Gentle DD Throttle, shared max_open_risk_pct <= 3.0%,
        shared daily_loss_stop_pct = -4.5%, strict limit crossing, SL-before-TP, same-bar
        limit TP blocked, Wednesday 3x swap.
      - Tracks per-sleeve realized daily PnL and trade breakdown for correlation audit.
    """
    n = len(df)
    sleeve_names = list(sleeve_signals.keys())
    if len(sleeve_names) == 0:
        raise ValueError("sleeve_signals must contain at least one sleeve")

    times = pd.to_datetime(df["time"])
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    spread_pts = df["spread"].to_numpy(dtype=np.float64) if "spread" in df else np.full(n, 30.0)

    sdays = (times - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    weekdays = (times - pd.Timedelta(hours=1)).dt.weekday.to_numpy(dtype=np.int32)

    s_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    for sname, sig in sleeve_signals.items():
        s_arrays[sname] = {
            "dir": sig["sig_dir"].to_numpy(dtype=np.int8),
            "mode": sig["entry_mode"].to_numpy(),
            "px": sig["entry_price"].to_numpy(dtype=np.float64),
            "ttl": sig["ttl_bars"].to_numpy(dtype=np.int32),
            "sl": sig["sl_price"].to_numpy(dtype=np.float64),
            "tp": sig["tp_price"].to_numpy(dtype=np.float64),
            "tier": sig["risk_tier"].to_numpy(dtype=np.int8),
            "tag": sig["setup_tag"].to_numpy(),
            "be": sig["be_r"].to_numpy(dtype=np.float64),
            "tr": sig["trail_start_r"].to_numpy(dtype=np.float64),
            "mh": sig["max_hold_bars"].to_numpy(dtype=np.int32),
        }

    equity = acct.start_equity
    peak_equity = equity
    halted = False
    halt_events = 0
    day_start_eq = equity
    day_realized_pnl = 0.0
    prev_day = None
    prev_weekday = -1

    pending_map: Dict[str, Optional[_PendingOrder]] = {sn: None for sn in sleeve_names}
    open_positions: List[Tuple[str, _OpenPos]] = []
    trades: List[Dict[str, Any]] = []
    daily_eq: Dict[pd.Timestamp, float] = {}
    sleeve_daily_pnl: Dict[str, Dict[pd.Timestamp, float]] = {sn: {} for sn in sleeve_names}

    eval_indices = np.where(eval_mask)[0]
    if len(eval_indices) == 0:
        return {"error": "empty_eval_mask", "trades": 0}
    start_i = int(eval_indices[0])
    end_i = int(eval_indices[-1])
    slip = _slip_px(cost)

    def _close_pos(sname: str, pos: _OpenPos, exit_bar: int, exit_px: float, reason: str) -> None:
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

        ex_day = pd.Timestamp(sdays[exit_bar])
        sleeve_daily_pnl[sname][ex_day] = sleeve_daily_pnl[sname].get(ex_day, 0.0) + pnl

        trades.append(
            {
                "sleeve": sname,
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

        if prev_day is None or cur_day != prev_day:
            if prev_day is not None and open_positions:
                swap_mult = 3.0 if prev_weekday == cost.triple_swap_weekday else 1.0
                for _, pos in open_positions:
                    rate = cost.swap_long_per_lot if pos.direction == 1 else cost.swap_short_per_lot
                    pos.swap_accum += rate * pos.lot * swap_mult
            prev_day = cur_day
            day_start_eq = equity
            day_realized_pnl = 0.0
        prev_weekday = cur_wd

        if not in_eval:
            for sn in sleeve_names:
                pending_map[sn] = None
            if open_positions:
                for sn, pos in list(open_positions):
                    exit_px = (c[i] - slip) if pos.direction == 1 else (c[i] + spr_px + slip)
                    _close_pos(sn, pos, i, exit_px, "SPLIT_END")
                open_positions.clear()
            continue

        # 1. Check pending order fills per sleeve
        filled_this_bar: List[_OpenPos] = []
        for sn in sleeve_names:
            pending = pending_map[sn]
            if pending is None:
                continue
            if i > pending.expires_bar or halted:
                pending_map[sn] = None
                continue

            dd_now = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
            dd_mult = compute_dd_throttle_mult(dd_now, rcfg)
            daily_loss_hit = (day_realized_pnl / max(day_start_eq, 1e-9)) <= rcfg.daily_loss_stop_pct

            if dd_mult > 0 and not daily_loss_hit:
                fill_px: Optional[float] = None
                if pending.entry_mode == "market":
                    fill_px = (o[i] + spr_px + slip) if pending.direction == 1 else (o[i] - slip)
                else:
                    lim = pending.limit_price
                    if pending.direction == 1:
                        if l[i] + spr_px < lim:
                            fill_px = (o[i] + spr_px + slip) if (o[i] + spr_px <= lim) else (lim + slip)
                    else:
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
                    open_risk_used = sum(p.risk_cash for _, p in open_positions) / max(equity, 1e-9)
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
                            open_positions.append((sn, pos))
                            filled_this_bar.append(pos)
                    elif pending.entry_mode == "limit":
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
                            _close_pos(sn, pos_gap, i, exit_gap, "GAP_FILL_SL")
                    pending_map[sn] = None
            elif pending.entry_mode == "limit":
                lim = pending.limit_price
                crossed = (l[i] + spr_px < lim) if pending.direction == 1 else (h[i] > lim)
                if crossed:
                    pending_map[sn] = None
            if pending_map[sn] is not None and pending_map[sn].entry_mode == "market":
                pending_map[sn] = None

        # 2. Check open positions SL / TP / Time exits (SL ALWAYS BEFORE TP!)
        still_open: List[Tuple[str, _OpenPos]] = []
        for sn, pos in open_positions:
            is_new_limit = (pos in filled_this_bar) and (pos.entry_mode == "limit")
            closed = False
            if pos.direction == 1:
                if o[i] <= pos.sl_price and pos.entry_bar < i:
                    _close_pos(sn, pos, i, o[i] - slip, "GAP_SL")
                    closed = True
                elif l[i] <= pos.sl_price:
                    _close_pos(sn, pos, i, pos.sl_price - slip, "SL")
                    closed = True
                elif (not is_new_limit) and h[i] >= pos.tp_price:
                    _close_pos(sn, pos, i, pos.tp_price - slip, "TP")
                    closed = True
            else:
                if o[i] + spr_px >= pos.sl_price and pos.entry_bar < i:
                    _close_pos(sn, pos, i, o[i] + spr_px + slip, "GAP_SL")
                    closed = True
                elif h[i] + spr_px >= pos.sl_price:
                    _close_pos(sn, pos, i, pos.sl_price + slip, "SL")
                    closed = True
                elif (not is_new_limit) and (l[i] + spr_px <= pos.tp_price):
                    _close_pos(sn, pos, i, pos.tp_price + slip, "TP")
                    closed = True

            if not closed and pos.max_hold_bars > 0 and (i - pos.entry_bar) >= pos.max_hold_bars:
                exit_px = (c[i] - slip) if pos.direction == 1 else (c[i] + spr_px + slip)
                _close_pos(sn, pos, i, exit_px, "TIME_EXIT")
                closed = True

            if not closed:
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
                still_open.append((sn, pos))
        open_positions = still_open

        # Mark daily MTM equity at bar close
        mtm = equity
        for _, pos in open_positions:
            if pos.direction == 1:
                mtm += (c[i] - pos.entry_price) * pos.lot * acct.contract_mult + pos.swap_accum
            else:
                mtm += (pos.entry_price - (c[i] + spr_px)) * pos.lot * acct.contract_mult + pos.swap_accum
        daily_eq[pd.Timestamp(cur_day)] = mtm

        # 3. Enqueue new causal signals at bar i close (for bar i+1+)
        if not halted:
            for sn in sleeve_names:
                arr = s_arrays[sn]
                d = int(arr["dir"][i])
                if d != 0:
                    ttl = max(1, int(arr["ttl"][i]))
                    mode = str(arr["mode"][i]) or "market"
                    pending_map[sn] = _PendingOrder(
                        direction=d,
                        entry_mode=mode,
                        limit_price=float(arr["px"][i]),
                        sl_price=float(arr["sl"][i]),
                        tp_price=float(arr["tp"][i]),
                        risk_tier=int(arr["tier"][i]),
                        setup_tag=str(arr["tag"][i]),
                        be_r=float(arr["be"][i]),
                        trail_start_r=float(arr["tr"][i]),
                        max_hold_bars=int(arr["mh"][i]),
                        expires_bar=i + (1 if mode == "market" else ttl),
                        signal_bar=i,
                    )

    if open_positions:
        spr_end = _spread_px_at(spread_pts, end_i, cost)
        for sn, pos in list(open_positions):
            exit_px = (c[end_i] - slip) if pos.direction == 1 else (c[end_i] + spr_end + slip)
            _close_pos(sn, pos, end_i, exit_px, "END_OF_EVAL")
        open_positions.clear()
        daily_eq[pd.Timestamp(sdays[end_i])] = equity

    summary = summarize_backtest(
        trades=trades,
        daily_eq=daily_eq,
        start_equity=acct.start_equity,
        start_time=times.iloc[start_i],
        end_time=times.iloc[end_i],
        halted=halted,
        n_trials_dsr=n_trials_dsr,
    )

    # Per-sleeve trade breakdown & pairwise daily realized PnL correlation
    all_days = sorted(daily_eq.keys())
    sleeve_breakdown: Dict[str, Dict[str, Any]] = {}
    tdf = pd.DataFrame(trades) if trades else pd.DataFrame()
    for sn in sleeve_names:
        if len(tdf) > 0:
            sub = tdf[tdf["sleeve"] == sn]
        else:
            sub = pd.DataFrame()
        if len(sub) > 0:
            p = sub["pnl"].to_numpy(dtype=np.float64)
            wp, lp = p[p > 0].sum(), -p[p <= 0].sum()
            pf_s = float(wp / lp) if lp > 0 else (99.0 if wp > 0 else 0.0)
            sleeve_breakdown[sn] = {
                "trades": int(len(sub)),
                "trades_per_day": round(float(len(sub) / max(1, len(all_days))), 3),
                "pf": round(pf_s, 3),
                "net_pnl": round(float(p.sum()), 2),
                "wr_pct": round(float((p > 0).mean() * 100.0), 1),
            }
        else:
            sleeve_breakdown[sn] = {"trades": 0, "trades_per_day": 0.0, "pf": 0.0, "net_pnl": 0.0, "wr_pct": 0.0}

    pair_corr: Dict[str, float] = {}
    if len(sleeve_names) >= 2 and len(all_days) > 5:
        pnl_df = pd.DataFrame(
            {sn: [sleeve_daily_pnl[sn].get(d, 0.0) for d in all_days] for sn in sleeve_names},
            index=all_days,
        )
        cmat = pnl_df.corr()
        for a_idx in range(len(sleeve_names)):
            for b_idx in range(a_idx + 1, len(sleeve_names)):
                sa, sb = sleeve_names[a_idx], sleeve_names[b_idx]
                val = cmat.loc[sa, sb]
                pair_corr[f"{sa}_vs_{sb}"] = round(float(val), 4) if np.isfinite(val) else 0.0

    summary["sleeve_breakdown"] = sleeve_breakdown
    summary["sleeve_daily_pnl_corr"] = pair_corr
    return summary


# ---------------------------------------------------------------------------
# Pre-Registered 16-Trial Matrix (GOLD M15)
# ---------------------------------------------------------------------------

def _t04_base_cfg() -> Dict[str, Any]:
    """Exact Round 9 verified survivor T04_VOL_ATR09_VR75 config."""
    return {
        "sweep_min_atr": 0.10,
        "use_swings": True,
        "swing_lr": 3,
        "session_mode": "no_rollover",
        "htf_mode": "h1_h4",
        "fvg_min_atr": 0.18,
        "mss_window": 4,
        "fvg_ttl": 8,
        "fvg_entry_frac": 0.50,
        "min_sl_atr": 1.0,
        "max_sl_atr": 3.0,
        "min_sl_dollars": 1.5,
        "max_sl_dollars": 60.0,
        "max_spread_atr": 0.16,
        "rr": 2.5,
        "use_london_pool": False,
        "use_ny_pool": False,
        "min_atr_pct": 0.0009,
        "min_vol_ratio": 0.75,
        "osler_round_step": 0.0,
    }


def _orb_default_cfg() -> Dict[str, Any]:
    """Academic COMEX + London ORB + Same-Hour RVOL + BVC (Zarattini et al. 2024)."""
    return {
        "orb_sessions": [("COMEX", 15, 18), ("LON", 9, 12)],
        "min_rvol": 1.15,
        "min_bvc": 0.25,
        "min_yz_vol": 0.00050,
        "align_h1": True,
        "align_or_bar": True,
        "sl_atr_mult": 1.4,
        "rr": 2.2,
        "max_spread_atr": 0.16,
        "max_hold_bars": 16,
    }


def _imom_default_cfg() -> Dict[str, Any]:
    """Academic Baltussen-Gao Intraday Momentum at COMEX Open (2018/2021)."""
    return {
        "decision_hour": 15,
        "decision_minute": 0,
        "min_imom_z": 0.65,
        "min_rvol": 0.90,
        "min_bvc": 0.10,
        "min_yz_vol": 0.00050,
        "align_h1": False,
        "sl_atr_mult": 1.4,
        "rr": 2.0,
        "max_spread_atr": 0.16,
        "max_hold_bars": 18,
    }


def get_preregistered_trials() -> List[Tuple[str, str, Dict[str, Any]]]:
    """Return exact 16 pre-registered Track 3 configurations across all 4 academic axes."""
    t04 = _t04_base_cfg()
    t04_no_atr_gate = {**t04, "min_atr_pct": 0.0, "min_vol_ratio": 0.0}
    orb = _orb_default_cfg()
    imom = _imom_default_cfg()

    ict_micro_fusion = {
        **t04_no_atr_gate,
        "min_yz_vol": 0.00055,
        "min_yz_ratio": 0.75,
        "osler_round_step": 25.0,
        "min_bvc_disp": 0.20,
        "max_vpin": 0.40,
    }

    return [
        # 1. Exact Round 9 Survivor Anchor
        ("T01_ANCHOR_T04", "Anchor", {"kind": "ict_micro", "cfg": dict(t04)}),
        # 2-4. Axis 1: Causal Rolling Yang-Zhang Volatility (Yang & Zhang 2000)
        ("T02_YZ_GATE_STD", "YangZhang", {
            "kind": "ict_micro",
            "cfg": {**t04_no_atr_gate, "min_yz_vol": 0.00055, "min_yz_ratio": 0.75},
        }),
        ("T03_YZ_GATE_STRICT", "YangZhang", {
            "kind": "ict_micro",
            "cfg": {**t04_no_atr_gate, "min_yz_vol": 0.00060, "min_yz_ratio": 0.80, "max_spread_atr": 0.15},
        }),
        ("T04_YZ_MS_FREQ", "YangZhang", {
            "kind": "ict_micro",
            "cfg": {
                **t04_no_atr_gate,
                "use_london_pool": True,
                "use_ny_pool": True,
                "fvg_entry_frac": 0.35,
                "fvg_ttl": 10,
                "min_yz_vol": 0.00055,
                "min_yz_ratio": 0.75,
            },
        }),
        # 5-8. Axis 2: BVC + VPIN (ELO 2012) & Kyle Lambda (1985) / Amihud (2002)
        ("T05_T04_BVC_DISP", "BVC_VPIN", {
            "kind": "ict_micro",
            "cfg": {**t04, "min_bvc_disp": 0.25},
        }),
        ("T06_T04_VPIN_GUARD", "BVC_VPIN", {
            "kind": "ict_micro",
            "cfg": {**t04, "max_vpin": 0.40},
        }),
        ("T07_YZ_BVC_VPIN_KYLE", "BVC_VPIN", {
            "kind": "ict_micro",
            "cfg": {
                **t04_no_atr_gate,
                "min_yz_vol": 0.00055,
                "min_yz_ratio": 0.75,
                "min_bvc_disp": 0.20,
                "max_vpin": 0.40,
                "min_kyle_ratio": 0.80,
                "max_amihud_ratio": 1.60,
            },
        }),
        ("T08_MS_MICRO_FREQ", "BVC_VPIN", {
            "kind": "ict_micro",
            "cfg": {
                **t04_no_atr_gate,
                "use_london_pool": True,
                "use_ny_pool": True,
                "htf_mode": "h1",
                "fvg_entry_frac": 0.35,
                "fvg_min_atr": 0.15,
                "mss_window": 5,
                "fvg_ttl": 10,
                "min_yz_vol": 0.00050,
                "min_bvc_disp": 0.25,
                "max_vpin": 0.40,
            },
        }),
        # 9-11. Axis 3: Carol Osler (2003/2005) Round-Number ($25 / $50) Liquidity Pools
        ("T09_T04_OSLER_R50", "OslerPool", {
            "kind": "ict_micro",
            "cfg": {**t04, "osler_round_step": 50.0},
        }),
        ("T10_T04_OSLER_R25", "OslerPool", {
            "kind": "ict_micro",
            "cfg": {**t04, "osler_round_step": 25.0},
        }),
        ("T11_OSLER25_YZ_MICRO", "OslerPool", {
            "kind": "ict_micro",
            "cfg": dict(ict_micro_fusion),
        }),
        # 12-16. Axis 4: Multi-Mechanism GOLD Portfolio Fusion (ORB+RVOL & Baltussen IMOM)
        ("T12_SLEEVE_ORB_RVOL", "SleeveDiag", {
            "kind": "comex_orb",
            "cfg": dict(orb),
        }),
        ("T13_SLEEVE_BALT_IMOM", "SleeveDiag", {
            "kind": "balt_imom",
            "cfg": dict(imom),
        }),
        ("T14_PORT_T04_ORB", "PortFusion", {
            "kind": "portfolio",
            "sleeves": {
                "ICT_T04": {"kind": "ict_micro", "cfg": dict(t04)},
                "ORB_RVOL": {"kind": "comex_orb", "cfg": dict(orb)},
            },
        }),
        ("T15_PORT_T04_IMOM", "PortFusion", {
            "kind": "portfolio",
            "sleeves": {
                "ICT_T04": {"kind": "ict_micro", "cfg": dict(t04)},
                "BALT_IMOM": {"kind": "balt_imom", "cfg": dict(imom)},
            },
        }),
        ("T16_PORT_TRIPLE_FUSE", "PortFusion", {
            "kind": "portfolio",
            "sleeves": {
                "ICT_MICRO": {"kind": "ict_micro", "cfg": dict(ict_micro_fusion)},
                "ORB_RVOL": {"kind": "comex_orb", "cfg": dict(orb)},
                "BALT_IMOM": {"kind": "balt_imom", "cfg": dict(imom)},
            },
        }),
    ]


def build_trial_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    micro_df: pd.DataFrame,
    spec_cfg: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    """Build dict of sleeve_name -> causal signal DataFrame for a trial spec."""
    kind = spec_cfg["kind"]
    if kind == "ict_micro":
        return {"ICT_MICRO": generate_ict_micro_signals(df, math_df, micro_df, spec_cfg["cfg"])}
    if kind == "comex_orb":
        return {"ORB_RVOL": generate_comex_orb_rvol_signals(df, math_df, micro_df, spec_cfg["cfg"])}
    if kind == "balt_imom":
        return {"BALT_IMOM": generate_baltussen_imom_signals(df, math_df, micro_df, spec_cfg["cfg"])}
    if kind == "portfolio":
        out: Dict[str, pd.DataFrame] = {}
        for sname, sc in spec_cfg["sleeves"].items():
            sub_kind = sc["kind"]
            if sub_kind == "ict_micro":
                out[sname] = generate_ict_micro_signals(df, math_df, micro_df, sc["cfg"])
            elif sub_kind == "comex_orb":
                out[sname] = generate_comex_orb_rvol_signals(df, math_df, micro_df, sc["cfg"])
            elif sub_kind == "balt_imom":
                out[sname] = generate_baltussen_imom_signals(df, math_df, micro_df, sc["cfg"])
            else:
                raise ValueError(f"Unknown sub-sleeve kind: {sub_kind}")
        return out
    raise ValueError(f"Unknown trial kind: {kind}")


def _risk_cfg_for_spec(spec_cfg: Dict[str, Any], unhalted: bool = False) -> RiskThrottleConfig:
    if spec_cfg["kind"] == "portfolio":
        return PORTFOLIO_RCFG_UNHALTED if unhalted else PORTFOLIO_RCFG
    return SAFER_RCFG_UNHALTED if unhalted else SAFER_RCFG


# ---------------------------------------------------------------------------
# Prefix-Invariance, Formula-Fidelity & Simulator-Parity Self-Check
# ---------------------------------------------------------------------------

def verify_prefix_invariance() -> Dict[str, Any]:
    """Verify zero lookahead, Yang-Zhang parity, and simulator invariants on synthetic bars."""
    rng = np.random.default_rng(202652)
    n = 960  # 10 days of M15 bars so RVOL (min_days=5) & IMOM (t>=200) activate
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.0015, size=n)
    close = 2350.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 2350.0
    high = np.maximum(open_, close) + rng.uniform(0.5, 4.0, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.5, 4.0, size=n)
    df_full = pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(500, 3000, size=n),
            "spread": rng.integers(12, 28, size=n),
            "h1_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
            "h4_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
            "d1_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
        }
    )

    # 1. Yang-Zhang parity against core/quant_math/volatility_garch.py
    yz20_full = compute_rolling_yang_zhang_volatility(df_full, window=20)
    yz_max_diff = 0.0
    for idx in (80, 300, 650, 959):
        ref = compute_yang_zhang_volatility(df_full.iloc[: idx + 1], window=20)
        diff = abs(ref - round(float(yz20_full.iloc[idx]), 5))
        yz_max_diff = max(yz_max_diff, diff)
        assert diff <= 1e-5, f"Yang-Zhang parity failed at {idx}: ref={ref} vs ours={yz20_full.iloc[idx]}"

    # 2. Prefix-invariance for all Track 3 features & signal generators
    v_bucket_fixed = 2500.0
    m_full = compute_quant_math_layer(df_full)
    mic_full = compute_microstructure_feature_layer(df_full, m_full, v_bucket=v_bucket_fixed)
    sw_full = compute_ict_osler_sweeps(df_full, m_full, sweep_min_atr=0.05, use_london_pool=True, use_ny_pool=True, osler_round_step=25.0)

    ict_cfg = {
        **_t04_base_cfg(),
        "min_atr_pct": 0.0,
        "min_vol_ratio": 0.0,
        "sweep_min_atr": 0.05,
        "fvg_min_atr": 0.10,
        "max_spread_atr": 0.30,
        "min_yz_vol": 0.0003,
        "min_yz_ratio": 0.40,
        "min_bvc_disp": 0.05,
        "max_vpin": 0.80,
        "osler_round_step": 25.0,
    }
    orb_cfg = {**_orb_default_cfg(), "min_rvol": 0.80, "min_bvc": 0.05, "min_yz_vol": 0.0003, "max_spread_atr": 0.30}
    imom_cfg = {**_imom_default_cfg(), "min_imom_z": 0.25, "min_rvol": 0.50, "min_bvc": 0.0, "min_yz_vol": 0.0003, "max_spread_atr": 0.30}

    sig_ict_full = generate_ict_micro_signals(df_full, m_full, mic_full, ict_cfg)
    sig_orb_full = generate_comex_orb_rvol_signals(df_full, m_full, mic_full, orb_cfg)
    sig_imom_full = generate_baltussen_imom_signals(df_full, m_full, mic_full, imom_cfg)

    checked_indices = [320, 580, 760, 959]
    for k in checked_indices:
        sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
        m_sub = compute_quant_math_layer(sub)
        mic_sub = compute_microstructure_feature_layer(sub, m_sub, v_bucket=v_bucket_fixed)
        sw_sub = compute_ict_osler_sweeps(sub, m_sub, sweep_min_atr=0.05, use_london_pool=True, use_ny_pool=True, osler_round_step=25.0)
        sig_ict_sub = generate_ict_micro_signals(sub, m_sub, mic_sub, ict_cfg)
        sig_orb_sub = generate_comex_orb_rvol_signals(sub, m_sub, mic_sub, orb_cfg)
        sig_imom_sub = generate_baltussen_imom_signals(sub, m_sub, mic_sub, imom_cfg)

        for col in ("yz_vol_20", "yz_vol_192", "yz_ratio_20_192", "bvc_imb", "vpin", "kyle_lambda", "kyle_ratio", "amihud", "amihud_ratio", "rvol_20d"):
            a, b = mic_sub.loc[k, col], mic_full.loc[k, col]
            if pd.isna(a) and pd.isna(b):
                continue
            assert abs(float(a) - float(b)) < 1e-9, f"Micro feature {col} leaked at k={k}: {a} vs {b}"

        for col in ("bull_sweep", "bear_sweep", "bull_pool", "bear_pool", "bull_fvg", "bear_fvg"):
            assert sw_sub.loc[k, col] == sw_full.loc[k, col], f"Sweep {col} leaked at k={k}"

        for name, sf, ss in (("ICT_MICRO", sig_ict_full, sig_ict_sub), ("ORB_RVOL", sig_orb_full, sig_orb_sub), ("BALT_IMOM", sig_imom_full, sig_imom_sub)):
            for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "setup_tag"):
                a, b = ss.loc[k, col], sf.loc[k, col]
                if isinstance(a, (float, np.floating)) and np.isnan(a) and np.isnan(b):
                    continue
                assert a == b or (isinstance(a, (float, np.floating)) and abs(float(a) - float(b)) < 1e-9), (
                    f"{name}.{col} leaked at k={k}: {a} vs {b}"
                )

    # 3. 1-Sleeve simulator exact parity with research.sniper_v5.backtest_engine.run_backtest
    mask_all = np.ones(n, dtype=bool)
    r_ref = run_backtest(df_full, sig_orb_full, mask_all, cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR)
    r_port = run_multisleeve_gold_portfolio(df_full, {"ORB_RVOL": sig_orb_full}, mask_all, cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR)
    assert r_ref["trades"] == r_port["trades"], f"1-sleeve parity trades mismatch: {r_ref['trades']} vs {r_port['trades']}"
    assert abs(r_ref["end_eq"] - r_port["end_eq"]) < 1e-6, f"1-sleeve parity end_eq mismatch: {r_ref['end_eq']} vs {r_port['end_eq']}"

    return {
        "passed": True,
        "checked_indices": checked_indices,
        "yang_zhang_core_parity_max_diff": round(yz_max_diff, 8),
        "single_sleeve_engine_parity": True,
        "signals_generated": {
            "ict_micro": int((sig_ict_full["sig_dir"] != 0).sum()),
            "comex_orb": int((sig_orb_full["sig_dir"] != 0).sum()),
            "balt_imom": int((sig_imom_full["sig_dir"] != 0).sum()),
        },
    }


# ---------------------------------------------------------------------------
# Helpers & Phase 1 / Phase 2 Pipeline
# ---------------------------------------------------------------------------

def _strip(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "daily_returns"}


def _compute_standalone_sleeve_corr(
    df: pd.DataFrame,
    sleeve_sigs: Dict[str, pd.DataFrame],
    eval_mask: np.ndarray,
    cost: CostProfile,
    acct: AccountProfile,
) -> Dict[str, float]:
    """Pairwise Pearson correlation of standalone sleeve daily equity returns."""
    names = list(sleeve_sigs.keys())
    if len(names) < 2:
        return {}
    rets: Dict[str, pd.Series] = {}
    for sn in names:
        r = run_backtest(df, sleeve_sigs[sn], eval_mask, cost=cost, acct=acct, rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR)
        rets[sn] = r["daily_returns"]
    rdf = pd.DataFrame(rets).fillna(0.0)
    if len(rdf) < 5:
        return {}
    cmat = rdf.corr()
    out: Dict[str, float] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            sa, sb = names[i], names[j]
            v = cmat.loc[sa, sb]
            out[f"{sa}_vs_{sb}"] = round(float(v), 4) if np.isfinite(v) else 0.0
    return out


def _score_design_val(rec: Dict[str, Any], cost_key: str = "RAW_15") -> float:
    """Rank strictly from Design + Val metrics (NO 2026 Holdout touched)."""
    tr = rec["metrics"][cost_key]["train"]
    va = rec["metrics"][cost_key]["val"]
    if tr["trades"] < 40 or va["trades"] < 25:
        return -999.0 + va["trades"] * 0.01
    if tr["pf"] < 1.00 or va["pf"] < 1.00:
        return -50.0 + min(tr["pf"], va["pf"])
    min_pf = min(float(tr["pf"]), float(va["pf"]))
    mean_cal = 0.5 * (float(tr["calmar"]) + float(va["calmar"]))
    dd_pen = (
        max(0.0, abs(float(tr["max_dd_pct"])) - 18.0) * 0.15
        + max(0.0, abs(float(va["max_dd_pct"])) - 18.0) * 0.15
    )
    freq_bonus = 0.60 * min(float(va["trades_per_day"]), 1.0)
    return 2.0 * (min_pf - 1.0) + 0.35 * mean_cal + freq_bonus - dd_pen


def _print_dv_row(r: Dict[str, Any]) -> None:
    tr = r["metrics"]["RAW_15"]["train"]
    va = r["metrics"]["RAW_15"]["val"]
    st = r["metrics"]["STD_XM"]["val"]
    corr_str = ""
    if tr.get("sleeve_daily_pnl_corr"):
        corr_str = " | corr=" + ",".join(f"{k}:{v:+.2f}" for k, v in tr["sleeve_daily_pnl_corr"].items())
    print(
        f"{r['id']:22s} | {r['axis']:10s} | "
        f"TR: PF={tr['pf']:4.2f} Ret={tr['total_ret_pct']:+5.1f}% DD={tr['max_dd_pct']:+5.1f}% n={tr['trades']:3d} ({tr['trades_per_day']:.2f}/d) | "
        f"VAL: PF={va['pf']:4.2f} Ret={va['total_ret_pct']:+5.1f}% DD={va['max_dd_pct']:+5.1f}% Cal={va['calmar']:+5.2f} n={va['trades']:3d} ({va['trades_per_day']:.2f}/d) | "
        f"STD VAL PF={st['pf']:4.2f} | sc={r['score_dv']:+5.2f}{corr_str}"
    )


def run_phase1() -> Dict[str, Any]:
    """Execute <= 16 pre-registered trials on Design + Val with holdout_unlocked=False."""
    t0 = time.time()
    print("=== TRACK 3 PREFIX-INVARIANCE & FORMULA-FIDELITY SELF-CHECK ===")
    pi_res = verify_prefix_invariance()
    print("Self-check:", json.dumps(pi_res))

    print("\n=== PHASE 1: DESIGN + VAL ONLY (holdout_unlocked=False) ===")
    df_m15, val_mask = load_dataset("M15", split="val", holdout_unlocked=False, include_htf=True)
    _, tr_sub_mask = load_dataset("M15", split="train", holdout_unlocked=False, include_htf=False)
    train_mask = np.zeros(len(df_m15), dtype=bool)
    train_mask[: len(tr_sub_mask)] = tr_sub_mask

    # Calibrate VPIN V_bucket STRICTLY on Train (<= 2025-02-28)
    cal = calibrate_vpin_bucket_train_only(df_m15.loc[train_mask].reset_index(drop=True), n_buckets_per_day=50)
    v_bucket = float(cal["v_bucket"])
    print("Train-only VPIN calibration:", json.dumps(cal))

    math_m15 = compute_quant_math_layer(df_m15)
    micro_m15 = compute_microstructure_feature_layer(df_m15, math_m15, v_bucket=v_bucket)

    specs = get_preregistered_trials()
    assert len(specs) <= N_TRACK_BUDGET, f"Exceeded {N_TRACK_BUDGET} trial budget!"

    acct = ACCOUNT_PROFILES["USD_1000"]
    trials: List[Dict[str, Any]] = []
    for tid, axis, spec_cfg in specs:
        sleeve_sigs = build_trial_signals(df_m15, math_m15, micro_m15, spec_cfg)
        rc = _risk_cfg_for_spec(spec_cfg, unhalted=False)
        metrics: Dict[str, Any] = {}
        for cost_key in ("RAW_15", "STD_XM"):
            cost = COST_PROFILES[cost_key]
            tr_res = _strip(run_multisleeve_gold_portfolio(df_m15, sleeve_sigs, train_mask, cost=cost, acct=acct, rcfg=rc, n_trials_dsr=N_COMBINED_DSR))
            va_res = _strip(run_multisleeve_gold_portfolio(df_m15, sleeve_sigs, val_mask, cost=cost, acct=acct, rcfg=rc, n_trials_dsr=N_COMBINED_DSR))
            metrics[cost_key] = {"train": tr_res, "val": va_res}

        standalone_corr: Dict[str, Any] = {}
        if len(sleeve_sigs) >= 2:
            standalone_corr = {
                "train_raw15": _compute_standalone_sleeve_corr(df_m15, sleeve_sigs, train_mask, COST_PROFILES["RAW_15"], acct),
                "val_raw15": _compute_standalone_sleeve_corr(df_m15, sleeve_sigs, val_mask, COST_PROFILES["RAW_15"], acct),
            }

        rec = {
            "id": tid,
            "axis": axis,
            "spec_cfg": spec_cfg,
            "metrics": metrics,
            "standalone_sleeve_daily_ret_corr": standalone_corr,
        }
        rec["score_dv"] = round(_score_design_val(rec, "RAW_15"), 4)
        trials.append(rec)
        _print_dv_row(rec)

    ranked = sorted(trials, key=lambda r: r["score_dv"], reverse=True)
    frozen_top2 = [ranked[0]["id"], ranked[1]["id"]]
    print(f"\nFrozen Top 2 strictly from Design+Val: {frozen_top2}")

    payload: Dict[str, Any] = {
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "track": "track3_ict_microstructure",
        "prefix_invariance": pi_res,
        "calibration_train_only": cal,
        "n_trials_track": len(trials),
        "n_trials_budget": N_TRACK_BUDGET,
        "n_combined_dsr": N_COMBINED_DSR,
        "holdout_unlocked": False,
        "risk_profile": {
            "single_sleeve": "2.0% A+ / 1.0% B | max_open_risk=3.0% | daily_stop=-4.5% | Gentle DD Throttle 1.0/0.75/0.50/Halt -25%",
            "portfolio_fusion": "1.5% A+ / 1.0% B | max_open_risk=3.0% | daily_stop=-4.5% | Gentle DD Throttle 1.0/0.75/0.50/Halt -25%",
        },
        "ranked_design_val_ids": [r["id"] for r in ranked],
        "frozen_top2_ids": frozen_top2,
        "trials": trials,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Saved Phase 1 Design+Val results to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def _build_full_masks(df: pd.DataFrame, max_holdout_time: str = "2026-11-23 23:59:59") -> Dict[str, np.ndarray]:
    t = pd.to_datetime(df["time"])
    tr = (t <= pd.Timestamp(TRAIN_END)).to_numpy(dtype=bool)
    va = ((t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END))).to_numpy(dtype=bool)
    ho = ((t >= pd.Timestamp(HOLDOUT_START)) & (t <= pd.Timestamp(max_holdout_time))).to_numpy(dtype=bool)
    e1 = ((t >= pd.Timestamp(EMBARGO_1_START)) & (t <= pd.Timestamp(EMBARGO_1_END))).to_numpy(dtype=bool)
    e2 = ((t >= pd.Timestamp(EMBARGO_2_START)) & (t <= pd.Timestamp(EMBARGO_2_END))).to_numpy(dtype=bool)
    full = (~(e1 | e2)) & (t <= pd.Timestamp(max_holdout_time)).to_numpy(dtype=bool)
    return {"train": tr, "val": va, "holdout": ho, "full": full}


def _plateau_grid(spec_cfg: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Generate +-20% parameter plateau perturbations around a frozen trial spec."""
    grid: List[Tuple[str, Dict[str, Any]]] = [("base", copy.deepcopy(spec_cfg))]
    kind = spec_cfg["kind"]
    perturb_keys = (
        "fvg_min_atr",
        "max_spread_atr",
        "min_sl_atr",
        "rr",
        "min_atr_pct",
        "min_vol_ratio",
        "min_yz_vol",
        "min_yz_ratio",
        "min_bvc_disp",
        "max_vpin",
        "min_kyle_ratio",
        "max_amihud_ratio",
        "min_rvol",
        "min_bvc",
        "min_imom_z",
        "sl_atr_mult",
    )
    if kind != "portfolio":
        base_c = spec_cfg["cfg"]
        for key in perturb_keys:
            val = base_c.get(key)
            if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0 or not np.isfinite(val):
                continue
            for mult_lbl, mult in (("-20%", 0.8), ("+20%", 1.2)):
                c = copy.deepcopy(spec_cfg)
                c["cfg"][key] = round(float(val) * mult, 5)
                grid.append((f"{key}{mult_lbl}", c))
    else:
        # Perturb core continuous thresholds per sleeve in the fused portfolio
        for sname, sc in spec_cfg["sleeves"].items():
            sub_keys = ("rr", "fvg_min_atr", "min_yz_vol", "min_atr_pct", "min_rvol", "min_imom_z", "sl_atr_mult")
            for key in sub_keys:
                val = sc["cfg"].get(key)
                if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0 or not np.isfinite(val):
                    continue
                for mult_lbl, mult in (("-20%", 0.8), ("+20%", 1.2)):
                    c = copy.deepcopy(spec_cfg)
                    c["sleeves"][sname]["cfg"][key] = round(float(val) * mult, 5)
                    grid.append((f"{sname}.{key}{mult_lbl}", c))
    return grid


def run_phase2() -> Dict[str, Any]:
    """Unlock Blind 2026 Holdout ONCE for the top 2 frozen Design+Val candidates."""
    t0 = time.time()
    if not OUT_PATH.exists():
        raise FileNotFoundError(f"Phase 1 output not found at {OUT_PATH}; run --phase phase1 first.")
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    frozen_ids: List[str] = payload["frozen_top2_ids"]
    trial_map = {t["id"]: t for t in payload["trials"]}
    v_bucket_p1 = float(payload["calibration_train_only"]["v_bucket"])

    print(f"\n=== PHASE 2: ONE-TIME BLIND 2026 HOLDOUT UNLOCK FOR {frozen_ids} ===")
    df_full, _ = load_dataset("M15", split="full", holdout_unlocked=True, include_htf=True)
    masks = _build_full_masks(df_full)

    # Verify V_bucket calibration strictly on Train rows matches Phase 1 verbatim (zero Val/HO leakage!)
    cal_check = calibrate_vpin_bucket_train_only(df_full.loc[masks["train"]].reset_index(drop=True), n_buckets_per_day=50)
    assert abs(float(cal_check["v_bucket"]) - v_bucket_p1) < 1e-6, (
        f"Train V_bucket mismatch between Phase 1 ({v_bucket_p1}) and Phase 2 ({cal_check['v_bucket']})"
    )

    math_full = compute_quant_math_layer(df_full)
    micro_full = compute_microstructure_feature_layer(df_full, math_full, v_bucket=v_bucket_p1)

    frozen_audit: Dict[str, Any] = {}
    plateau_audit: Dict[str, List[Dict[str, Any]]] = {}

    for cid in frozen_ids:
        spec_cfg = trial_map[cid]["spec_cfg"]
        rc_halted = _risk_cfg_for_spec(spec_cfg, unhalted=False)
        rc_unhalted = _risk_cfg_for_spec(spec_cfg, unhalted=True)
        combos = [
            ("USD_RAW_15", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], rc_halted),
            ("USD_RAW_UNHALTED", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], rc_unhalted),
            ("USD_STD_XM", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["STD_XM"], rc_halted),
            ("USD_RAW_STRESS_1_5X", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_STRESS_1_5X"], rc_halted),
            ("CENT_RAW_15", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["RAW_15"], rc_halted),
            ("CENT_STD_XM", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["STD_XM"], rc_halted),
        ]

        sleeve_sigs = build_trial_signals(df_full, math_full, micro_full, spec_cfg)
        res_block: Dict[str, Any] = {"spec_cfg": spec_cfg}
        for label, acct, cost, rc in combos:
            sp_out = {}
            for sp_name in ("train", "val", "holdout", "full"):
                r = run_multisleeve_gold_portfolio(
                    df_full,
                    sleeve_sigs,
                    masks[sp_name],
                    cost=cost,
                    acct=acct,
                    rcfg=rc,
                    n_trials_dsr=N_COMBINED_DSR,
                )
                sp_out[sp_name] = _strip(r)
            res_block[label] = sp_out

        if len(sleeve_sigs) >= 2:
            res_block["standalone_sleeve_daily_ret_corr"] = {
                sp_name: _compute_standalone_sleeve_corr(
                    df_full, sleeve_sigs, masks[sp_name], COST_PROFILES["RAW_15"], ACCOUNT_PROFILES["USD_1000"]
                )
                for sp_name in ("train", "val", "holdout", "full")
            }

        frozen_audit[cid] = res_block

        h_raw = res_block["USD_RAW_15"]["holdout"]
        h_std = res_block["USD_STD_XM"]["holdout"]
        h_str = res_block["USD_RAW_STRESS_1_5X"]["holdout"]
        c_raw = res_block["CENT_RAW_15"]["holdout"]
        c_std = res_block["CENT_STD_XM"]["holdout"]
        f_unh = res_block["USD_RAW_UNHALTED"]["full"]
        print(
            f"{cid:22s} | HO26 RAW: PF={h_raw['pf']:4.2f} Ret={h_raw['total_ret_pct']:+5.1f}% DD={h_raw['max_dd_pct']:+5.1f}% n={h_raw['trades']:3d} ({h_raw['trades_per_day']:.2f}/d) p={h_raw['p_boot']:.4f} | "
            f"STD PF={h_std['pf']:4.2f} | 1.5x PF={h_str['pf']:4.2f} | CENT_RAW PF={c_raw['pf']:4.2f} | CENT_STD PF={c_std['pf']:4.2f} | "
            f"UNHALT FULL: PF={f_unh['pf']:4.2f} CAGR={f_unh['cagr_pct']:+5.1f}% DD={f_unh['max_dd_pct']:+5.1f}% Cal={f_unh['calmar']:+4.2f} n={f_unh['trades']:3d} ({f_unh['trades_per_day']:.2f}/d) DSR48={f_unh['dsr']:.4f}"
        )
        if f_unh.get("sleeve_daily_pnl_corr"):
            print("  Full Unh sleeve daily PnL corr:", f_unh["sleeve_daily_pnl_corr"])
        if res_block.get("standalone_sleeve_daily_ret_corr"):
            print("  Full standalone sleeve daily ret corr:", res_block["standalone_sleeve_daily_ret_corr"]["full"])

        # +-20% Parameter Plateau
        p_rows: List[Dict[str, Any]] = []
        for pname, pcfg in _plateau_grid(spec_cfg):
            psigs = build_trial_signals(df_full, math_full, micro_full, pcfg)
            rv = _strip(run_multisleeve_gold_portfolio(df_full, psigs, masks["val"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rc_halted, n_trials_dsr=N_COMBINED_DSR))
            rh = _strip(run_multisleeve_gold_portfolio(df_full, psigs, masks["holdout"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rc_halted, n_trials_dsr=N_COMBINED_DSR))
            rf = _strip(run_multisleeve_gold_portfolio(df_full, psigs, masks["full"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rc_unhalted, n_trials_dsr=N_COMBINED_DSR))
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
        "v_bucket_parity_verified": True,
        "frozen_candidates": frozen_audit,
        "parameter_plateau": plateau_audit,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved complete Track 3 audit to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sniper v5.2 Track 3: Causal ICT + Academic Microstructure & Multi-Mechanism GOLD Portfolio Fusion"
    )
    parser.add_argument("--phase", choices=("phase1", "phase2"), default="phase1")
    args = parser.parse_args()
    if args.phase == "phase1":
        run_phase1()
    else:
        run_phase2()


if __name__ == "__main__":
    main()
