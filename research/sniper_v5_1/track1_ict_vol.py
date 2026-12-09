"""Sniper v5.1 Track 1: Causal ICT Multi-Session Liquidity + Volatility Gate Research.

Builds on Round 8's best plateau survivor M15_E3_FVGCE_SL5_H1 (Val PF 1.50, HO26 PF 1.22,
Unhalted Full PF 1.10, Train 2022-23 PF 0.71, 0.16-0.19 tr/d) by testing <= 16 pre-registered
trials across three causal levers:
  1. Causal Volatility / ATR-Floor & Microstructure Gate (atr_pct, vol_ratio_16_192,
     spread_atr <= 0.12..0.18) + scale-free ATR SL bounds (removing the fixed $5 floor
     that broke 2022-23 low-ATR bars).
  2. Multi-Session Liquidity Pools (Asian 01-08, London 09-12, NY 15-18, PDH/PDL,
     Causal Swings; proximal vs 35% vs 50% CE FVG) to lift frequency toward 0.4-1.5 tr/day.
  3. Safer 1.0%-1.5% risk (2.0% A+ / 1.0% B with Gentle DD Throttle 1.0/0.75/0.50/Halt -25%)
     + Chandelier Trail (>= +2.5R) vs fixed 2.5R/3.0R TP.

Strict Blind Vault Protocol:
  - Phase 1 (--phase phase1): runs ONLY on Design (<= 2025-02-28) + Val (2025-03-08..2025-12-31)
    with holdout_unlocked=False, and freezes top 2 candidates strictly from Design+Val.
  - Phase 2 (--phase phase2): unlocks Blind 2026 Holdout (2026-01-08..2026-11-23) ONCE for
    the frozen top 2 candidates, reporting USD_RAW_15, USD_RAW_UNHALTED, USD_STD_XM,
    USD_RAW_STRESS_1_5X, CENT_RAW_15, CENT_STD_XM, Parameter Plateau (+-20%), Bootstrap p,
    and Honest DSR(N_combined=48).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    _session_allowed,
    _sl_bounds_ok,
    apply_math_regime_gate,
    compute_quant_math_layer,
    detect_causal_swings,
    empty_signal_frame,
    generate_ict_signals,
)
from research.sniper_v5.data_loader import load_dataset

OUT_PATH = ROOT / "data" / "multi_asset" / "sniper_v5_1_track1_ict.json"
N_TRACK_BUDGET = 16
N_COMBINED_DSR = 48  # Combined pre-registered trial count across all 3 v5.1 tracks (16 * 3)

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
# New Causal Primitives (Track 1)
# ---------------------------------------------------------------------------

def compute_multisession_liquidity_sweeps(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    sweep_min_atr: float = 0.10,
    use_london_pool: bool = True,
    use_ny_pool: bool = True,
    use_swings: bool = True,
    swing_lr: int = 3,
) -> pd.DataFrame:
    """Strictly causal multi-session liquidity sweep + 3-bar FVG detector.

    Pools tracked strictly bar-by-bar using only 0..t:
      - Asian H/L (01:00..08:00 XM server time, active >= 08:00 once >= 4 bars formed)
      - London H/L (09:00..12:00 XM server time, active >= 12:00 once >= 4 bars formed)
      - NY H/L (15:00..18:00 XM server time, active >= 18:00 same day + prev_ny for next day)
      - PDH / PDL (completed prior XM server day High/Low)
      - Causal Swings (pivot at t - swing_lr confirmed strictly at bar t)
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

        # Bullish SSL sweeps (evaluated independently so major pools mark one-shot cleanly)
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


def generate_ict_vol_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Generate causal Multi-Session ICT Sweep + FVG signals with Volatility/ATR-Floor Gate."""
    if cfg.get("use_legacy_v5", False):
        sig = generate_ict_signals(df, math_df, cfg)
        mcfg = {
            "math_align_h1": bool(cfg.get("math_align_h1", True)),
            "math_max_spread_atr": float(cfg.get("max_spread_atr", 0.30)),
        }
        return apply_math_regime_gate(sig, math_df, mcfg)

    n = len(df)
    sig = empty_signal_frame(n)

    atr = math_df["atr"].to_numpy(dtype=np.float64)
    atr_pct = math_df["atr_pct"].to_numpy(dtype=np.float64)
    vol_ratio = math_df["vol_ratio_16_192"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    h1_dir = math_df["h1_ema50_dir"].to_numpy(dtype=np.float64) if "h1_ema50_dir" in math_df else np.zeros(n)
    h4_dir = math_df["h4_ema50_dir"].to_numpy(dtype=np.float64) if "h4_ema50_dir" in math_df else np.zeros(n)
    d1_dir = math_df["d1_ema50_dir"].to_numpy(dtype=np.float64) if "d1_ema50_dir" in math_df else np.zeros(n)

    ict = compute_multisession_liquidity_sweeps(
        df,
        math_df,
        sweep_min_atr=float(cfg.get("sweep_min_atr", 0.10)),
        use_london_pool=bool(cfg.get("use_london_pool", True)),
        use_ny_pool=bool(cfg.get("use_ny_pool", True)),
        use_swings=bool(cfg.get("use_swings", True)),
        swing_lr=int(cfg.get("swing_lr", 3)),
    )

    session_mode = str(cfg.get("session_mode", "no_rollover"))
    htf_mode = str(cfg.get("htf_mode", "h1_h4"))  # h1 | h1_h4 | h1_d1 | none
    fvg_min_atr = float(cfg.get("fvg_min_atr", 0.18))
    mss_window = int(cfg.get("mss_window", 4))
    fvg_ttl = int(cfg.get("fvg_ttl", 8))
    entry_frac = float(cfg.get("fvg_entry_frac", 0.50))  # 0.0=proximal, 0.35=shallow, 0.50=CE
    rr = float(cfg.get("rr", 2.5))
    sl_buf_atr = float(cfg.get("sl_buf_atr", 0.20))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.16))
    min_atr_pct = float(cfg.get("min_atr_pct", 0.0))
    min_vol_ratio = float(cfg.get("min_vol_ratio", 0.0))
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
        if htf_mode == "h1_d1":
            return (h1_dir[idx] == 0 or h1_dir[idx] == direction) and (d1_dir[idx] == 0 or d1_dir[idx] == direction)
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

        # Causal Volatility / ATR-Floor / Spread Gate
        if not np.isfinite(spr_atr[t]) or spr_atr[t] > max_spr_atr:
            continue
        if min_atr_pct > 0 and (not np.isfinite(atr_pct[t]) or atr_pct[t] < min_atr_pct):
            continue
        if min_vol_ratio > 0 and (not np.isfinite(vol_ratio[t]) or vol_ratio[t] < min_vol_ratio):
            continue

        if b_fvg[t] and f_sz[t] >= fvg_min_atr and (0 <= t - last_bull_t <= mss_window) and _htf_ok(t, 1):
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
                sig.at[t, "setup_tag"] = f"ICT_VOL_{last_bull_pool}"
                sig.at[t, "be_r"] = be_r
                sig.at[t, "trail_start_r"] = trail_r
                sig.at[t, "max_hold_bars"] = max_hold
                last_bull_t = -999

        elif s_fvg[t] and f_sz[t] >= fvg_min_atr and (0 <= t - last_bear_t <= mss_window) and _htf_ok(t, -1):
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
                sig.at[t, "setup_tag"] = f"ICT_VOL_{last_bear_pool}"
                sig.at[t, "be_r"] = be_r
                sig.at[t, "trail_start_r"] = trail_r
                sig.at[t, "max_hold_bars"] = max_hold
                last_bear_t = -999

    return sig


# ---------------------------------------------------------------------------
# Prefix-Invariance Self-Check
# ---------------------------------------------------------------------------

def verify_prefix_invariance() -> Dict[str, Any]:
    """Verify zero lookahead on synthetic bars for all new Track 1 primitives."""
    rng = np.random.default_rng(202612)
    n = 420
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.0014, size=n)
    close = 2350.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 2350.0
    high = np.maximum(open_, close) + rng.uniform(0.4, 3.5, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.4, 3.5, size=n)
    df_full = pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(300, 1800, size=n),
            "spread": rng.integers(15, 35, size=n),
            "h1_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
            "h4_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
            "d1_ema50_dir": np.where(np.arange(n) >= 60, 1.0, 0.0),
        }
    )
    m_full = compute_quant_math_layer(df_full)
    sw_full = compute_multisession_liquidity_sweeps(df_full, m_full, sweep_min_atr=0.05, swing_lr=3)
    cfg_test = {
        "sweep_min_atr": 0.05,
        "use_london_pool": True,
        "use_ny_pool": True,
        "use_swings": True,
        "swing_lr": 3,
        "session_mode": "no_rollover",
        "htf_mode": "h1_h4",
        "fvg_min_atr": 0.10,
        "mss_window": 5,
        "fvg_ttl": 10,
        "fvg_entry_frac": 0.50,
        "rr": 2.5,
        "min_sl_atr": 0.8,
        "max_sl_atr": 3.0,
        "max_spread_atr": 0.30,
        "min_atr_pct": 0.0005,
        "min_vol_ratio": 0.50,
    }
    sig_full = generate_ict_vol_signals(df_full, m_full, cfg_test)

    checked_indices = [180, 250, 330, 419]
    for k in checked_indices:
        df_sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
        m_sub = compute_quant_math_layer(df_sub)
        sw_sub = compute_multisession_liquidity_sweeps(df_sub, m_sub, sweep_min_atr=0.05, swing_lr=3)
        sig_sub = generate_ict_vol_signals(df_sub, m_sub, cfg_test)

        for col in ("bull_sweep", "bear_sweep", "bull_pool", "bear_pool", "bull_fvg", "bear_fvg", "fvg_prox", "fvg_dist"):
            a, b = sw_sub.loc[k, col], sw_full.loc[k, col]
            if isinstance(a, (float, np.floating)) and np.isnan(a) and np.isnan(b):
                continue
            assert a == b or (isinstance(a, (float, np.floating)) and abs(float(a) - float(b)) < 1e-9), (
                f"Prefix-invariance failure in sweeps.{col} at k={k}: {a} vs {b}"
            )
        for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "risk_tier", "setup_tag"):
            a, b = sig_sub.loc[k, col], sig_full.loc[k, col]
            if isinstance(a, (float, np.floating)) and np.isnan(a) and np.isnan(b):
                continue
            assert a == b or (isinstance(a, (float, np.floating)) and abs(float(a) - float(b)) < 1e-9), (
                f"Prefix-invariance failure in signals.{col} at k={k}: {a} vs {b}"
            )

    return {"passed": True, "checked_indices": checked_indices, "signals_generated": int((sig_full["sig_dir"] != 0).sum())}


# ---------------------------------------------------------------------------
# Pre-Registered 16-Trial Matrix
# ---------------------------------------------------------------------------

def get_preregistered_trials() -> List[Tuple[str, str, Dict[str, Any]]]:
    """Return exact 16 pre-registered Track 1 configurations."""
    base_ms = {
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
    }
    return [
        # 1-2: Anchor & scale-free SL fix
        ("T01_BASE_E3_SAFE", "Anchor", {
            "use_legacy_v5": True, "sweep_min_atr": 0.12, "use_swings": True, "swing_lr": 4,
            "entry_style": "sweep_fvg_retest", "fvg_min_atr": 0.20, "fvg_ce_50": True,
            "session_mode": "london_ny", "rr": 3.0, "min_sl_dollars": 5.0,
            "math_align_h1": True, "max_spread_atr": 0.30,
        }),
        ("T02_SCALEFREE_SL1_H1", "VolGate", {
            "use_legacy_v5": True, "sweep_min_atr": 0.12, "use_swings": True, "swing_lr": 4,
            "entry_style": "sweep_fvg_retest", "fvg_min_atr": 0.20, "fvg_ce_50": True,
            "session_mode": "london_ny", "rr": 3.0, "min_sl_dollars": 1.5, "max_sl_dollars": 60.0,
            "min_sl_atr": 1.0, "max_sl_atr": 3.0, "math_align_h1": True, "max_spread_atr": 0.16,
        }),
        # 3-7: Causal Volatility / ATR-Floor & Spread Gate
        ("T03_CORE_H1H4_SPR14", "VolGate", {
            **base_ms, "use_london_pool": False, "use_ny_pool": False, "max_spread_atr": 0.14, "rr": 2.5,
        }),
        ("T04_VOL_ATR09_VR75", "VolGate", {
            **base_ms, "use_london_pool": False, "use_ny_pool": False, "min_atr_pct": 0.0009, "min_vol_ratio": 0.75, "max_spread_atr": 0.16, "rr": 2.5,
        }),
        ("T05_VOL_ATR11_VR85", "VolGate", {
            **base_ms, "use_london_pool": False, "use_ny_pool": False, "min_atr_pct": 0.0011, "min_vol_ratio": 0.85, "max_spread_atr": 0.15, "rr": 2.5,
        }),
        ("T06_VOL_VR90_SPR16", "VolGate", {
            **base_ms, "use_london_pool": False, "use_ny_pool": False, "min_vol_ratio": 0.90, "max_spread_atr": 0.16, "rr": 2.5,
        }),
        ("T07_VOL_ATR10_SPR12", "VolGate", {
            **base_ms, "use_london_pool": False, "use_ny_pool": False, "min_atr_pct": 0.0010, "max_spread_atr": 0.12, "rr": 3.0,
        }),
        # 8-13: Multi-Session Liquidity Pools + Proximal vs 35% vs 50% CE FVG (frequency lift)
        ("T08_MS_CE_H1H4_R25", "MultiSess", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "fvg_entry_frac": 0.50, "rr": 2.5,
        }),
        ("T09_MS_CE_H1H4_R30", "MultiSess", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "fvg_entry_frac": 0.50, "rr": 3.0,
        }),
        ("T10_MS_PROX_H1H4_R25", "MultiSess", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "fvg_entry_frac": 0.00, "rr": 2.5,
        }),
        ("T11_MS_35CE_FREQ", "MultiSess", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "fvg_entry_frac": 0.35, "fvg_min_atr": 0.15, "mss_window": 5, "fvg_ttl": 10, "rr": 2.5,
        }),
        ("T12_MS_CE_H1_FREQ", "MultiSess", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "htf_mode": "h1", "fvg_entry_frac": 0.50, "fvg_min_atr": 0.14, "mss_window": 5, "fvg_ttl": 10, "rr": 2.5,
        }),
        ("T13_MS_PROX_H1_FREQ", "MultiSess", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "htf_mode": "h1", "fvg_entry_frac": 0.00, "fvg_min_atr": 0.14, "mss_window": 5, "fvg_ttl": 10, "min_vol_ratio": 0.75, "rr": 2.5,
        }),
        # 14-16: Chandelier Trail (>= +2.5R) vs Fixed TP
        ("T14_MS_CHAND_T25_R45", "Chandelier", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "fvg_entry_frac": 0.50, "rr": 4.5, "trail_start_r": 2.5, "be_r": np.nan,
        }),
        ("T15_CORE_CHAND_T25_R45", "Chandelier", {
            **base_ms, "use_london_pool": False, "use_ny_pool": False, "fvg_entry_frac": 0.50, "rr": 4.5, "trail_start_r": 2.5, "be_r": 1.5,
        }),
        ("T16_MS_VOL_CHAND_HYB", "Chandelier", {
            **base_ms, "use_london_pool": True, "use_ny_pool": True, "min_atr_pct": 0.0009, "min_vol_ratio": 0.75, "max_spread_atr": 0.15, "rr": 4.0, "trail_start_r": 2.5, "be_r": np.nan,
        }),
    ]


def _strip(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "daily_returns"}


def _score_design_val(rec: Dict[str, Any], cost_key: str = "RAW_15") -> float:
    """Rank strictly from Design + Val metrics (NO 2026 touched).

    Penalizes candidates with Train PF < 1.00 or tiny sample sizes; rewards balanced
    min(Train PF, Val PF), Val/Train Calmar, and higher trade frequency.
    """
    tr = rec["metrics"][cost_key]["train"]
    va = rec["metrics"][cost_key]["val"]
    if tr["trades"] < 40 or va["trades"] < 30:
        return -999.0 + va["trades"] * 0.01
    if tr["pf"] < 1.00 or va["pf"] < 1.00:
        return -50.0 + min(tr["pf"], va["pf"])
    min_pf = min(float(tr["pf"]), float(va["pf"]))
    mean_cal = 0.5 * (float(tr["calmar"]) + float(va["calmar"]))
    freq_bonus = 0.5 * min(float(va["trades_per_day"]), 1.0)
    return 2.0 * (min_pf - 1.0) + 0.35 * mean_cal + freq_bonus


def _print_dv_row(r: Dict[str, Any]) -> None:
    tr = r["metrics"]["RAW_15"]["train"]
    va = r["metrics"]["RAW_15"]["val"]
    st = r["metrics"]["STD_XM"]["val"]
    print(
        f"{r['id']:22s} | {r['axis']:10s} | "
        f"TR: PF={tr['pf']:4.2f} Ret={tr['total_ret_pct']:+5.1f}% DD={tr['max_dd_pct']:+5.1f}% n={tr['trades']:3d} ({tr['trades_per_day']:.2f}/d) | "
        f"VAL: PF={va['pf']:4.2f} Ret={va['total_ret_pct']:+5.1f}% DD={va['max_dd_pct']:+5.1f}% Cal={va['calmar']:+5.2f} n={va['trades']:3d} ({va['trades_per_day']:.2f}/d) | "
        f"STD VAL PF={st['pf']:4.2f}"
    )


def run_phase1() -> Dict[str, Any]:
    """Execute <= 16 pre-registered trials on Design + Val with holdout_unlocked=False."""
    t0 = time.time()
    print("=== TRACK 1 PREFIX-INVARIANCE SELF-CHECK ===")
    pi_res = verify_prefix_invariance()
    print("Prefix-invariance check:", pi_res)

    print("\n=== PHASE 1: DESIGN + VAL ONLY (holdout_unlocked=False) ===")
    df_m15, val_mask = load_dataset("M15", split="val", holdout_unlocked=False, include_htf=True)
    _, tr_sub_mask = load_dataset("M15", split="train", holdout_unlocked=False, include_htf=False)
    train_mask = np.zeros(len(df_m15), dtype=bool)
    train_mask[: len(tr_sub_mask)] = tr_sub_mask
    math_m15 = compute_quant_math_layer(df_m15)

    specs = get_preregistered_trials()
    assert len(specs) <= N_TRACK_BUDGET, f"Exceeded {N_TRACK_BUDGET} trial cap!"

    acct = ACCOUNT_PROFILES["USD_1000"]
    trials: List[Dict[str, Any]] = []
    for tid, axis, cfg in specs:
        sig = generate_ict_vol_signals(df_m15, math_m15, cfg)
        metrics: Dict[str, Any] = {}
        for cost_key in ("RAW_15", "STD_XM"):
            cost = COST_PROFILES[cost_key]
            tr_res = _strip(run_backtest(df_m15, sig, train_mask, cost=cost, acct=acct, rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            va_res = _strip(run_backtest(df_m15, sig, val_mask, cost=cost, acct=acct, rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            metrics[cost_key] = {"train": tr_res, "val": va_res}
        rec = {"id": tid, "axis": axis, "cfg": cfg, "metrics": metrics}
        rec["score_dv"] = round(_score_design_val(rec, "RAW_15"), 4)
        trials.append(rec)
        _print_dv_row(rec)

    ranked = sorted(trials, key=lambda r: r["score_dv"], reverse=True)
    frozen_top2 = [ranked[0]["id"], ranked[1]["id"]]
    print(f"\nFrozen Top 2 strictly from Design+Val: {frozen_top2}")

    payload: Dict[str, Any] = {
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "track": "track1_ict_vol",
        "prefix_invariance": pi_res,
        "n_trials_track": len(trials),
        "n_trials_budget": N_TRACK_BUDGET,
        "n_combined_dsr": N_COMBINED_DSR,
        "holdout_unlocked": False,
        "risk_profile": {
            "base_risk_aplus": SAFER_RCFG.base_risk_aplus,
            "base_risk_b": SAFER_RCFG.base_risk_b,
            "dd_throttle": "1.0 / 0.75 (-10%) / 0.50 (-16%) / Halt (-25%)",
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


def _plateau_grid(cid: str, base_cfg: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Generate +-20% parameter plateau perturbations around a frozen candidate."""
    grid: List[Tuple[str, Dict[str, Any]]] = [("base", dict(base_cfg))]
    for key in ("fvg_min_atr", "max_spread_atr", "min_sl_atr", "rr", "min_vol_ratio", "min_atr_pct"):
        val = base_cfg.get(key)
        if val is None or not isinstance(val, (int, float)) or val <= 0 or not np.isfinite(val):
            continue
        for mult_lbl, mult in (("-20%", 0.8), ("+20%", 1.2)):
            c = dict(base_cfg)
            c[key] = round(float(val) * mult, 5)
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

    print(f"\n=== PHASE 2: ONE-TIME BLIND 2026 HOLDOUT UNLOCK FOR {frozen_ids} ===")
    df_full, _ = load_dataset("M15", split="full", holdout_unlocked=True, include_htf=True)
    math_full = compute_quant_math_layer(df_full)
    masks = _build_full_masks(df_full)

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
        cfg = trial_map[cid]["cfg"]
        sig = generate_ict_vol_signals(df_full, math_full, cfg)
        res_block: Dict[str, Any] = {"cfg": cfg}
        for label, acct, cost, rc in combos:
            sp_out = {}
            for sp_name in ("train", "val", "holdout", "full"):
                r = run_backtest(df_full, sig, masks[sp_name], cost=cost, acct=acct, rcfg=rc, n_trials_dsr=N_COMBINED_DSR)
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
            f"{cid:22s} | HO26 RAW: PF={h_raw['pf']:4.2f} Ret={h_raw['total_ret_pct']:+5.1f}% DD={h_raw['max_dd_pct']:+5.1f}% n={h_raw['trades']:3d} ({h_raw['trades_per_day']:.2f}/d) p={h_raw['p_boot']:.4f} | "
            f"STD PF={h_std['pf']:4.2f} | 1.5x PF={h_str['pf']:4.2f} | CENT_RAW PF={c_raw['pf']:4.2f} | CENT_STD PF={c_std['pf']:4.2f} | "
            f"UNHALT FULL: PF={f_unh['pf']:4.2f} CAGR={f_unh['cagr_pct']:+5.1f}% DD={f_unh['max_dd_pct']:+5.1f}% Cal={f_unh['calmar']:+4.2f} n={f_unh['trades']:3d} DSR48={f_unh['dsr']:.4f}"
        )

        # Parameter Plateau (+-20%)
        p_rows: List[Dict[str, Any]] = []
        for pname, pcfg in _plateau_grid(cid, cfg):
            psig = generate_ict_vol_signals(df_full, math_full, pcfg)
            rv = _strip(run_backtest(df_full, psig, masks["val"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            rh = _strip(run_backtest(df_full, psig, masks["holdout"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG, n_trials_dsr=N_COMBINED_DSR))
            rf = _strip(run_backtest(df_full, psig, masks["full"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=SAFER_RCFG_UNHALTED, n_trials_dsr=N_COMBINED_DSR))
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
    print(f"\nSaved complete Track 1 audit to {OUT_PATH} in {time.time() - t0:.1f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Sniper v5.1 Track 1: Causal ICT Multi-Session + Volatility Gate")
    parser.add_argument("--phase", choices=("phase1", "phase2"), default="phase1")
    args = parser.parse_args()
    if args.phase == "phase1":
        run_phase1()
    else:
        run_phase2()


if __name__ == "__main__":
    main()
