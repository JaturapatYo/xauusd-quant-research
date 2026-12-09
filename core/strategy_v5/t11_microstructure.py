"""Strictly causal T11_OSLER25_YZ_MICRO microstructure signal engine for live GOLD M15.

Exact production port of verified Sniper v5.2 Track 3 champion (`T11_OSLER25_YZ_MICRO`):
  - Yang & Zhang (2000) drift-independent rolling volatility regime gate (W=20 / W=192)
  - Easley, Lopez de Prado & O'Hara (2012 RFS) Bulk Volume Classification (BVC) +
    Volume-Clock VPIN with frozen Train-only bucket volume V_bucket = 2468.40 (<= 2025-02-28)
  - Carol Osler (2003 JF / 2005 JIMF) $25 round-number liquidity sweep detection alongside
    causal Asian H/L, PDH/PDL, and L/R=3 causal swings
  - Causal 3-bar FVG 50% Consequent Encroachment (CE) limit retest (8-bar TTL, 2.5R TP,
    structural SL beyond sweep extreme, 64-bar max hold, H1 + H4 EMA(50) alignment)

Every indicator at bar t depends strictly on bars 0..t (verified by parity and
prefix-invariance tests against research/sniper_v5_2/track3_ict_microstructure.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.special import ndtr as _ndtr
except Exception:  # pragma: no cover - fallback if scipy unavailable
    _erfc_vec = np.vectorize(lambda x: 0.5 * math.erfc(-float(x) / math.sqrt(2.0)))

    def _ndtr(x: np.ndarray) -> np.ndarray:
        return _erfc_vec(x)


SNIPER_T11_STRATEGY_ID = "SNIPER_T11_MICRO"
T11_V_BUCKET = 2468.4  # Frozen Train-only calibration (<= 2025-02-28, median daily vol / 50)

_TF_DELTAS: Dict[str, pd.Timedelta] = {
    "M5": pd.Timedelta(minutes=5),
    "M15": pd.Timedelta(minutes=15),
    "H1": pd.Timedelta(hours=1),
    "H4": pd.Timedelta(hours=4),
    "D1": pd.Timedelta(days=1),
}


@dataclass(frozen=True)
class SniperT11Config:
    """Verified configuration for SNIPER_T11_MICRO (T11_OSLER25_YZ_MICRO)."""

    symbol: str = "GOLD"
    m15_bars: int = 1000
    h1_bars: int = 400
    h4_bars: int = 400

    # Academic microstructure parameters (frozen from Blind Vault Train <= 2025-02-28)
    v_bucket: float = T11_V_BUCKET
    bvc_sigma_window: int = 96
    vpin_buckets: int = 50
    yz_short_window: int = 20
    yz_long_window: int = 192
    min_yz_vol: float = 0.00055
    min_yz_ratio: float = 0.75
    min_bvc_disp: float = 0.20
    max_vpin: float = 0.40

    # ICT + Osler $25 sweep & FVG limit parameters
    sweep_min_atr: float = 0.10
    use_swings: bool = True
    swing_lr: int = 3
    osler_round_step: float = 25.0
    session_mode: str = "no_rollover"  # 02:00..21:59 XM server time
    htf_mode: str = "h1_h4"
    fvg_min_atr: float = 0.18
    mss_window: int = 4
    fvg_ttl: int = 8
    fvg_entry_frac: float = 0.50
    rr: float = 2.5
    sl_buf_atr: float = 0.20
    max_spread_atr: float = 0.16
    min_sl_atr: float = 1.0
    max_sl_atr: float = 3.0
    min_sl_dollars: float = 1.5
    max_sl_dollars: float = 60.0
    max_hold_bars: int = 64

    # Risk & Gentle DD Throttle (1.00 / 0.75 / 0.50 / Isolated Halt -25%)
    base_risk_aplus: float = 0.020
    base_risk_b: float = 0.010
    dd_tier1_threshold: float = 0.10
    dd_tier2_threshold: float = 0.16
    dd_halt_threshold: float = 0.25
    daily_loss_stop_pct: float = 0.045
    sleeve_open_risk_cap_pct: float = 0.030
    portfolio_open_risk_cap_pct: float = 0.060
    min_lot_risk_cap_pct: float = 0.025
    max_concurrent_positions: int = 2
    max_spread_pts: float = 65.0  # 2-digit GOLD points (auto-scaled for 3-digit brokers)
    min_margin_level_mult: float = 3.0


def session_allowed(hour: int, mode: str = "no_rollover") -> bool:
    """Session filter matching research.sniper_v5.causal_primitives._session_allowed."""
    if mode == "killzones":
        return (9 <= hour < 12) or (15 <= hour < 18)
    if mode == "london_ny":
        return 8 <= hour < 19
    if mode == "no_rollover":
        return 2 <= hour < 22
    if mode == "ny_only":
        return 14 <= hour < 19
    return True


def _sl_bounds_ok(sl_dist: float, atr_val: float, cfg: SniperT11Config) -> bool:
    if not np.isfinite(sl_dist) or not np.isfinite(atr_val) or atr_val <= 0.0:
        return False
    return (sl_dist >= max(cfg.min_sl_dollars, cfg.min_sl_atr * atr_val)) and (
        sl_dist <= min(cfg.max_sl_dollars, cfg.max_sl_atr * atr_val)
    )


def compute_rolling_yang_zhang_vol(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Strictly causal rolling Yang-Zhang (2000) drift-independent volatility."""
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


def compute_bvc_and_vpin(
    df: pd.DataFrame,
    v_bucket: float = T11_V_BUCKET,
    bvc_sigma_window: int = 96,
    vpin_buckets: int = 50,
    vpin_start_idx: int = 0,
) -> pd.DataFrame:
    """Strictly causal ELO (2012 RFS) Bulk Volume Classification + Volume-Clock VPIN."""
    if v_bucket <= 0 or not np.isfinite(v_bucket):
        raise ValueError(f"v_bucket must be positive finite, got {v_bucket}")

    n = len(df)
    c = df["close"].to_numpy(dtype=np.float64)
    v = np.maximum(
        df["tick_volume"].to_numpy(dtype=np.float64) if "tick_volume" in df.columns else np.ones(n, dtype=np.float64),
        1.0,
    )

    dp = np.diff(c, prepend=np.nan)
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
    p_buy = np.where(np.isfinite(z), _ndtr(z), 0.5)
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

    start_t = max(0, min(n, int(vpin_start_idx)))
    for t in range(start_t, n):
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

    return pd.DataFrame(
        {
            "sigma_dp": sigma_dp,
            "bvc_imb": bvc_imb,
            "vpin": vpin,
        },
        index=df.index,
    )


def detect_causal_swings_prod(
    high: np.ndarray,
    low: np.ndarray,
    left: int = 3,
    right: int = 3,
) -> Dict[str, np.ndarray]:
    """Strictly causal swing high/low detector (confirmed ONLY at t = p + right)."""
    n = len(high)
    last_sh = np.full(n, np.nan, dtype=np.float64)
    last_sl = np.full(n, np.nan, dtype=np.float64)
    cur_sh = np.nan
    cur_sl = np.nan
    min_t = left + right

    for t in range(n):
        if t >= min_t:
            p = t - right
            h_p = high[p]
            if h_p > np.max(high[p - left : p]) and h_p >= np.max(high[p + 1 : t + 1]):
                cur_sh = h_p
            l_p = low[p]
            if l_p < np.min(low[p - left : p]) and l_p <= np.min(low[p + 1 : t + 1]):
                cur_sl = l_p
        last_sh[t] = cur_sh
        last_sl[t] = cur_sl

    return {"last_sh": last_sh, "last_sl": last_sl}


def merge_htf_ema50_causal(
    m15_df: pd.DataFrame,
    htf_df: Optional[pd.DataFrame],
    htf_tf: str,
    prefix: str,
) -> pd.DataFrame:
    """Merge strictly closed HTF EMA(50) direction onto M15 bars via close_time <= m15_close_time."""
    out = m15_df.copy()
    if htf_df is None or htf_df.empty:
        out[f"{prefix}_ema50_dir"] = 0.0
        out[f"{prefix}_ema50"] = np.nan
        out[f"{prefix}_close"] = np.nan
        return out

    ltf_delta = _TF_DELTAS["M15"]
    htf_delta = _TF_DELTAS[htf_tf.upper()]

    htf = htf_df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    c = htf["close"].astype(float)
    ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    ema_dir = np.where(ema50.notna(), np.where(c > ema50, 1.0, -1.0), 0.0)

    htf_feat = pd.DataFrame(
        {
            "_htf_close_time": pd.to_datetime(htf["time"]) + htf_delta,
            f"{prefix}_ema50_dir": ema_dir,
            f"{prefix}_ema50": ema50.to_numpy(dtype=np.float64),
            f"{prefix}_close": c.to_numpy(dtype=np.float64),
        }
    ).sort_values("_htf_close_time")

    work = out.copy()
    work["time"] = pd.to_datetime(work["time"])
    work["_ltf_close_time"] = work["time"] + ltf_delta
    work["_orig_idx"] = np.arange(len(work))
    work_sorted = work.sort_values("_ltf_close_time")

    merged = pd.merge_asof(
        work_sorted,
        htf_feat,
        left_on="_ltf_close_time",
        right_on="_htf_close_time",
        direction="backward",
    )
    merged = merged.sort_values("_orig_idx").drop(columns=["_ltf_close_time", "_htf_close_time", "_orig_idx"])
    merged[f"{prefix}_ema50_dir"] = merged[f"{prefix}_ema50_dir"].fillna(0.0)
    return merged.reset_index(drop=True)


def compute_ict_osler_sweeps_prod(
    df: pd.DataFrame,
    atr: np.ndarray,
    hours: np.ndarray,
    cfg: SniperT11Config = SniperT11Config(),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Strictly causal Asian/PDH/PDL/Swing/Osler $25 sweeps + 3-bar FVG detection."""
    n = len(df)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)

    t_dt = pd.to_datetime(df["time"])
    sdays = (t_dt - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    swings = detect_causal_swings_prod(h, l, left=cfg.swing_lr, right=cfg.swing_lr)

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

    used_al = used_ah = False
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
            prev_day = d
            cur_d_hi = h[t]
            cur_d_lo = l[t]
            a_hi, a_lo, a_cnt = -np.inf, np.inf, 0
            used_al = used_ah = False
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

        if t < 3:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0.0:
            continue
        buf = cfg.sweep_min_atr * a

        # Bullish SSL sweeps
        bp = ""
        bt = 1
        if hr >= 8 and a_cnt >= 4 and not used_al and l[t] <= a_lo - buf and c[t] > a_lo:
            bp, bt, used_al = "ASIAN_L", 2, True
        if np.isfinite(pdl) and not used_pdl and l[t] <= pdl - buf and c[t] > pdl:
            if not bp:
                bp, bt = "PDL", 2
            used_pdl = True
        if cfg.use_swings and np.isfinite(swings["last_sl"][t]):
            ssl = swings["last_sl"][t]
            if ssl != used_sl and l[t] <= ssl - buf and c[t] > ssl:
                if not bp:
                    bp, bt = "SWING_SSL", 1
                used_sl = ssl
        if cfg.osler_round_step > 0.0:
            r_lvl = float(np.floor(c[t - 1] / cfg.osler_round_step) * cfg.osler_round_step)
            if r_lvl not in used_osler_bull and l[t] <= r_lvl - buf and c[t] > r_lvl:
                if not bp:
                    bp = f"OSLER_R{int(round(cfg.osler_round_step))}_L"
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
        if np.isfinite(pdh) and not used_pdh and h[t] >= pdh + buf and c[t] < pdh:
            if not sp_lbl:
                sp_lbl, st = "PDH", 2
            used_pdh = True
        if cfg.use_swings and np.isfinite(swings["last_sh"][t]):
            bsl = swings["last_sh"][t]
            if bsl != used_sh and h[t] >= bsl + buf and c[t] < bsl:
                if not sp_lbl:
                    sp_lbl, st = "SWING_BSL", 1
                used_sh = bsl
        if cfg.osler_round_step > 0.0:
            r_lvl = float(np.ceil(c[t - 1] / cfg.osler_round_step) * cfg.osler_round_step)
            if r_lvl not in used_osler_bear and h[t] >= r_lvl + buf and c[t] < r_lvl:
                if not sp_lbl:
                    sp_lbl = f"OSLER_R{int(round(cfg.osler_round_step))}_H"
                    st = 2 if (int(round(r_lvl)) % 50 == 0) else 1
                used_osler_bear.add(r_lvl)

        if sp_lbl:
            bear_sweep[t] = True
            bear_extreme[t] = h[t]
            bear_pool[t] = sp_lbl
            bear_tier[t] = st

    # Causal 3-bar FVG
    bull_fvg = np.zeros(n, dtype=bool)
    bear_fvg = np.zeros(n, dtype=bool)
    fvg_prox = np.full(n, np.nan, dtype=np.float64)
    fvg_dist = np.full(n, np.nan, dtype=np.float64)
    fvg_size_atr = np.full(n, 0.0, dtype=np.float64)

    for t in range(2, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0.0:
            continue
        if l[t] > h[t - 2] and c[t - 1] > o[t - 1]:
            bull_fvg[t] = True
            fvg_prox[t] = l[t]
            fvg_dist[t] = h[t - 2]
            fvg_size_atr[t] = (l[t] - h[t - 2]) / a
        elif h[t] < l[t - 2] and c[t - 1] < o[t - 1]:
            bear_fvg[t] = True
            fvg_prox[t] = h[t]
            fvg_dist[t] = l[t - 2]
            fvg_size_atr[t] = (l[t - 2] - h[t]) / a

    last_hr = int(hours[-1]) if n > 0 else 0
    asian_ready = bool(last_hr >= 8 and a_cnt >= 4 and np.isfinite(a_hi) and np.isfinite(a_lo))
    last_c = float(c[-1]) if n > 0 else np.nan
    step = cfg.osler_round_step
    osler_below = float(np.floor(last_c / step) * step) if (step > 0 and np.isfinite(last_c)) else np.nan
    osler_above = float(np.ceil(last_c / step) * step) if (step > 0 and np.isfinite(last_c)) else np.nan

    meta = {
        "asian_ready": asian_ready,
        "asian_hi": float(a_hi) if asian_ready else None,
        "asian_lo": float(a_lo) if asian_ready else None,
        "pdh": float(pdh) if np.isfinite(pdh) else None,
        "pdl": float(pdl) if np.isfinite(pdl) else None,
        "last_sh": float(swings["last_sh"][-1]) if (n > 0 and np.isfinite(swings["last_sh"][-1])) else None,
        "last_sl": float(swings["last_sl"][-1]) if (n > 0 and np.isfinite(swings["last_sl"][-1])) else None,
        "osler_below": osler_below if np.isfinite(osler_below) else None,
        "osler_above": osler_above if np.isfinite(osler_above) else None,
    }

    frame = pd.DataFrame(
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
    return frame, meta


def compute_t11_frame(
    m15: pd.DataFrame,
    h1: Optional[pd.DataFrame],
    h4: Optional[pd.DataFrame],
    cfg: SniperT11Config = SniperT11Config(),
    point: float = 0.01,
    anchor_vpin_day_open: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute complete causal T11 feature + signal frame with exact backtest parity."""
    df = m15.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])

    # Merge strictly closed H1 and H4 EMA(50) directions
    if "h1_ema50_dir" not in df.columns:
        df = merge_htf_ema50_causal(df, h1, htf_tf="H1", prefix="h1")
    if "h4_ema50_dir" not in df.columns:
        df = merge_htf_ema50_causal(df, h4, htf_tf="H4", prefix="h4")

    n = len(df)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    atr = atr_s.to_numpy(dtype=np.float64)

    spread_px = (
        df["spread"].astype(float) * float(point)
        if "spread" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    spr_atr = (spread_px / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    hours = df["time"].dt.hour.to_numpy(dtype=np.int32)

    yz20 = compute_rolling_yang_zhang_vol(df, window=cfg.yz_short_window)
    yz192 = compute_rolling_yang_zhang_vol(df, window=cfg.yz_long_window)
    yz_ratio_s = yz20 / yz192.replace(0.0, np.nan)
    yz_vol = yz20.to_numpy(dtype=np.float64)
    yz_ratio = yz_ratio_s.to_numpy(dtype=np.float64)

    vpin_start_idx = 0
    if anchor_vpin_day_open and n >= 250:
        t_series = df["time"]
        open_mask = (t_series.dt.hour == 1) & (t_series.dt.minute == 0)
        cand_indices = np.flatnonzero(open_mask.to_numpy())
        if len(cand_indices) > 0 and (n - int(cand_indices[0])) >= 250:
            vpin_start_idx = int(cand_indices[0])
        else:
            sdays_anchor = (t_series - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
            day_changes = np.flatnonzero(sdays_anchor != sdays_anchor[0])
            if len(day_changes) > 0 and (n - int(day_changes[0])) >= 250:
                vpin_start_idx = int(day_changes[0])

    bv = compute_bvc_and_vpin(
        df,
        v_bucket=cfg.v_bucket,
        bvc_sigma_window=cfg.bvc_sigma_window,
        vpin_buckets=cfg.vpin_buckets,
        vpin_start_idx=vpin_start_idx,
    )
    bvc_imb = bv["bvc_imb"].to_numpy(dtype=np.float64)
    vpin = bv["vpin"].to_numpy(dtype=np.float64)

    h1_dir = df["h1_ema50_dir"].to_numpy(dtype=np.float64)
    h4_dir = df["h4_ema50_dir"].to_numpy(dtype=np.float64)

    ict, meta = compute_ict_osler_sweeps_prod(df, atr, hours, cfg)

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

    sig_dir = np.zeros(n, dtype=np.int8)
    entry_price = np.full(n, np.nan, dtype=np.float64)
    sl_price = np.full(n, np.nan, dtype=np.float64)
    tp_price = np.full(n, np.nan, dtype=np.float64)
    risk_tier = np.ones(n, dtype=np.int8)
    setup_tag = np.full(n, "", dtype=object)

    last_bull_t = -999
    last_bull_lo = np.nan
    last_bull_pool = ""
    last_bull_tier = 1
    last_bear_t = -999
    last_bear_hi = np.nan
    last_bear_pool = ""
    last_bear_tier = 1

    def _htf_ok(idx: int, direction: int) -> bool:
        if cfg.htf_mode == "none":
            return True
        if cfg.htf_mode == "h1":
            return h1_dir[idx] == 0 or h1_dir[idx] == direction
        if cfg.htf_mode == "h1_h4":
            return (h1_dir[idx] == 0 or h1_dir[idx] == direction) and (h4_dir[idx] == 0 or h4_dir[idx] == direction)
        return True

    warmup = 60
    for t in range(warmup, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0.0:
            continue
        hr = int(hours[t])
        in_sess = session_allowed(hr, cfg.session_mode)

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

        if not np.isfinite(spr_atr[t]) or spr_atr[t] > cfg.max_spread_atr:
            continue
        if cfg.min_yz_vol > 0 and (not np.isfinite(yz_vol[t]) or yz_vol[t] < cfg.min_yz_vol):
            continue
        if cfg.min_yz_ratio > 0 and (not np.isfinite(yz_ratio[t]) or yz_ratio[t] < cfg.min_yz_ratio):
            continue
        if cfg.max_vpin < 10.0 and (not np.isfinite(vpin[t]) or vpin[t] > cfg.max_vpin):
            continue

        if b_fvg[t] and f_sz[t] >= cfg.fvg_min_atr and (0 <= t - last_bull_t <= cfg.mss_window) and _htf_ok(t, 1):
            if cfg.min_bvc_disp > -1.5 and (not np.isfinite(bvc_imb[t - 1]) or bvc_imb[t - 1] < cfg.min_bvc_disp):
                continue
            lim = f_prox[t] - cfg.fvg_entry_frac * (f_prox[t] - f_dist[t])
            sl_px = last_bull_lo - cfg.sl_buf_atr * a
            sl_dist = lim - sl_px
            if _sl_bounds_ok(sl_dist, a, cfg):
                sig_dir[t] = 1
                entry_price[t] = lim
                sl_price[t] = sl_px
                tp_price[t] = lim + cfg.rr * sl_dist
                risk_tier[t] = last_bull_tier
                setup_tag[t] = f"ICT_MICRO_{last_bull_pool}"
                last_bull_t = -999

        elif s_fvg[t] and f_sz[t] >= cfg.fvg_min_atr and (0 <= t - last_bear_t <= cfg.mss_window) and _htf_ok(t, -1):
            if cfg.min_bvc_disp > -1.5 and (not np.isfinite(bvc_imb[t - 1]) or (-bvc_imb[t - 1]) < cfg.min_bvc_disp):
                continue
            lim = f_prox[t] + cfg.fvg_entry_frac * (f_dist[t] - f_prox[t])
            sl_px = last_bear_hi + cfg.sl_buf_atr * a
            sl_dist = sl_px - lim
            if _sl_bounds_ok(sl_dist, a, cfg):
                sig_dir[t] = -1
                entry_price[t] = lim
                sl_price[t] = sl_px
                tp_price[t] = lim - cfg.rr * sl_dist
                risk_tier[t] = last_bear_tier
                setup_tag[t] = f"ICT_MICRO_{last_bear_pool}"
                last_bear_t = -999

    last_idx = n - 1
    meta.update(
        {
            "last_bull_sweep_age": int(last_idx - last_bull_t) if (last_bull_t >= 0 and last_idx >= last_bull_t) else None,
            "last_bull_pool": last_bull_pool if last_bull_t >= 0 else None,
            "last_bear_sweep_age": int(last_idx - last_bear_t) if (last_bear_t >= 0 and last_idx >= last_bear_t) else None,
            "last_bear_pool": last_bear_pool if last_bear_t >= 0 else None,
        }
    )

    out = pd.DataFrame(
        {
            "time": df["time"],
            "close": c.to_numpy(dtype=np.float64),
            "atr": atr,
            "spread_atr": spr_atr,
            "hour": hours,
            "h1_ema50_dir": h1_dir,
            "h4_ema50_dir": h4_dir,
            "yz_vol_20": yz_vol,
            "yz_vol_192": yz192.to_numpy(dtype=np.float64),
            "yz_ratio_20_192": yz_ratio,
            "bvc_imb": bvc_imb,
            "vpin": vpin,
            "bull_fvg": b_fvg,
            "bear_fvg": s_fvg,
            "fvg_size_atr": f_sz,
            "sig_dir": sig_dir,
            "entry_price": entry_price,
            "sl_price": sl_price,
            "tp_price": tp_price,
            "risk_tier": risk_tier,
            "setup_tag": setup_tag,
        },
        index=df.index,
    )
    return out, meta


def compute_t11_signal_snapshot(
    m15: Optional[pd.DataFrame],
    h1: Optional[pd.DataFrame],
    h4: Optional[pd.DataFrame],
    cfg: SniperT11Config = SniperT11Config(),
    point: float = 0.01,
) -> Dict[str, Any]:
    """Evaluate latest closed GOLD M15 bar and return structured signal + telemetry snapshot."""
    min_required = max(cfg.yz_long_window + 5, 220)
    if m15 is None or len(m15) < min_required:
        return {"valid": False, "reason": "insufficient_m15_bars"}
    if h1 is None or len(h1) < 55 or h4 is None or len(h4) < 55:
        return {"valid": False, "reason": "insufficient_htf_bars"}

    frame, meta = compute_t11_frame(
        m15, h1, h4, cfg=cfg, point=point, anchor_vpin_day_open=True
    )
    last = frame.iloc[-1]
    prev_bvc = float(frame["bvc_imb"].iloc[-2]) if len(frame) >= 2 else float("nan")

    bar_time = pd.Timestamp(last["time"])
    atr_val = float(last["atr"])
    close_val = float(last["close"])
    if not (math.isfinite(atr_val) and atr_val > 0.0 and math.isfinite(close_val)):
        return {"valid": False, "reason": "non_finite_atr"}

    def _opt_float(val: Any) -> Optional[float]:
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    hr = int(last["hour"])
    h1_d = int(round(float(last["h1_ema50_dir"])))
    h4_d = int(round(float(last["h4_ema50_dir"])))

    sig_dir_val = int(last["sig_dir"])
    signal_obj: Optional[Dict[str, Any]] = None
    # Fail-closed on HTF alignment: never fire signal when H1 or H4 EMA(50) is unready/stale (0)
    if sig_dir_val != 0 and h1_d != 0 and h4_d != 0:
        signal_obj = {
            "direction": sig_dir_val,
            "side": "BUY" if sig_dir_val > 0 else "SELL",
            "entry_mode": "limit",
            "limit_price": float(last["entry_price"]),
            "sl_price": float(last["sl_price"]),
            "tp_price": float(last["tp_price"]),
            "risk_tier": int(last["risk_tier"]),
            "setup_tag": str(last["setup_tag"]),
            "ttl_bars": int(cfg.fvg_ttl),
            "max_hold_bars": int(cfg.max_hold_bars),
            "signal_bar_time": bar_time.isoformat(),
            "atr_at_signal": atr_val,
        }

    yz_v = _opt_float(last["yz_vol_20"])
    yz_r = _opt_float(last["yz_ratio_20_192"])
    vpin_v = _opt_float(last["vpin"])
    bvc_v = _opt_float(last["bvc_imb"])
    bvc_p = _opt_float(prev_bvc)
    spr_a = _opt_float(last["spread_atr"])

    return {
        "valid": True,
        "bar_time": bar_time,
        "server_hour": hr,
        "in_session": session_allowed(hr, cfg.session_mode),
        "close": close_val,
        "atr": atr_val,
        "spread_atr": spr_a,
        "h1_ema50_dir": h1_d,
        "h4_ema50_dir": h4_d,
        "htf_aligned_dir": h1_d if (h1_d != 0 and h1_d == h4_d) else 0,
        "yz_vol_20": yz_v,
        "yz_vol_192": _opt_float(last["yz_vol_192"]),
        "yz_ratio_20_192": yz_r,
        "bvc_imb": bvc_v,
        "bvc_imb_prev": bvc_p,
        "vpin": vpin_v,
        "vpin_ready": bool(vpin_v is not None),
        "bull_fvg": bool(last["bull_fvg"]),
        "bear_fvg": bool(last["bear_fvg"]),
        "fvg_size_atr": _opt_float(last["fvg_size_atr"]),
        "liquidity": meta,
        "signal": signal_obj,
    }
