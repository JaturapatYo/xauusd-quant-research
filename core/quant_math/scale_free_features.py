"""Scale-free (volatility-normalised) feature set, v2.

Why: the v1 snapshot uses absolute-dollar thresholds (e.g. Kalman velocity >= $0.035
per bar) while XAUUSD went from ~$1,700 to ~$4,500 in the training data, so the same
threshold means something different every year. Every v2 feature is dimensionless:
returns are divided by an EWMA volatility estimate (z-scores), ranges by ATR, costs
by ATR, and calendar effects are encoded cyclically.

The SAME function is used for research (whole history) and live inference (last row
of a recent window), which guarantees train/serve parity. All rolling operations
are causal: row t only uses bars <= t.

Statistical notes:
- sigma_t: EWMA (RiskMetrics-style) std of 1-bar log returns, span 96 (~1 day of M15).
- Variance ratio (Lo & MacKinlay 1988) over 128 bars with the homoskedastic
  asymptotic z-statistic; VR is computed with the correct single 1/q scaling.
- Mean-reversion z: deviation of log price from its EMA(32), standardised by the
  rolling std of that deviation (an OU-style equilibrium distance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOOKBACK_BARS = 320  # bars of history required for every feature to be warm

FEATURE_COLUMNS_V2 = [
    "ret_z_1", "ret_z_4", "ret_z_16", "ret_z_64", "ret_z_192",
    "vol_ratio_16_192", "atr_pct", "range_pos_64", "range_pos_192",
    "mr_z_32", "vwap_z_40", "vr4_128", "vr4_z_128", "rs_hurst_proxy",
    "spread_atr", "tick_vol_z", "hour_sin", "hour_cos", "dow",
]


def _rolling_vr(logp: pd.Series, q: int, window: int) -> tuple[pd.Series, pd.Series]:
    """Rolling Lo-MacKinlay variance ratio VR(q) and its homoskedastic z-stat (unbiased count)."""
    r1 = logp.diff()
    rq = logp.diff(q)
    mu = r1.rolling(window).mean()
    var1 = ((r1 - mu) ** 2).rolling(window).sum() / (window - 1)
    n_q = window - q + 1
    m = q * n_q * (1 - q / window)
    varq = ((rq - q * mu) ** 2).rolling(n_q).sum() / m
    vr = varq / var1
    se = np.sqrt(2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * window))
    return vr, (vr - 1.0) / se


def compute_scale_free_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute v2 features for every row of an OHLC(+tick_volume, spread, time) frame.

    Rows with insufficient history contain NaN; callers should drop them.
    `spread` is in points (MT5 convention, 1 point = $0.01 for XAUUSD).
    """
    df = bars.reset_index(drop=True)
    c, h, l, o = (df[k].astype(float) for k in ("close", "high", "low", "open"))
    logp = np.log(c)
    r1 = logp.diff()
    sigma = r1.ewm(span=96, adjust=False, min_periods=96).std()

    out = pd.DataFrame(index=df.index)
    for k in (1, 4, 16, 64, 192):
        out[f"ret_z_{k}"] = logp.diff(k) / (sigma * np.sqrt(k))

    sig16 = r1.rolling(16).std()
    sig192 = r1.rolling(192).std()
    out["vol_ratio_16_192"] = sig16 / sig192

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    out["atr_pct"] = atr / c

    for w in (64, 192):
        hi, lo = h.rolling(w).max(), l.rolling(w).min()
        out[f"range_pos_{w}"] = (c - lo) / (hi - lo).replace(0, np.nan)

    dev = logp - logp.ewm(span=32, adjust=False, min_periods=32).mean()
    out["mr_z_32"] = dev / dev.rolling(128).std()

    vol = df["tick_volume"].astype(float).clip(lower=1) if "tick_volume" in df else pd.Series(1.0, index=df.index)
    tp = (h + l + c) / 3.0
    vwap = (tp * vol).rolling(40).sum() / vol.rolling(40).sum()
    vwap_sd = np.sqrt(((tp - vwap) ** 2 * vol).rolling(40).sum() / vol.rolling(40).sum())
    out["vwap_z_40"] = (c - vwap) / vwap_sd.replace(0, np.nan)

    vr, vr_z = _rolling_vr(logp, 4, 128)
    out["vr4_128"] = vr
    out["vr4_z_128"] = vr_z
    # Scale-free persistence proxy: |64-bar move| relative to sqrt(64)*sigma (1.0 ~ random walk)
    out["rs_hurst_proxy"] = (logp.diff(64).abs() / (sigma * 8.0))

    spread_px = df["spread"].astype(float) * 0.01 if "spread" in df else pd.Series(0.0, index=df.index)
    out["spread_atr"] = spread_px / atr
    lv = np.log(vol)
    out["tick_vol_z"] = (lv - lv.rolling(96).mean()) / lv.rolling(96).std()

    t = pd.to_datetime(df["time"]) if "time" in df else pd.Series(pd.NaT, index=df.index)
    hour = t.dt.hour + t.dt.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow"] = t.dt.dayofweek.astype(float)

    out["atr"] = atr  # not a model feature: used to size barriers in $
    out = out.replace([np.inf, -np.inf], np.nan)
    out.index = bars.index
    return out
