"""Pillar 1: Fractal Memory & Chaos Dynamics.

Implements:
1. Hurst Exponent (H) via Rescaled Range (R/S) Analysis:
   - H > 0.55: Persistent Trending (Long memory, trending momentum)
   - H < 0.45: Anti-persistent (Mean-reverting, bound to reverse)
   - 0.45 <= H <= 0.55: Geometric Brownian Motion / Random Walk (No alpha, avoid trading)
2. Lo-MacKinlay Variance Ratio Test (VR):
   - Measures multi-period variance vs single-period variance to confirm random walk rejection.
Zero-NaN Hardened.
"""

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd


def _expected_rs(n: int) -> float:
    """Anis-Lloyd-Peters expected R/S of n i.i.d. Gaussian observations."""
    from math import gamma, lgamma, pi, sqrt, exp
    i = np.arange(1, n)
    tail = float(np.sum(np.sqrt((n - i) / i)))
    if n <= 340:
        ratio = gamma((n - 1) / 2) / (sqrt(pi) * gamma(n / 2))
    else:
        ratio = exp(lgamma((n - 1) / 2) - lgamma(n / 2)) / sqrt(pi)
    return ((n - 0.5) / n) * ratio * tail


def compute_hurst_exponent(price_series: np.ndarray, max_lags: int = 64) -> float:
    """Compute Hurst Exponent using Rescaled Range (R/S) analysis.

    Args:
        price_series: 1D array of prices (at least 60 observations).
        max_lags: Maximum lag window.

    Returns:
        float: Hurst exponent H (bounded between 0.01 and 0.99, neutral 0.50 fallback).
    """
    prices = np.asarray(price_series, dtype=float)
    n = len(prices)
    if n < 60 or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        return 0.50  # Neutral random walk fallback

    # Use log returns to compute cumulative deviations
    log_returns = np.diff(np.log(prices))
    if len(log_returns) < 50 or not np.all(np.isfinite(log_returns)):
        return 0.50

    lags = []
    rs_values = []

    # Test lag intervals from 8 to min(max_lags, n // 2)
    step = max(2, (min(max_lags, n // 2) - 8) // 10)
    for lag in range(8, min(max_lags, n // 2), step):
        num_sub = len(log_returns) // lag
        if num_sub < 2:
            break

        rs_sub = []
        for i in range(num_sub):
            chunk = log_returns[i * lag : (i + 1) * lag]
            m = np.mean(chunk)
            y = np.cumsum(chunk - m)
            r = float(np.max(y) - np.min(y))
            s = float(np.std(chunk, ddof=1))
            if s > 1e-8 and r > 1e-8:
                rs_sub.append(r / s)

        if rs_sub:
            mean_rs = float(np.mean(rs_sub))
            if mean_rs > 0 and np.isfinite(mean_rs):
                lags.append(lag)
                rs_values.append(mean_rs)

    if len(lags) < 3:
        return 0.50

    # Anis-Lloyd-Peters small-sample correction (Weron 2002): raw R/S is biased upward
    # for short windows (a 60-bar random walk reads H ~ 0.64). Regress the excess of
    # log R/S over its expected value under i.i.d. returns, then add back 0.5.
    try:
        expected = np.array([_expected_rs(nl) for nl in lags])
        poly = np.polyfit(np.log(lags), np.log(rs_values) - np.log(expected), 1)
        hurst = 0.5 + float(poly[0])
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return 0.50

    # Explicit Zero-NaN / Zero-Inf guard before clamping
    if np.isnan(hurst) or np.isinf(hurst):
        return 0.50

    # Clamp mathematically plausible range
    return max(0.01, min(0.99, round(float(hurst), 4)))


def compute_variance_ratio(price_series: np.ndarray, q: int = 4) -> Tuple[float, float]:
    """Lo-MacKinlay Variance Ratio Test.

    Tests the hypothesis that 1-period returns are uncorrelated (Random Walk).

    Args:
        price_series: 1D array of prices.
        q: Return horizon multiple (e.g. 4 for 4-bar variance).

    Returns:
        tuple: (VR, z_stat)
            - VR ~ 1.0: Random Walk
            - VR > 1.0: Trending / Positive Autocorrelation
            - VR < 1.0: Mean-Reverting / Negative Autocorrelation
    """
    prices = np.asarray(price_series, dtype=float)
    n = len(prices)
    if n < q * 4 or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        return 1.0, 0.0

    p = np.log(prices)
    ret1 = p[1:] - p[:-1]
    n1 = len(ret1)

    mu = float(np.mean(ret1))
    var1 = float(np.sum((ret1 - mu) ** 2) / (n1 - 1))

    # q-period return. Lo-MacKinlay (1988) unbiased overlapping estimator:
    ret_q = p[q:] - p[:-q]
    m = q * (n1 - q + 1) * (1.0 - q / n1)
    var_q = float(np.sum((ret_q - q * mu) ** 2) / m)

    if not np.isfinite(var1) or var1 < 1e-12 or not np.isfinite(var_q):
        return 1.0, 0.0

    vr = var_q / var1
    if not np.isfinite(vr):
        return 1.0, 0.0

    # Asymptotic variance under heteroskedasticity (Lo-MacKinlay 1988)
    theta = 0.0
    for j in range(1, q):
        weight = 2.0 * (q - j) / q
        num = float(np.sum(((ret1[j:] - mu) ** 2) * ((ret1[:-j] - mu) ** 2)))
        den = float((np.sum((ret1 - mu) ** 2)) ** 2)
        delta_j = (n1 * num) / den if (np.isfinite(den) and den > 1e-12) else 0.0
        theta += (weight ** 2) * delta_j

    se = np.sqrt(theta / n1) if (np.isfinite(theta) and theta > 0) else 1.0
    z_stat = (vr - 1.0) / se if se > 1e-8 else 0.0
    if not np.isfinite(z_stat):
        z_stat = 0.0

    return round(float(vr), 4), round(float(z_stat), 4)


def analyze_fractal_regime(price_series: np.ndarray) -> Dict[str, Any]:
    """Perform comprehensive Fractal & Chaos Dynamics analysis.

    Returns:
        dict: {
            "hurst_exponent": float,
            "variance_ratio": float,
            "vr_z_stat": float,
            "market_regime": str,  # 'TRENDING', 'MEAN_REVERTING', 'RANDOM_WALK'
            "is_tradeable": bool
        }
    """
    h = compute_hurst_exponent(price_series)
    vr, z = compute_variance_ratio(price_series, q=4)

    # Require the variance-ratio deviation to be statistically significant (|z| > 1.96,
    # 5% two-sided) instead of a raw VR band that pure noise crosses constantly.
    if h > 0.55 and vr > 1.0 and z > 1.96:
        regime = "TRENDING"
        is_tradeable = True
    elif h < 0.45 and vr < 1.0 and z < -1.96:
        regime = "MEAN_REVERTING"
        is_tradeable = True
    else:
        regime = "RANDOM_WALK"
        is_tradeable = False

    return {
        "hurst_exponent": float(h),
        "variance_ratio": float(vr),
        "vr_z_stat": float(z),
        "market_regime": regime,
        "is_tradeable": is_tradeable
    }
