"""Pillar 1 Extension: Fractional Differentiation for Stationarity & Memory Preservation.

Reference:
Marcos López de Prado (2018), 'Advances in Financial Machine Learning', Chapter 5.

Standard integer differencing (d=1) removes all long-memory and mean-reverting trends,
destroying predictive signals. Fractional differencing (d=0.38 for Gold M15) achieves
stationarity (passes ADF test) while retaining maximum memory.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd


def get_fractional_weights(d: float, size: int, threshold: float = 1e-4) -> np.ndarray:
    """Compute binomial expansion weights for fractional differentiation.

    w_k = -w_{k-1} * (d - k + 1) / k

    Args:
        d: Degree of differentiation (e.g. 0.38).
        size: Maximum lag window size.
        threshold: Weight cutoff threshold to prune infinitesimal weights.

    Returns:
        np.ndarray: Vector of weights ordered from lag 0 to lag K.
    """
    weights = [1.0]
    k = 1
    while k < size:
        w_k = -weights[-1] * (d - k + 1.0) / float(k)
        if abs(w_k) < threshold:
            break
        weights.append(w_k)
        k += 1

    return np.array(weights, dtype=np.float64)


def fractional_diff_series(
    series: np.ndarray,
    d: float = 0.38,
    threshold: float = 1e-4
) -> np.ndarray:
    """Apply Fixed-Width Window Fractional Differentiation (FFD) to a price series.

    Args:
        series: 1D array of prices (e.g. M15 close prices).
        d: Fractional differentiation parameter (default 0.38 for XAU/USD).
        threshold: Minimum weight threshold.

    Returns:
        np.ndarray: Differentiated stationary series aligned with original length.
    """
    n = len(series)
    if n < 10:
        return np.zeros_like(series, dtype=np.float64)

    weights = get_fractional_weights(d=d, size=min(n, 120), threshold=threshold)
    k_len = len(weights)

    raw_series = np.asarray(series, dtype=float)
    if not np.all(np.isfinite(raw_series)):
        s_clean = pd.Series(raw_series).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        raw_series = s_clean.fillna(0.0).to_numpy()

    out = np.full(n, np.nan, dtype=np.float64)
    # Reversed weights for dot product with rolling history [P_t, P_{t-1}, ..., P_{t-k}]
    w_rev = weights[::-1]

    for i in range(k_len - 1, n):
        window = raw_series[i - k_len + 1 : i + 1]
        out[i] = np.dot(window, w_rev)

    # Fill leading NaNs with first available finite value or 0.0
    valid_vals = out[np.isfinite(out)]
    first_valid = float(valid_vals[0]) if len(valid_vals) > 0 else 0.0
    out = np.nan_to_num(out, nan=first_valid, posinf=first_valid, neginf=first_valid)

    return out


def compute_fractional_diff_latest(
    series: np.ndarray,
    d: float = 0.38,
    threshold: float = 1e-4
) -> float:
    """Compute the single latest fractionally differentiated value.

    Args:
        series: 1D array of closed prices.
        d: Degree of differentiation (default 0.38).
        threshold: Weight threshold.

    Returns:
        float: Latest stationary fractionally differentiated value.
    """
    if len(series) < 10:
        return 0.0

    weights = get_fractional_weights(d=d, size=min(len(series), 120), threshold=threshold)
    k_len = len(weights)
    if len(series) < k_len:
        return 0.0

    raw_window = np.asarray(series[-k_len:], dtype=float)
    if not np.all(np.isfinite(raw_window)):
        s_clean = pd.Series(raw_window).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        raw_window = s_clean.fillna(0.0).to_numpy()

    w_rev = weights[::-1]
    val = float(np.dot(raw_window, w_rev))

    return round(val, 4) if np.isfinite(val) else 0.0
