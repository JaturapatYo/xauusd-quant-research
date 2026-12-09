"""Pillar 4: State-Space Denoising & Volume Distribution.

Implements:
1. 2D Kinematic Kalman Filter:
   - Separates True Price State (x_t) and Velocity/Slope (v_t) from Market Noise.
   - Provides clean, lag-free trend direction and fair-value estimation.
   - Hardened against NaN corruption and state mutation.
2. Dynamic Volume-Weighted Average Price (VWAP) & Standard Deviation Bands:
   - Identifies institutional liquidity levels and overbought/oversold boundaries.
   - Hardened with zero-variance and NaN protection.
Zero-NaN Hardened.
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd


class KalmanStateFilter:
    """2D Kinematic Kalman Filter for Price State and Velocity Estimation."""

    def __init__(self, process_variance: float = 1e-4, measurement_variance: float = 1e-2):
        self.q = process_variance
        self.r = measurement_variance

        # State vector: [position, velocity]^T
        self.x = np.zeros((2, 1))

        # Covariance matrix
        self.p = np.eye(2) * 1.0

        # State transition matrix (dt = 1)
        self.f = np.array([[1.0, 1.0], [0.0, 1.0]])

        # Measurement matrix
        self.h = np.array([[1.0, 0.0]])

        # Process noise covariance
        self.q_mat = np.array([[self.q / 4.0, self.q / 2.0], [self.q / 2.0, self.q]])

        self.is_initialized = False

    def reset(self, initial_price: float) -> None:
        """Initialize filter state with first observed price."""
        if initial_price is None or not np.isfinite(initial_price):
            self.x = np.zeros((2, 1))
            self.p = np.eye(2) * 1.0
            self.is_initialized = False
            return

        self.x = np.array([[float(initial_price)], [0.0]])
        self.p = np.eye(2) * 1.0
        self.is_initialized = True

    def update(self, measurement: float) -> Tuple[float, float]:
        """Predict and update with new price measurement.

        Returns:
            tuple: (denoised_price, velocity_slope)
        """
        is_valid = measurement is not None and np.isfinite(measurement)

        if not self.is_initialized:
            if not is_valid:
                return 0.0, 0.0
            self.reset(measurement)
            return round(float(measurement), 2), 0.0

        if not is_valid:
            # Return previous clean estimate without corrupting covariance to NaN
            denoised_price = float(self.x[0, 0])
            velocity = float(self.x[1, 0])
            return round(denoised_price, 2), round(velocity, 4)

        # 1. Predict step
        x_pred = self.f @ self.x
        p_pred = self.f @ self.p @ self.f.T + self.q_mat

        # 2. Update step
        y = float(measurement) - (self.h @ x_pred)  # Measurement residual
        s = self.h @ p_pred @ self.h.T + self.r      # Residual covariance
        try:
            k = p_pred @ self.h.T @ np.linalg.inv(s)  # Optimal Kalman Gain
            self.x = x_pred + k @ y
            self.p = (np.eye(2) - k @ self.h) @ p_pred
        except Exception:
            # Numerical fallback in case of matrix singularity
            self.x = x_pred

        denoised_price = float(self.x[0, 0])
        velocity = float(self.x[1, 0])

        return round(denoised_price, 2), round(velocity, 4)

    def filter_series(self, prices: np.ndarray) -> Dict[str, np.ndarray]:
        """Warm-up and filter an entire historical series non-destructively."""
        n = len(prices)
        if n == 0:
            return {"filtered_prices": np.array([]), "velocities": np.array([])}

        # Non-destructive: use a fresh local instance to preserve self state
        kf = KalmanStateFilter(process_variance=self.q, measurement_variance=self.r)

        valid_idx = np.where(np.isfinite(prices))[0]
        if len(valid_idx) == 0:
            return {
                "filtered_prices": np.zeros(n),
                "velocities": np.zeros(n)
            }

        first_valid_price = float(prices[valid_idx[0]])
        kf.reset(first_valid_price)

        filtered = []
        velocities = []

        for p in prices:
            f_p, v = kf.update(p)
            filtered.append(f_p)
            velocities.append(v)

        return {
            "filtered_prices": np.array(filtered),
            "velocities": np.array(velocities)
        }


def compute_dynamic_vwap(df: pd.DataFrame, num_bars: int = 40) -> Dict[str, float]:
    """Compute rolling Dynamic VWAP and standard deviation bands with zero-variance protection.

    Args:
        df: DataFrame with ['high', 'low', 'close', 'tick_volume']
        num_bars: Rolling window for intraday session VWAP.

    Returns:
        dict: {
            "vwap": float,
            "upper_band": float (VWAP + 2*sigma),
            "lower_band": float (VWAP - 2*sigma),
            "vwap_z_score": float
        }
    """
    if df is None or len(df) == 0:
        return {"vwap": 0.0, "upper_band": 0.0, "lower_band": 0.0, "vwap_z_score": 0.0}

    sub_df = df.iloc[-num_bars:].copy()

    # Sanitize missing prices
    price_cols = [c for c in ["high", "low", "close"] if c in sub_df.columns]
    if price_cols:
        sub_df[price_cols] = sub_df[price_cols].ffill().bfill()

    current_close = float(sub_df["close"].iloc[-1]) if ("close" in sub_df.columns and len(sub_df) > 0) else 0.0
    if not np.isfinite(current_close):
        current_close = 0.0

    if len(sub_df) < 5 or not price_cols:
        return {
            "vwap": round(current_close, 2),
            "upper_band": round(current_close + 5.0, 2),
            "lower_band": round(current_close - 5.0, 2),
            "vwap_z_score": 0.0
        }

    typical_price = (sub_df["high"] + sub_df["low"] + sub_df["close"]) / 3.0
    vol_col = "tick_volume" if "tick_volume" in sub_df.columns else ("volume" if "volume" in sub_df.columns else None)
    if vol_col:
        vol = sub_df[vol_col].fillna(1.0).replace(0, 1.0).astype(float)
    else:
        vol = pd.Series(1.0, index=sub_df.index)

    # Volume and price synchronization: mask any NaN remaining
    valid_mask = np.isfinite(typical_price) & np.isfinite(vol) & (vol > 0)
    if not np.any(valid_mask):
        return {
            "vwap": round(current_close, 2),
            "upper_band": round(current_close + 5.0, 2),
            "lower_band": round(current_close - 5.0, 2),
            "vwap_z_score": 0.0
        }

    valid_tp = typical_price[valid_mask]
    valid_vol = vol[valid_mask]

    sum_vol = float(np.sum(valid_vol))
    if sum_vol <= 0.0 or not np.isfinite(sum_vol):
        sum_vol = float(len(valid_tp))

    vwap = float(np.sum(valid_tp * valid_vol) / sum_vol)
    if not np.isfinite(vwap):
        vwap = current_close

    # Standard deviation around VWAP
    variance = float(np.sum(valid_vol * ((valid_tp - vwap) ** 2)) / sum_vol)
    stdev = float(np.sqrt(max(0.0, variance))) if np.isfinite(variance) else 0.0

    z_score = (current_close - vwap) / stdev if stdev > 1e-4 else 0.0
    if not np.isfinite(z_score):
        z_score = 0.0

    return {
        "vwap": round(float(vwap), 2),
        "upper_band": round(float(vwap + 2.0 * stdev), 2),
        "lower_band": round(float(vwap - 2.0 * stdev), 2),
        "vwap_z_score": round(float(z_score), 2)
    }
