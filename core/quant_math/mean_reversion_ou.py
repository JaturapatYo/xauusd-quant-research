r"""Pillar 2: Ornstein-Uhlenbeck (O-U) Mean Reversion & Half-Life.

Calibrates the continuous-time stochastic differential equation (SDE):
    dx_t = \theta * (\mu - x_t) * dt + \sigma * dW_t

Computes:
1. Mean Reversion Speed (\theta)
2. Long-term Equilibrium Level (\mu)
3. Volatility parameter (\sigma)
4. Statistical Half-Life: \tau_{half} = ln(2) / \theta
   - Used as dynamic vertical time-barrier to terminate stalled trades!
5. Normalized Z-Score of price deviation from equilibrium.

Upgraded to support Kalman Residuals (e_t = P_t - P_kalman):
Calibrating on residuals completely eliminates high-frequency microstructure
Bid-Ask bounce, preventing artificial inflation of \theta and eliminating false signals!
Zero-NaN Hardened.
"""

from typing import Dict, Optional
import warnings
import numpy as np
import pandas as pd


def fit_ornstein_uhlenbeck(
    price_series: np.ndarray,
    dt: float = 1.0,
    kalman_series: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Fit Ornstein-Uhlenbeck process parameters using discrete OLS regression.

    Args:
        price_series: 1D array of prices.
        dt: Time delta between bars (default 1.0 for bar units).
        kalman_series: Optional 1D array of 2D Kalman Filter denoised prices.
                       If provided, O-U is fitted on residual series e_t = P_t - P_kalman,
                       eliminating microstructure Bid-Ask bounce!

    Returns:
        dict: {
            "theta": Mean reversion speed,
            "mu": Equilibrium price level,
            "sigma": Volatility of O-U process,
            "half_life_bars": Half-life in bar units,
            "z_score": Current price deviation in standard deviations,
            "is_mean_reverting": bool (theta > 0.01),
            "residuals_mode": bool
        }
    """
    prices = np.asarray(price_series, dtype=float)
    valid_mask = np.isfinite(prices)
    valid_prices = prices[valid_mask]
    n = len(prices)

    # 1. Short or invalid series guard
    if len(valid_prices) < 30:
        safe_mu = float(valid_prices[-1]) if len(valid_prices) > 0 else 0.0
        return {
            "theta": 0.0,
            "mu": round(safe_mu, 2),
            "sigma": 0.0,
            "half_life_bars": 32.0,  # Default fallback
            "z_score": 0.0,
            "is_mean_reverting": False,
            "residuals_mode": False
        }

    use_residuals = bool(
        kalman_series is not None
        and len(kalman_series) == n
        and np.all(np.isfinite(kalman_series))
    )
    target_series = (prices - kalman_series) if use_residuals else prices

    # 2. Safe fallback mu computation
    if use_residuals:
        fallback_mu = float(kalman_series[-1])
    else:
        fallback_mu = float(np.mean(valid_prices)) if len(valid_prices) > 0 else 0.0

    # 3. Flat / Zero-variance guard: prevents LinAlgError and false 1-bar mean-reversion
    valid_target = target_series[np.isfinite(target_series)]
    target_std = float(np.std(valid_target)) if len(valid_target) > 1 else 0.0
    if not np.isfinite(target_std) or target_std < 1e-8:
        return {
            "theta": 0.0,
            "mu": round(fallback_mu, 2),
            "sigma": 0.0,
            "half_life_bars": 999.0,
            "z_score": 0.0,
            "is_mean_reverting": False,
            "residuals_mode": bool(use_residuals)
        }

    # Sanitize non-finite values in target_series before AR(1) slicing
    if not np.all(np.isfinite(target_series)):
        s_clean = pd.Series(target_series).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        target_series = s_clean.fillna(fallback_mu).to_numpy()

    # AR(1) discrete representation: x_t = a + b * x_{t-1} + e_t
    x_current = target_series[1:]
    x_prev = target_series[:-1]

    # 4. Safe OLS regression with LinAlgError catch
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            poly = np.polyfit(x_prev, x_current, 1)
            b = float(poly[0])
            a = float(poly[1])
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, RuntimeWarning):
        return {
            "theta": 0.0,
            "mu": round(fallback_mu, 2),
            "sigma": 0.0,
            "half_life_bars": 999.0,
            "z_score": 0.0,
            "is_mean_reverting": False,
            "residuals_mode": bool(use_residuals)
        }

    residuals = x_current - (a + b * x_prev)
    res_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 1e-4
    if not np.isfinite(res_std):
        res_std = 0.0

    # 5. Non-stationary, explosive, or NaN/Inf slope fallback
    if np.isnan(b) or np.isinf(b) or b >= 0.9999 or b <= 0.0:
        return {
            "theta": 0.0,
            "mu": round(fallback_mu, 2),
            "sigma": float(res_std),
            "half_life_bars": 999.0,
            "z_score": 0.0,
            "is_mean_reverting": False,
            "residuals_mode": bool(use_residuals)
        }

    # 6. Continuous parameters calculation
    effective_dt = dt if dt > 0 else 1.0
    theta = -np.log(b) / effective_dt
    mu_target = a / (1.0 - b)
    sigma = res_std * np.sqrt(-2.0 * np.log(b) / (effective_dt * (1.0 - b ** 2)))

    # Half-life: ln(2) / theta
    half_life = np.log(2.0) / theta if theta > 0 else 999.0

    # Equilibrium standard deviation: sigma_eq = sigma / sqrt(2 * theta)
    sigma_eq = sigma / np.sqrt(2.0 * theta) if theta > 0 else res_std
    if not np.isfinite(sigma_eq) or sigma_eq < 1e-6:
        sigma_eq = max(res_std, 1e-4)

    current_val = float(target_series[-1])
    z_score = (current_val - mu_target) / sigma_eq if sigma_eq > 0 else 0.0

    # Reconstruct true price equilibrium
    if use_residuals:
        true_mu = float(kalman_series[-1]) + mu_target
    else:
        true_mu = mu_target

    # 7. Final sanitization (Zero-NaN guarantee)
    safe_theta = float(theta) if np.isfinite(theta) else 0.0
    safe_true_mu = float(true_mu) if np.isfinite(true_mu) else fallback_mu
    safe_sigma = float(sigma) if np.isfinite(sigma) else 0.0
    safe_half_life = float(half_life) if np.isfinite(half_life) else 999.0
    safe_z_score = float(z_score) if np.isfinite(z_score) else 0.0

    return {
        "theta": round(safe_theta, 5),
        "mu": round(safe_true_mu, 2),
        "sigma": round(safe_sigma, 4),
        "half_life_bars": max(1.0, min(120.0, round(safe_half_life, 1))),
        "z_score": round(safe_z_score, 3),
        "is_mean_reverting": bool(safe_theta > 0.01),
        "residuals_mode": bool(use_residuals)
    }
