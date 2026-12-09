"""Quantitative Mathematics Suite.

Combines the 4 mathematical pillars and intermarket metrics into a single feature matrix:
1. Fractal / Hurst Exponent & Variance Ratio + Fractional Differentiation (d=0.38)
2. Ornstein-Uhlenbeck Process & Half-Life on Kalman Residuals (Noise-Free)
3. GARCH(1,1) & Yang-Zhang Volatility
4. Kalman Filter Denoising & Dynamic VWAP Bands
5. Intermarket Correlation Matrix
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

from core.quant_math.fractal_hurst import analyze_fractal_regime, compute_hurst_exponent
from core.quant_math.fractional_diff import compute_fractional_diff_latest, fractional_diff_series
from core.quant_math.mean_reversion_ou import fit_ornstein_uhlenbeck
from core.quant_math.volatility_garch import compute_garch_volatility, compute_yang_zhang_volatility, compute_atr
from core.quant_math.state_kalman import KalmanStateFilter, compute_dynamic_vwap
from core.quant_math.intermarket import compute_intermarket_metrics

__all__ = [
    "analyze_fractal_regime",
    "compute_hurst_exponent",
    "compute_fractional_diff_latest",
    "fractional_diff_series",
    "fit_ornstein_uhlenbeck",
    "compute_garch_volatility",
    "compute_yang_zhang_volatility",
    "compute_atr",
    "KalmanStateFilter",
    "compute_dynamic_vwap",
    "compute_intermarket_metrics",
    "compute_full_quant_snapshot"
]


def compute_full_quant_snapshot(
    gold_df: pd.DataFrame,
    eurusd_df: Optional[pd.DataFrame] = None,
    usdjpy_df: Optional[pd.DataFrame] = None,
    kalman_filter: Optional[KalmanStateFilter] = None,
    m15_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """Compute complete quantitative feature vector for the latest closed bar.

    Supports Multi-Timeframe Confluence: M15 Macro Regime + M1 Sniper Execution.
    Calibrates Ornstein-Uhlenbeck on 2D Kalman Residuals to eliminate Bid-Ask Bounce.
    Extracts d=0.38 Fractional Differentiation on M15 bars for stationary long memory.
    Zero-NaN guaranteed.
    """
    if len(gold_df) < 50:
        return {}

    close_prices = gold_df["close"].values
    valid_closes = close_prices[np.isfinite(close_prices)]
    current_close = float(valid_closes[-1]) if len(valid_closes) > 0 else 0.0

    # 1. Fractal & Chaos (Use M15 macro bars if provided for robust non-noisy regime)
    regime_closes = m15_df["close"].values if (m15_df is not None and len(m15_df) >= 50) else close_prices
    fractal = analyze_fractal_regime(regime_closes)

    # 1.1 Fractional Differentiation (d=0.38) on M15 bars (preserves memory while stationary)
    m15_closes = m15_df["close"].values if (m15_df is not None and len(m15_df) >= 30) else close_prices
    frac_diff_m15 = compute_fractional_diff_latest(m15_closes, d=0.38)
    safe_frac_diff = float(frac_diff_m15) if np.isfinite(frac_diff_m15) else 0.0

    # 2. Kalman Filter Denoising across price history
    kf = kalman_filter or KalmanStateFilter()
    kalman_dict = kf.filter_series(close_prices)
    kalman_prices = kalman_dict.get("filtered_prices", np.array([]))
    kalman_velocities = kalman_dict.get("velocities", np.array([]))

    denoised_price = float(kalman_prices[-1]) if len(kalman_prices) > 0 else current_close
    velocity = float(kalman_velocities[-1]) if len(kalman_velocities) > 0 else 0.0

    # 3. Ornstein-Uhlenbeck on 2D Kalman Residuals (e_t = P_t - P_kalman)
    # Eliminates Bid-Ask bounce from high-frequency microstructure!
    ou = fit_ornstein_uhlenbeck(close_prices, dt=1.0, kalman_series=kalman_prices)

    # 4. Stochastic Volatility & ATR (M1 micro ATR + M15 structural ATR)
    garch = compute_garch_volatility(close_prices)
    yz_vol = compute_yang_zhang_volatility(gold_df)
    atr = compute_atr(gold_df)
    atr_m15 = compute_atr(m15_df) if (m15_df is not None and len(m15_df) >= 15) else round(atr * 2.8, 2)

    # 5. Dynamic VWAP & Institutional Bands
    vwap_metrics = compute_dynamic_vwap(gold_df)

    # 6. Intermarket Metrics
    intermarket = compute_intermarket_metrics(gold_df, eurusd_df, usdjpy_df)

    # Combined dictionary with strict native Python types (Zero-NaN and JSON-safe)
    features = {
        "price_close": float(current_close),
        "atr": float(atr),
        "atr_m15": float(atr_m15),
        # Pillar 1
        "hurst_exponent": float(fractal["hurst_exponent"]),
        "variance_ratio": float(fractal["variance_ratio"]),
        "market_regime": str(fractal["market_regime"]),
        "is_tradeable": bool(fractal["is_tradeable"]),
        "frac_diff_m15": float(safe_frac_diff),
        # Pillar 2 (Kalman Residuals O-U)
        "ou_theta": float(ou["theta"]),
        "ou_mu": float(ou["mu"]),
        "ou_half_life_bars": float(ou["half_life_bars"]),
        "ou_z_score": float(ou["z_score"]),
        "ou_residuals_mode": bool(ou.get("residuals_mode", True)),
        # Pillar 3
        "garch_current_vol": float(garch["current_vol"]),
        "garch_forecast_vol": float(garch["forecast_vol"]),
        "yang_zhang_vol": float(yz_vol),
        # Pillar 4
        "kalman_price": float(denoised_price),
        "kalman_velocity": float(velocity),
        "vwap": float(vwap_metrics["vwap"]),
        "vwap_z_score": float(vwap_metrics["vwap_z_score"]),
        # Intermarket
        "corr_gold_eurusd": float(intermarket["corr_gold_eurusd"]),
        "corr_gold_usdjpy": float(intermarket["corr_gold_usdjpy"]),
        "dollar_momentum_zscore": float(intermarket["dollar_momentum_zscore"]),
        "intermarket_confluence": float(intermarket["intermarket_confluence"])
    }

    return features
