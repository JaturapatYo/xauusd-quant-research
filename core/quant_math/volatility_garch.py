"""Pillar 3: Stochastic Volatility & Range Dynamics.

Implements:
1. GARCH(1,1) Volatility Forecasting (Volatility clustering detection)
2. Yang-Zhang Range Volatility (14x more efficient than Close-to-Close)
3. Average True Range (ATR) with harmonized Wilder's smoothing (alpha = 1.0 / period)
Zero-NaN Hardened.
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd

try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False


def compute_yang_zhang_volatility(df: pd.DataFrame, window: int = 20) -> float:
    """Compute Yang-Zhang Drift-Independent Range Volatility.

    Args:
        df: DataFrame with ['open', 'high', 'low', 'close'] columns.
        window: Rolling window size.

    Returns:
        float: Yang-Zhang annualized or bar-level volatility.
    """
    if df is None or len(df) < window:
        return 0.01

    required_cols = {"open", "high", "low", "close"}
    if not required_cols.issubset(df.columns):
        return 0.01

    sub_df = df.iloc[-window:][["open", "high", "low", "close"]].copy()
    if sub_df.isna().any().any() or (sub_df <= 0).any().any():
        return 0.01

    # Log price transformations
    o = np.log(sub_df["open"])
    h = np.log(sub_df["high"])
    l = np.log(sub_df["low"])
    c = np.log(sub_df["close"])
    c_prev = c.shift(1).dropna()
    o_cur = o.iloc[1:]
    h_cur = h.iloc[1:]
    l_cur = l.iloc[1:]
    c_cur = c.iloc[1:]

    n = len(c_prev)
    if n < 5:
        return 0.01

    k = 0.34 / (1.34 + (n + 1) / (n - 1))

    # Overnight variance (close to open)
    v_open = float(np.var(o_cur.values - c_prev.values, ddof=1))

    # Open to close variance
    v_close = float(np.var(c_cur.values - o_cur.values, ddof=1))

    # Rogers-Satchell variance
    u = h_cur.values - o_cur.values
    d = l_cur.values - o_cur.values
    v_rs = float(np.mean(u * (u - (c_cur.values - o_cur.values)) + d * (d - (c_cur.values - o_cur.values))))

    yz_var = v_open + k * v_close + (1.0 - k) * v_rs
    if not np.isfinite(yz_var) or yz_var < 0.0:
        return 0.01

    yz_vol = np.sqrt(yz_var)
    if not np.isfinite(yz_vol):
        return 0.01

    return round(float(yz_vol), 5)


def compute_garch_volatility(price_series: np.ndarray) -> Dict[str, float]:
    """Fit GARCH(1,1) model on returns and forecast next-step conditional volatility.

    Args:
        price_series: 1D array of close prices (at least 60 bars).

    Returns:
        dict: {
            "current_vol": Current conditional volatility,
            "forecast_vol": Next bar forecasted volatility,
            "persistence": Persistence parameter (\\alpha + \\beta)
        }
    """
    prices = np.asarray(price_series, dtype=float)
    valid_prices = prices[np.isfinite(prices)]
    n = len(valid_prices)
    if n < 50 or np.any(valid_prices <= 0):
        return {"current_vol": 0.005, "forecast_vol": 0.005, "persistence": 0.85}

    # Percentage returns for numerical stability in GARCH
    returns = 100.0 * np.diff(np.log(valid_prices))
    clean_returns = returns[np.isfinite(returns)]
    if len(clean_returns) < 40 or np.std(clean_returns) < 1e-8:
        return {"current_vol": 0.005, "forecast_vol": 0.005, "persistence": 0.85}

    if ARCH_AVAILABLE:
        try:
            # GARCH(1,1) with Constant mean
            model = arch_model(clean_returns, vol="Garch", p=1, q=1, mean="Constant", rescale=False)
            res = model.fit(disp="off", show_warning=False)

            alpha = float(res.params.get("alpha[1]", 0.08))
            beta = float(res.params.get("beta[1]", 0.88))
            persistence = alpha + beta

            # 1-step ahead conditional variance forecast
            forecast = res.forecast(horizon=1)
            var_forecast = float(forecast.variance.iloc[-1].values[0])
            vol_forecast = (np.sqrt(max(0.0, var_forecast)) / 100.0) if np.isfinite(var_forecast) else 0.005

            current_cond_vol = float(res.conditional_volatility.iloc[-1]) / 100.0

            if (np.isfinite(current_cond_vol) and current_cond_vol > 0 and
                np.isfinite(vol_forecast) and vol_forecast > 0 and
                np.isfinite(persistence)):
                return {
                    "current_vol": round(float(current_cond_vol), 5),
                    "forecast_vol": round(float(vol_forecast), 5),
                    "persistence": round(float(persistence), 4)
                }
        except Exception:
            pass

    # Exponential Weighted Moving Average (EWMA) fallback with strict Zero-NaN safety
    returns_series = pd.Series(clean_returns).dropna()
    if len(returns_series) > 1:
        std_val = returns_series.ewm(span=20).std().iloc[-1]
        ewma_vol = (float(std_val) / 100.0) if (np.isfinite(std_val) and std_val > 0) else 0.005
    else:
        ewma_vol = 0.005

    return {
        "current_vol": round(float(ewma_vol), 5),
        "forecast_vol": round(float(ewma_vol), 5),
        "persistence": 0.90
    }


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Compute Average True Range (ATR) in price points using Wilder's smoothing.

    Harmonized with core/strategy_v3/signals.py:46 (alpha = 1.0 / period).

    Args:
        df: DataFrame with ['high', 'low', 'close']
        period: Smoothing period (default 14)

    Returns:
        float: ATR in dollar/point value
    """
    if df is None or len(df) < period + 1:
        return 2.50  # Sensible default for XAU/USD ($2.50)

    required_cols = {"high", "low", "close"}
    if not required_cols.issubset(df.columns):
        return 2.50

    sub = df[["high", "low", "close"]].dropna()
    if len(sub) < period + 1:
        return 2.50

    high = sub["high"].values
    low = sub["low"].values
    close = sub["close"].values

    tr1 = high[1:] - low[1:]
    tr2 = np.abs(high[1:] - close[:-1])
    tr3 = np.abs(low[1:] - close[:-1])

    tr = np.maximum(tr1, np.maximum(tr2, tr3))

    # Harmonized Wilder's smoothing (alpha = 1.0 / period)
    atr_series = pd.Series(tr).ewm(alpha=1.0 / max(1, period), adjust=False).mean()
    atr = float(atr_series.iloc[-1]) if len(atr_series) > 0 else 2.50

    if not np.isfinite(atr) or atr <= 0:
        return 2.50

    # Scale-aware floor: preserve FX precision (e.g. 0.0025) while keeping 2-decimal behavior for GOLD
    if float(close[-1]) < 20.0:
        return max(1e-5, round(float(atr), 5))
    return max(0.50, round(float(atr), 2))
