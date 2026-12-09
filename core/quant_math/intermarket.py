"""Intermarket Mathematical Correlation Matrix.

Computes real-time cross-asset statistical dynamics between Gold (XAU/USD)
and key macroeconomic drivers from MetaTrader 5 (Free of charge):
1. EUR/USD: Inverse proxy for the US Dollar Index (DXY)
2. USD/JPY: Direct proxy for US 10-Year Treasury Yields & Global Carry Trade
3. Dollar Momentum Index: Quantifies real-time Dollar strength
4. Integrated Macro Confluence: Blends EUR/USD Dollar momentum and USD/JPY Yield momentum.
Zero-NaN Hardened.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


def _align_pair_by_time(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    rolling_window: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Align two DataFrames on timestamp via inner join and return last rolling_window values."""
    if df1 is None or df2 is None or len(df1) == 0 or len(df2) == 0:
        return np.array([]), np.array([])

    has_time1 = "time" in df1.columns
    has_time2 = "time" in df2.columns

    if has_time1 and has_time2:
        s1 = df1[["time", "close"]].copy().rename(columns={"close": "c1"})
        s2 = df2[["time", "close"]].copy().rename(columns={"close": "c2"})
        merged = pd.merge(s1, s2, on="time").dropna()
        if len(merged) < rolling_window:
            return np.array([]), np.array([])
        sub = merged.iloc[-rolling_window:]
        return sub["c1"].to_numpy(dtype=float), sub["c2"].to_numpy(dtype=float)

    if isinstance(df1.index, pd.DatetimeIndex) and isinstance(df2.index, pd.DatetimeIndex):
        s1 = df1[["close"]].copy().rename(columns={"close": "c1"})
        s2 = df2[["close"]].copy().rename(columns={"close": "c2"})
        merged = pd.merge(s1, s2, left_index=True, right_index=True).dropna()
        if len(merged) < rolling_window:
            return np.array([]), np.array([])
        sub = merged.iloc[-rolling_window:]
        return sub["c1"].to_numpy(dtype=float), sub["c2"].to_numpy(dtype=float)

    # Fallback to positional tail alignment if no timestamps present
    min_len = min(len(df1), len(df2))
    if min_len < rolling_window:
        return np.array([]), np.array([])
    return (
        df1["close"].iloc[-rolling_window:].to_numpy(dtype=float),
        df2["close"].iloc[-rolling_window:].to_numpy(dtype=float)
    )


def compute_intermarket_metrics(
    gold_df: pd.DataFrame,
    eurusd_df: Optional[pd.DataFrame] = None,
    usdjpy_df: Optional[pd.DataFrame] = None,
    rolling_window: int = 20
) -> Dict[str, float]:
    """Compute rolling correlations and Dollar/Yield Momentum factors.

    Args:
        gold_df: DataFrame of XAU/USD closed bars with 'close' column.
        eurusd_df: DataFrame of EUR/USD closed bars with 'close' column.
        usdjpy_df: DataFrame of USD/JPY closed bars with 'close' column.
        rolling_window: Rolling window length (default 20 bars).

    Returns:
        dict: {
            "corr_gold_eurusd": Rolling correlation (-1.0 to 1.0),
            "corr_gold_usdjpy": Rolling correlation (-1.0 to 1.0),
            "dollar_momentum_zscore": Normalized momentum of US Dollar,
            "intermarket_confluence": float (-1.0 Bearish to +1.0 Bullish for Gold)
        }
    """
    n = len(gold_df) if gold_df is not None else 0
    if n < rolling_window:
        return {
            "corr_gold_eurusd": 0.65,  # Historical average correlation
            "corr_gold_usdjpy": -0.30,
            "dollar_momentum_zscore": 0.0,
            "intermarket_confluence": 0.0
        }

    # 1. EUR/USD Correlation & Dollar Momentum (EUR/USD is inverse Dollar proxy)
    corr_eur = 0.65
    dollar_mom = 0.0
    has_eur = False
    if eurusd_df is not None and len(eurusd_df) >= rolling_window:
        g_aligned, eur_aligned = _align_pair_by_time(gold_df, eurusd_df, rolling_window)
        if len(g_aligned) >= rolling_window:
            gold_ret = np.diff(np.log(g_aligned))
            eur_ret = np.diff(np.log(eur_aligned))
            if np.std(eur_ret) > 1e-6 and np.std(gold_ret) > 1e-6:
                corr_val = float(np.corrcoef(gold_ret, eur_ret)[0, 1])
                if np.isfinite(corr_val):
                    corr_eur = corr_val

        # Dollar strength is inverse of EUR/USD short-term return
        eur_close = eurusd_df["close"].dropna().values
        if len(eur_close) >= 6:
            eur_changes = np.diff(eur_close[-5:])
            std_c = float(np.std(eur_changes))
            mean_c = float(np.mean(eur_changes))
            if std_c > 1e-6:
                raw_mom = -mean_c / (std_c + 1e-6)
            elif abs(mean_c) > 1e-8:
                raw_mom = -3.0 if mean_c > 0 else 3.0
            else:
                raw_mom = 0.0
            dollar_mom = float(np.clip(raw_mom, -3.0, 3.0))
            has_eur = True

    # 2. USD/JPY Correlation & Yield Momentum (USD/JPY is Treasury Yield proxy)
    corr_jpy = -0.30
    jpy_mom = 0.0
    has_jpy = False
    if usdjpy_df is not None and len(usdjpy_df) >= rolling_window:
        g_aligned, jpy_aligned = _align_pair_by_time(gold_df, usdjpy_df, rolling_window)
        if len(g_aligned) >= rolling_window:
            gold_ret = np.diff(np.log(g_aligned))
            jpy_ret = np.diff(np.log(jpy_aligned))
            if np.std(jpy_ret) > 1e-6 and np.std(gold_ret) > 1e-6:
                corr_val = float(np.corrcoef(gold_ret, jpy_ret)[0, 1])
                if np.isfinite(corr_val):
                    corr_jpy = corr_val

        # Rising USD/JPY reflects rising yields (bearish for Gold)
        jpy_close = usdjpy_df["close"].dropna().values
        if len(jpy_close) >= 6:
            jpy_changes = np.diff(jpy_close[-5:])
            std_j = float(np.std(jpy_changes))
            mean_j = float(np.mean(jpy_changes))
            if std_j > 1e-6:
                raw_jpy = mean_j / (std_j + 1e-6)
            elif abs(mean_j) > 1e-8:
                raw_jpy = 3.0 if mean_j > 0 else -3.0
            else:
                raw_jpy = 0.0
            jpy_mom = float(np.clip(raw_jpy, -3.0, 3.0))
            has_jpy = True

    # 3. Macro Confluence Score Synthesis
    # If Dollar is falling (dollar_mom < 0) and Yields falling (jpy_mom < 0) -> Bullish Gold (+1)
    # If Dollar is surging (dollar_mom > 0) and Yields surging (jpy_mom > 0) -> Bearish Gold (-1)
    if has_eur and has_jpy:
        combined_mom = 0.60 * dollar_mom + 0.40 * jpy_mom
    elif has_eur:
        combined_mom = dollar_mom
    elif has_jpy:
        combined_mom = jpy_mom
    else:
        combined_mom = 0.0

    confluence = -float(np.tanh(combined_mom))

    return {
        "corr_gold_eurusd": round(float(corr_eur), 3),
        "corr_gold_usdjpy": round(float(corr_jpy), 3),
        "dollar_momentum_zscore": round(float(np.clip(dollar_mom, -3.0, 3.0)), 2),
        "intermarket_confluence": round(float(confluence), 3)
    }
