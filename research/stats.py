"""Statistical validation for trading strategies.

References:
- Bailey & Lopez de Prado (2012) "The Sharpe Ratio Efficient Frontier" (PSR)
- Bailey & Lopez de Prado (2014) "The Deflated Sharpe Ratio" (DSR)
- Politis & Romano (1994) stationary/block bootstrap
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

EULER_GAMMA = 0.5772156649015329


def probabilistic_sharpe(sr: float, n: int, skew: float, kurt: float, sr_benchmark: float = 0.0) -> float:
    """P(true SR > benchmark) given an observed per-period SR (non-annualised).

    kurt is the full (non-excess) kurtosis.
    """
    if n < 3:
        return float("nan")
    denom = np.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2))
    return float(st.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum SR among n_trials unskilled strategies (DSR benchmark SR*)."""
    if n_trials <= 1:
        return 0.0
    z1 = st.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = st.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(returns: np.ndarray, n_trials: int, sr_variance_across_trials: float | None = None) -> float:
    """DSR: PSR against the SR expected from the best of n_trials pure-noise strategies."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if len(r) < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    var_sr = sr_variance_across_trials if sr_variance_across_trials is not None else 1.0 / (len(r) - 1)
    sr_star = expected_max_sharpe(n_trials, var_sr)
    return probabilistic_sharpe(sr, len(r), st.skew(r), st.kurtosis(r, fisher=False), sr_star)


def block_bootstrap_mean_ci(x: np.ndarray, groups: np.ndarray, n_boot: int = 4000,
                            alpha: float = 0.05, seed: int = 7) -> tuple[float, float, float]:
    """CI for the mean resampling whole groups (e.g. trading days) to respect dependence.

    Returns (lo, hi, p_value_mean<=0).
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x": x, "g": groups})
    g = df.groupby("g")["x"].agg(["sum", "count"])
    sums, cnts = g["sum"].to_numpy(), g["count"].to_numpy()
    k = len(sums)
    if k < 5:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, k, size=(n_boot, k))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), float((means <= 0).mean())


def max_drawdown(cum: np.ndarray) -> float:
    peak = np.maximum.accumulate(cum)
    return float((cum - peak).min()) if len(cum) else 0.0


def trade_summary(trades: pd.DataFrame, n_trials: int = 1, label: str = "") -> dict:
    """Core performance + significance metrics on a trade list with columns r, time."""
    if trades is None or trades.empty:
        return {"label": label, "n": 0}
    r = trades["r"].to_numpy(float)
    days = pd.to_datetime(trades["time"]).dt.floor("D").to_numpy()
    wins, losses = r[r > 0], r[r <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else float("inf")
    t_stat, p_two = st.ttest_1samp(r, 0.0) if len(r) > 2 else (np.nan, np.nan)
    lo, hi, p_boot = block_bootstrap_mean_ci(r, days)

    daily = pd.Series(r, index=pd.to_datetime(trades["time"])).resample("D").sum()
    daily = daily[daily.index.dayofweek < 5]
    sharpe_ann = daily.mean() / daily.std(ddof=1) * np.sqrt(252) if daily.std(ddof=1) > 0 else np.nan
    span_years = max(1e-9, (pd.to_datetime(trades["time"]).max() - pd.to_datetime(trades["time"]).min()).days / 365.25)

    return {
        "label": label,
        "n": int(len(r)),
        "trades_per_year": round(len(r) / span_years, 1),
        "win_rate": round(float((r > 0).mean()), 4),
        "avg_win_r": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "avg_loss_r": round(float(losses.mean()), 3) if len(losses) else 0.0,
        "expectancy_r": round(float(r.mean()), 4),
        "ci95_r": (round(lo, 4), round(hi, 4)),
        "p_value_boot": round(p_boot, 4),
        "t_stat": round(float(t_stat), 2),
        "profit_factor": round(float(pf), 3),
        "total_r": round(float(r.sum()), 1),
        "max_dd_r": round(max_drawdown(np.cumsum(r)), 1),
        "sharpe_ann_daily": round(float(sharpe_ann), 2),
        "dsr": round(deflated_sharpe(r, n_trials), 4),
    }


def compounded_equity(trades: pd.DataFrame, risk_fraction: float) -> dict:
    """Equity path when risking `risk_fraction` of equity per trade (sequential book only)."""
    if trades.empty:
        return {}
    eq = np.cumprod(1.0 + risk_fraction * trades["r"].to_numpy(float))
    years = max(1e-9, (pd.to_datetime(trades["time"]).max() - pd.to_datetime(trades["time"]).min()).days / 365.25)
    peak = np.maximum.accumulate(eq)
    return {
        "risk_fraction": risk_fraction,
        "final_multiple": round(float(eq[-1]), 3),
        "cagr": round(float(eq[-1] ** (1 / years) - 1), 4) if eq[-1] > 0 else -1.0,
        "max_dd_pct": round(float(((eq - peak) / peak).min()), 4),
    }


def classification_summary(y: np.ndarray, p: np.ndarray, label: str = "") -> dict:
    """Out-of-sample probabilistic accuracy of a classifier."""
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    y = np.asarray(y, int)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    base = y.mean()
    brier = brier_score_loss(y, p)
    brier_ref = base * (1 - base)
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
    # Mann-Whitney based z-test for AUC != 0.5
    n1, n0 = y.sum(), len(y) - y.sum()
    se = np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0)) if n1 and n0 else np.nan
    return {
        "label": label,
        "n": int(len(y)),
        "base_rate": round(float(base), 4),
        "auc": round(float(auc), 4),
        "auc_p_value": round(float(2 * (1 - st.norm.cdf(abs(auc - 0.5) / se))), 4) if se == se else np.nan,
        "brier": round(float(brier), 4),
        "brier_skill": round(float(1 - brier / brier_ref), 4) if brier_ref > 0 else np.nan,
        "log_loss": round(float(log_loss(y, p)), 4),
        "accuracy_at_0.5": round(float(((p >= 0.5) == y).mean()), 4),
    }
