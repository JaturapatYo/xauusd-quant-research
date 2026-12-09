"""Acceptance metrics G1-G7 for v3 (spec section 1), computed on daily equity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.stats import deflated_sharpe

STRESS_PERIODS = {
    "GFC_2008": ("2008-01-01", "2009-03-31"),
    "GOLD_PEAK_2011": ("2011-07-01", "2011-12-31"),
    "GOLD_CRASH_2013": ("2013-01-01", "2013-12-31"),
    "COVID_2020": ("2020-02-01", "2020-08-31"),
    "GEOPOLITICS_2022_2026": ("2022-02-01", "2026-10-16"),
}


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 2 and r.std(ddof=1) > 0 else float("nan")


def max_dd(eq: pd.Series) -> float:
    return float((eq / eq.cummax() - 1).min()) if len(eq) else 0.0


def cagr(eq: pd.Series) -> float:
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) if yrs > 0 and eq.iloc[0] > 0 else float("nan")


def rolling_12m_positive(eq: pd.Series) -> float:
    r12 = eq / eq.shift(252) - 1
    r12 = r12.dropna()
    return float((r12 > 0).mean()) if len(r12) else float("nan")


def calendar_years(eq: pd.Series, start_capital: float) -> dict:
    out, prev = {}, start_capital
    for y, g in eq.groupby(eq.index.year):
        out[int(y)] = round(float(g.iloc[-1] / prev - 1), 4)
        prev = g.iloc[-1]
    return out


def monthly_block_ci(r: pd.Series, n_boot: int = 5000, seed: int = 3) -> tuple[float, float]:
    """95% CI of the mean daily return, resampling whole calendar months."""
    r = r.dropna()
    groups = [g.to_numpy() for _, g in r.groupby([r.index.year, r.index.month])]
    if len(groups) < 6:
        return float("nan"), float("nan")
    sums = np.array([g.sum() for g in groups]); cnts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def buy_and_hold(daily_close: pd.Series, start: str, end: str) -> dict:
    p = daily_close[(daily_close.index >= start) & (daily_close.index <= end)]
    r = p.pct_change().dropna()
    eq = p / p.iloc[0]
    return {"sharpe": round(sharpe(r), 3), "cagr": round(cagr(eq), 4), "max_dd": round(max_dd(eq), 4)}


def evaluate(eq: pd.Series, start_capital: float, bh: dict, n_trials: int,
             sr_var: float | None = None) -> dict:
    r = eq.pct_change().dropna()
    first = eq.iloc[0] / start_capital - 1
    r = pd.concat([pd.Series([first], index=[eq.index[0]]), r])
    lo, hi = monthly_block_ci(r)
    yrs = calendar_years(eq, start_capital)
    m = {
        "days": int(len(r)),
        "cagr": round(cagr(pd.concat([pd.Series([start_capital], index=[eq.index[0] - pd.Timedelta(days=1)]), eq])), 4),
        "vol_ann": round(float(r.std(ddof=1) * np.sqrt(252)), 4),
        "sharpe": round(sharpe(r), 3),
        "max_dd": round(max_dd(pd.concat([pd.Series([start_capital], index=[eq.index[0] - pd.Timedelta(days=1)]), eq])), 4),
        "rolling_12m_positive": round(rolling_12m_positive(eq), 3),
        "worst_year": min(yrs.values()) if yrs else float("nan"),
        "years": yrs,
        "dsr": round(deflated_sharpe(r.to_numpy(), n_trials, sr_var), 4),
        "ci95_mean_daily": (round(lo, 6), round(hi, 6)),
        "bh_sharpe": bh["sharpe"],
    }
    m["criteria"] = {
        "G1_sharpe_gt_1.15_and_bh": bool(m["sharpe"] > 1.15 and m["sharpe"] > bh["sharpe"]),
        "G2_maxdd_le_20": bool(m["max_dd"] >= -0.20),
        "G3_rolling12_ge_70": bool(m["rolling_12m_positive"] >= 0.70),
        "G4_worst_year_ge_-10": bool(m["worst_year"] >= -0.10),
        "G5_dsr_ge_0.95": bool(m["dsr"] >= 0.95),
        "G6_ci_low_gt_0": bool(lo > 0),
        "G7_days_ge_500": bool(m["days"] >= 500),
    }
    m["passed_all"] = all(m["criteria"].values())
    return m
