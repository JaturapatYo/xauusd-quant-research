"""Pre-registered trend signals S1-S9 (docs/V3_SWING_SPEC_PREREGISTRATION_TH.md, section 4).

All lookbacks are in TRADING DAYS and use only completed daily bars plus the current
price, so the value at bar t never depends on anything after bar t's close.

Signals are in [-1, +1] and symmetric: positive = BUY trend, negative = SELL trend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TSMOM_LOOKBACKS = (21, 63, 126, 252)
STRATEGY_IDS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")
STRATEGY_NAMES = {
    "S1": "TSMOM_ENS_SIGN", "S2": "TSMOM_ENS_CONT", "S3": "TSMOM_12M",
    "S4": "DONCHIAN_55_20", "S5": "DONCHIAN_20_10", "S6": "DONCHIAN_100_50",
    "S7": "MA_50_200", "S8": "MA_20_100", "S9": "ENSEMBLE_S1_S4_S7",
}
DONCHIAN_PARAMS = {"S4": (55, 20), "S5": (20, 10), "S6": (100, 50)}
MA_PARAMS = {"S7": (50, 200), "S8": (20, 100)}
SIGMA_SPAN_DAYS = 60
ATR_DAYS = 20
WARMUP_DAYS = 260  # enough completed days for every indicator


def daily_from_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Aggregate intraday (or daily) bars into server-day OHLC."""
    t = pd.to_datetime(bars["time"])
    g = bars.assign(date=t.dt.normalize()).groupby("date")
    return pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(),
        "low": g["low"].min(), "close": g["close"].last(),
    })


def daily_indicators(daily: pd.DataFrame) -> pd.DataFrame:
    """Indicators per completed day (row d uses days <= d only)."""
    d = daily.copy()
    logret = np.log(d["close"]).diff()
    d["sigma_d"] = logret.ewm(span=SIGMA_SPAN_DAYS, adjust=False, min_periods=SIGMA_SPAN_DAYS).std()
    d["sigma_ann"] = d["sigma_d"] * np.sqrt(252.0)
    prev_close = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - prev_close).abs(), (d["low"] - prev_close).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1.0 / ATR_DAYS, adjust=False, min_periods=ATR_DAYS).mean()  # Wilder
    for n in {n for pair in DONCHIAN_PARAMS.values() for n in pair}:
        d[f"hh_{n}"] = d["high"].rolling(n).max()
        d[f"ll_{n}"] = d["low"].rolling(n).min()
    for n in {n for pair in MA_PARAMS.values() for n in pair}:
        d[f"sma_{n}"] = d["close"].rolling(n).mean()
    return d


def last_completed_day_index(bar_times: pd.Series, day_index: pd.DatetimeIndex) -> np.ndarray:
    """For each bar, position of the last daily row strictly before the bar's server date."""
    bar_dates = pd.to_datetime(bar_times).dt.normalize().to_numpy()
    return np.searchsorted(day_index.to_numpy(), bar_dates, side="left") - 1


def _donchian_state(price: np.ndarray, hh: np.ndarray, ll_entry: np.ndarray,
                    ll_exit: np.ndarray, hh_exit: np.ndarray) -> np.ndarray:
    """Stateful breakout: enter on N-day breakout, exit on M-day opposite extreme."""
    out = np.zeros(len(price))
    pos = 0.0
    for i in range(len(price)):
        p = price[i]
        if not (np.isfinite(hh[i]) and np.isfinite(ll_entry[i]) and np.isfinite(ll_exit[i]) and np.isfinite(hh_exit[i])):
            out[i] = 0.0
            continue
        if p > hh[i]:
            pos = 1.0
        elif p < ll_entry[i]:
            pos = -1.0
        elif pos > 0 and p < ll_exit[i]:
            pos = 0.0
        elif pos < 0 and p > hh_exit[i]:
            pos = 0.0
        out[i] = pos
    return out


def compute_signals(bars: pd.DataFrame, daily_ind: pd.DataFrame) -> pd.DataFrame:
    """Signals S1..S9 for every bar, evaluated at the bar's CLOSE.

    bars needs columns time, close. daily_ind comes from daily_indicators().
    Rows before WARMUP_DAYS of completed history are 0 (flat).
    """
    k = last_completed_day_index(bars["time"], daily_ind.index)
    valid = k >= WARMUP_DAYS
    kk = np.clip(k, 0, len(daily_ind) - 1)
    price = bars["close"].to_numpy(float)
    closes = daily_ind["close"].to_numpy(float)
    sigma_d = daily_ind["sigma_d"].to_numpy(float)[kk]

    out = pd.DataFrame(index=bars.index)
    sign_votes, cont_votes = [], []
    for L in TSMOM_LOOKBACKS:
        ref = closes[np.clip(kk - L + 1, 0, None)]
        r = np.log(price / ref)
        sign_votes.append(np.sign(r))
        cont_votes.append(np.clip(r / (sigma_d * np.sqrt(L)), -1.0, 1.0))
    out["S1"] = np.mean(sign_votes, axis=0)
    out["S2"] = np.nan_to_num(np.mean(cont_votes, axis=0))
    out["S3"] = sign_votes[-1]

    for sid, (n_entry, n_exit) in DONCHIAN_PARAMS.items():
        col = lambda name: daily_ind[name].to_numpy(float)[kk]
        out[sid] = _donchian_state(price, col(f"hh_{n_entry}"), col(f"ll_{n_entry}"),
                                   col(f"ll_{n_exit}"), col(f"hh_{n_exit}"))
    for sid, (fast, slow) in MA_PARAMS.items():
        f = daily_ind[f"sma_{fast}"].to_numpy(float)[kk]
        s = daily_ind[f"sma_{slow}"].to_numpy(float)[kk]
        out[sid] = np.nan_to_num(np.sign(f - s))
    out["S9"] = (out["S1"] + out["S4"] + out["S7"]) / 3.0

    out.loc[~valid, list(STRATEGY_IDS)] = 0.0
    out["day_k"] = k
    out["sigma_ann"] = daily_ind["sigma_ann"].to_numpy(float)[kk]
    out["atr"] = daily_ind["atr"].to_numpy(float)[kk]
    return out.fillna(0.0)
