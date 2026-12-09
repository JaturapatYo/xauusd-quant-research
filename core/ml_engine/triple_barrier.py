"""Marcos López de Prado's Triple Barrier Labeling Method.

Implements Chapter 3 of 'Advances in Financial Machine Learning':
- Horizontal Take Profit Barrier: (+2.0 * ATR for Long, -2.0 * ATR for Short)
- Horizontal Stop Loss Barrier: (-1.5 * ATR for Long, +1.5 * ATR for Short)
- Vertical Barrier: Statistical Half-Life Time Barrier (\tau_{half} bars)

Eliminates look-ahead bias and fixes asymmetric risk/reward penalty on short bets.
"""

from typing import Optional, Sequence, Union
import numpy as np
import pandas as pd


def apply_triple_barrier_labeling(
    df: pd.DataFrame,
    tp_atr_multiple: Union[float, int, pd.Series, np.ndarray] = 2.0,
    sl_atr_multiple: float = 1.5,
    half_life_bars: int = 24,
    direction: Optional[Union[int, float, Sequence[int], pd.Series, np.ndarray]] = None,
) -> pd.Series:
    """Label historical events using the Directional Triple Barrier Method.

    Args:
        df: DataFrame with OHLCV data (['high', 'low', 'close', 'atr']).
        tp_atr_multiple: Take Profit multiple of ATR (default 2.0).
        sl_atr_multiple: Stop Loss multiple of ATR (default 1.5).
        half_life_bars: Vertical barrier (maximum holding period in bars).
        direction: Trade direction per bar:
            +1 : Long trade (TP upper = entry + tp*atr, SL lower = entry - sl*atr)
            -1 : Short trade (TP lower = entry - tp*atr, SL upper = entry + sl*atr)
             0 : Neutral / No bet (label = 0)
            Can be a scalar int (1 or -1) or a 1D sequence matching len(df).
            If omitted or None, defaults to 1 (Long) for backward compatibility.

    Returns:
        pd.Series:
            +1 : Touched Take Profit Barrier first (Trade Succeeded / Win)
            -1 : Touched Stop Loss Barrier first (Trade Failed / Loss)
             0 : Reached Vertical Time Barrier without touching either (Timeout/Stall)
    """
    n = len(df)
    if n == 0:
        return pd.Series([], dtype=int, name="triple_barrier_label")
    if n == 1:
        return pd.Series([0], index=df.index, dtype=int, name="triple_barrier_label")

    # Disambiguation: Check if direction was passed positionally as second parameter
    if direction is None:
        if isinstance(tp_atr_multiple, (pd.Series, np.ndarray, list, tuple)):
            direction = tp_atr_multiple
            tp_atr_multiple = 2.0
        elif isinstance(tp_atr_multiple, (int, np.integer)) and tp_atr_multiple in (-1, 0):
            direction = tp_atr_multiple
            tp_atr_multiple = 2.0
        else:
            direction = 1

    tp_mult = float(tp_atr_multiple)
    sl_mult = float(sl_atr_multiple)
    hl_bars = int(half_life_bars)

    # Standardize direction to 1D integer numpy array of length n
    if isinstance(direction, (pd.Series, np.ndarray, list, tuple)):
        dir_arr = np.asarray(direction, dtype=int)
        if len(dir_arr) != n:
            raise ValueError(f"Length of direction ({len(dir_arr)}) must match df ({n})")
    else:
        dir_arr = np.full(n, int(direction), dtype=int)

    # Column resolution (support upper and lower case)
    close_col = "close" if "close" in df.columns else ("Close" if "Close" in df.columns else None)
    high_col = "high" if "high" in df.columns else ("High" if "High" in df.columns else None)
    low_col = "low" if "low" in df.columns else ("Low" if "Low" in df.columns else None)
    atr_col = "atr" if "atr" in df.columns else ("ATR" if "ATR" in df.columns else None)

    if not close_col or not high_col or not low_col:
        raise ValueError("DataFrame must contain 'close', 'high', and 'low' columns")

    closes = df[close_col].values
    highs = df[high_col].values
    lows = df[low_col].values
    atrs = df[atr_col].values if atr_col else np.full(n, 2.5)

    labels = np.zeros(n, dtype=int)

    for i in range(n - 1):
        d = dir_arr[i]
        if d == 0:
            labels[i] = 0
            continue

        entry_price = closes[i]
        cur_atr = float(atrs[i]) if (np.isfinite(atrs[i]) and atrs[i] > 0) else 2.5

        if d > 0:  # Long bet
            tp_barrier = entry_price + (tp_mult * cur_atr)
            sl_barrier = entry_price - (sl_mult * cur_atr)
        else:      # Short bet (d < 0)
            tp_barrier = entry_price - (tp_mult * cur_atr)
            sl_barrier = entry_price + (sl_mult * cur_atr)

        # Look forward up to vertical barrier
        end_idx = min(n, i + 1 + hl_bars) if hl_bars > 0 else (i + 1)
        touched_label = 0

        for j in range(i + 1, end_idx):
            bar_high = highs[j]
            bar_low = lows[j]

            if d > 0:  # Long
                hit_tp = bar_high >= tp_barrier
                hit_sl = bar_low <= sl_barrier
            else:      # Short
                hit_tp = bar_low <= tp_barrier
                hit_sl = bar_high >= sl_barrier

            if hit_sl and hit_tp:
                # If both hit in the same bar, assume worst-case (SL touched first)
                touched_label = -1
                break
            elif hit_sl:
                touched_label = -1
                break
            elif hit_tp:
                touched_label = 1
                break

        labels[i] = touched_label

    return pd.Series(labels, index=df.index, name="triple_barrier_label")


def create_meta_labels(
    primary_predictions: Union[np.ndarray, pd.Series, Sequence[int]],
    triple_barrier_outcomes: Union[np.ndarray, pd.Series, Sequence[int]],
    is_directional: bool = True
) -> np.ndarray:
    """Create binary Meta-Labels for Stage 2 Sniper Classifier.

    A meta-label is 1 if the primary model's bet was correct (hit TP before SL), and 0 otherwise.

    Args:
        primary_predictions: 1D array of primary model bets (+1 for Buy, -1 for Sell, 0 for None).
        triple_barrier_outcomes: 1D array of actual outcomes (+1 hit TP/Win, -1 hit SL/Loss, 0 timeout).
        is_directional: If True (default), outcomes are already directional where +1 is Win.
            If False, uses legacy mapping where -1 outcome maps to win for short bets.

    Returns:
        np.ndarray: Binary array (1 = Bet Succeeded, 0 = Bet Failed/Stalled).
    """
    preds = np.asarray(primary_predictions)
    outcomes = np.asarray(triple_barrier_outcomes)

    if len(preds) != len(outcomes):
        raise ValueError(
            f"Shape mismatch: primary_predictions has length {len(preds)}, "
            f"but triple_barrier_outcomes has length {len(outcomes)}"
        )

    if is_directional:
        # Directional barrier labeling: outcome == 1 is a WIN for any active bet (long or short)
        meta_labels = np.where((preds != 0) & (outcomes == 1), 1, 0)
    else:
        # Legacy direction-agnostic barrier mapping
        meta_labels = np.where((preds == 1) & (outcomes == 1), 1, 0)
        meta_labels = np.where((preds == -1) & (outcomes == -1), 1, meta_labels)

    return meta_labels
