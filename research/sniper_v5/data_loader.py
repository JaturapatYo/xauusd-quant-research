"""Strictly causal data loader and Blind Vault guard for Sniper v5 research.

Enforces temporal isolation matching data/research/blind_vault/vault_manifest.json:
  - Train (Design):   <= 2025-02-28 23:59:59
  - Embargo 1:        2025-03-01 .. 2025-03-07 (excluded from eval)
  - Val (OOS-1):      2025-03-08 .. 2025-12-31
  - Embargo 2:        2026-01-01 .. 2026-01-07 (excluded from eval)
  - Holdout (OOS-2):  >= 2026-01-08 (physically blocked unless holdout_unlocked=True)

Higher-timeframe (H1/H4/D1) context is joined via pd.merge_asof using exact
bar CLOSE timestamps (open_time + tf_delta) so no forming HTF bar can ever leak.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from research.sniper_v5 import (
    EMBARGO_1_END,
    EMBARGO_1_START,
    EMBARGO_2_END,
    EMBARGO_2_START,
    HOLDOUT_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
)

ROOT = Path(__file__).resolve().parent.parent.parent
BLIND_VAULT_DIR = ROOT / "data" / "research" / "blind_vault"
MULTI_ASSET_DIR = ROOT / "data" / "multi_asset"

TF_DELTAS: Dict[str, pd.Timedelta] = {
    "M5": pd.Timedelta(minutes=5),
    "M15": pd.Timedelta(minutes=15),
    "H1": pd.Timedelta(hours=1),
    "H4": pd.Timedelta(hours=4),
    "D1": pd.Timedelta(days=1),
}


def _read_bars(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    return df


def compute_htf_context_features(htf_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Compute strictly causal scale-free HTF bias & dealing-range position on closed HTF bars."""
    out = pd.DataFrame({"time": pd.to_datetime(htf_df["time"])})
    c = htf_df["close"].astype(float)
    h = htf_df["high"].astype(float)
    l = htf_df["low"].astype(float)

    ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    hi48 = h.rolling(48, min_periods=20).max()
    lo48 = l.rolling(48, min_periods=20).min()
    rng48 = (hi48 - lo48).replace(0.0, np.nan)

    # Trend direction: +1 bull, -1 bear, 0 unready
    ema_dir = np.where(ema50.notna(), np.where(c > ema50, 1.0, -1.0), 0.0)
    # Continuous slope/spread normalized by ATR
    ema_spread_atr = (ema20 - ema50) / atr14.replace(0.0, np.nan)

    out[f"{prefix}_ema50_dir"] = ema_dir
    out[f"{prefix}_ema_spread_atr"] = ema_spread_atr
    out[f"{prefix}_dealing_pos"] = (c - lo48) / rng48
    out[f"{prefix}_atr"] = atr14
    out[f"{prefix}_close"] = c
    return out


def merge_htf_causal(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    ltf_tf: str,
    htf_tf: str,
    prefix: str,
) -> pd.DataFrame:
    """Merge HTF causal features onto LTF bars using bar close_time <= ltf_close_time."""
    ltf_delta = TF_DELTAS[ltf_tf.upper()]
    htf_delta = TF_DELTAS[htf_tf.upper()]

    ltf_work = ltf_df.copy()
    ltf_work["time"] = pd.to_datetime(ltf_work["time"])
    ltf_work["_ltf_close_time"] = ltf_work["time"] + ltf_delta
    ltf_work["_orig_idx"] = np.arange(len(ltf_work))
    ltf_sorted = ltf_work.sort_values("_ltf_close_time")

    htf_feat = compute_htf_context_features(htf_df, prefix=prefix)
    htf_feat["_htf_close_time"] = htf_feat["time"] + htf_delta
    htf_feat = htf_feat.drop(columns=["time"]).sort_values("_htf_close_time")

    merged = pd.merge_asof(
        ltf_sorted,
        htf_feat,
        left_on="_ltf_close_time",
        right_on="_htf_close_time",
        direction="backward",
    )
    merged = merged.sort_values("_orig_idx").drop(columns=["_ltf_close_time", "_htf_close_time", "_orig_idx"])
    merged = merged.reset_index(drop=True)
    return merged


def _build_split_masks(times: pd.Series) -> Dict[str, np.ndarray]:
    t = pd.to_datetime(times)
    train_end = pd.Timestamp(TRAIN_END)
    val_start = pd.Timestamp(VAL_START)
    val_end = pd.Timestamp(VAL_END)
    hold_start = pd.Timestamp(HOLDOUT_START)

    train_mask = (t <= train_end).to_numpy(dtype=bool)
    val_mask = ((t >= val_start) & (t <= val_end)).to_numpy(dtype=bool)
    holdout_mask = (t >= hold_start).to_numpy(dtype=bool)
    return {
        "train": train_mask,
        "val": val_mask,
        "holdout": holdout_mask,
    }


def load_dataset(
    tf: str = "M15",
    split: str = "val",
    holdout_unlocked: bool = False,
    include_htf: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load GOLD LTF bars with causal warmup prefix + HTF context + split evaluation mask.

    Returns (df, eval_mask) where df contains ONLY bars up to the requested split's
    end date (never peeking into holdout when holdout_unlocked=False), and eval_mask
    marks strictly the rows belonging to `split` (excluding warmup & embargo gaps).
    """
    tf_u = tf.upper()
    sp = split.lower()
    if sp not in ("train", "val", "holdout", "full"):
        raise ValueError(f"Unsupported split: {split!r}")
    if sp in ("holdout", "full") and not holdout_unlocked:
        raise PermissionError(
            f"Access to split={split!r} is locked while holdout_unlocked=False (Blind 2026 protection)."
        )

    if tf_u == "M15":
        parts = [_read_bars(BLIND_VAULT_DIR / "vault_train" / "GOLD_M15_LIVE.csv.gz")]
        if sp in ("val", "holdout", "full"):
            parts.append(_read_bars(BLIND_VAULT_DIR / "vault_val" / "GOLD_M15_LIVE.csv.gz"))
        if holdout_unlocked and sp in ("holdout", "full"):
            parts.append(_read_bars(BLIND_VAULT_DIR / "vault_holdout" / "GOLD_M15_LIVE.csv.gz"))
        ltf = pd.concat(parts, ignore_index=True).sort_values("time").drop_duplicates("time").reset_index(drop=True)

        if include_htf:
            htf_folder = "vault_holdout" if (holdout_unlocked and sp in ("holdout", "full")) else (
                "vault_val" if sp == "val" else "vault_train"
            )
            h1 = _read_bars(BLIND_VAULT_DIR / htf_folder / "GOLD_H1_LIVE.csv.gz")
            h4 = _read_bars(BLIND_VAULT_DIR / htf_folder / "GOLD_H4_LIVE.csv.gz")
            d1 = _read_bars(BLIND_VAULT_DIR / htf_folder / "GOLD_D1_LIVE.csv.gz")
    elif tf_u == "M5":
        ltf = _read_bars(MULTI_ASSET_DIR / "GOLD_M5.csv.gz")
        if not holdout_unlocked:
            ltf = ltf[ltf["time"] <= pd.Timestamp(VAL_END)].reset_index(drop=True)
        elif sp == "train":
            ltf = ltf[ltf["time"] <= pd.Timestamp(TRAIN_END)].reset_index(drop=True)
        elif sp == "val":
            ltf = ltf[ltf["time"] <= pd.Timestamp(VAL_END)].reset_index(drop=True)

        if include_htf:
            h1 = _read_bars(MULTI_ASSET_DIR / "GOLD_H1.csv.gz")
            h4 = _read_bars(MULTI_ASSET_DIR / "GOLD_H4.csv.gz")
            d1 = _read_bars(MULTI_ASSET_DIR / "GOLD_D1.csv.gz")
            if not holdout_unlocked:
                cutoff = pd.Timestamp(VAL_END)
                h1 = h1[h1["time"] <= cutoff].reset_index(drop=True)
                h4 = h4[h4["time"] <= cutoff].reset_index(drop=True)
                d1 = d1[d1["time"] <= cutoff].reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported timeframe: {tf!r}")

    if not holdout_unlocked:
        assert (ltf["time"] <= pd.Timestamp(VAL_END)).all(), "Holdout leak detected!"

    if include_htf:
        ltf = merge_htf_causal(ltf, h1, ltf_tf=tf_u, htf_tf="H1", prefix="h1")
        ltf = merge_htf_causal(ltf, h4, ltf_tf=tf_u, htf_tf="H4", prefix="h4")
        ltf = merge_htf_causal(ltf, d1, ltf_tf=tf_u, htf_tf="D1", prefix="d1")

    masks = _build_split_masks(ltf["time"])
    if sp == "full":
        # Exclude embargo gaps from full evaluation mask cleanly
        e1 = (ltf["time"] >= pd.Timestamp(EMBARGO_1_START)) & (ltf["time"] <= pd.Timestamp(EMBARGO_1_END))
        e2 = (ltf["time"] >= pd.Timestamp(EMBARGO_2_START)) & (ltf["time"] <= pd.Timestamp(EMBARGO_2_END))
        eval_mask = ~(e1 | e2).to_numpy(dtype=bool)
    else:
        eval_mask = masks[sp]

    return ltf, eval_mask

