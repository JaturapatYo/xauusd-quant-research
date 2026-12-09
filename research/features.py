"""Point-in-time feature cache for M15 XAUUSD research.

For every bar t the live quant snapshot is computed from the 60 bars that closed
up to and including t (exactly what the engine sees after bar t closes). The
trade simulated from that row enters at the OPEN of bar t+1, so no row ever uses
information from bar t+1 or later.

Usage:
    python -m research.features            # builds data/research/features_m15.csv.gz
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_FILE = ROOT / "data" / "XAUUSD_M15_100000_bars.csv"
CACHE_DIR = ROOT / "data" / "research"
CACHE_FILE = CACHE_DIR / "features_m15.csv.gz"
WINDOW = 60  # Same 60-bar lookback the live engine requests from MT5

SNAPSHOT_KEYS = [
    "atr", "atr_m15", "hurst_exponent", "variance_ratio", "market_regime", "is_tradeable",
    "frac_diff_m15", "ou_theta", "ou_half_life_bars", "ou_z_score", "garch_current_vol",
    "garch_forecast_vol", "yang_zhang_vol", "kalman_velocity", "vwap_z_score",
    "corr_gold_eurusd", "corr_gold_usdjpy", "dollar_momentum_zscore", "intermarket_confluence",
]


def load_bars(path: Path = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df


def _snapshot_chunk(args) -> list[dict]:
    """Worker: compute live snapshots for bar indices [start, stop)."""
    start, stop = args
    warnings.filterwarnings("ignore")
    from core.quant_math import compute_full_quant_snapshot, KalmanStateFilter

    df = load_bars()
    kalman = KalmanStateFilter()
    rows = []
    for t in range(start, stop):
        window = df.iloc[t - WINDOW + 1: t + 1]
        snap = compute_full_quant_snapshot(window, kalman_filter=kalman, m15_df=window)
        if not snap:
            continue
        row = {k: snap.get(k) for k in SNAPSHOT_KEYS}
        row["bar"] = t
        rows.append(row)
    return rows


def build_feature_cache(n_workers: int | None = None) -> pd.DataFrame:
    df = load_bars()
    n = len(df)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 2)
    edges = np.linspace(WINDOW - 1, n - 1, n_workers * 4 + 1).astype(int)
    chunks = list(zip(edges[:-1], edges[1:]))

    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for part in pool.map(_snapshot_chunk, chunks):
            rows.extend(part)
    feats = pd.DataFrame(rows).sort_values("bar").set_index("bar")
    feats = feats.join(df[["time", "open", "high", "low", "close", "spread", "tick_volume"]])
    print(f"Computed {len(feats):,} snapshots in {time.time() - t0:.0f}s")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feats.to_csv(CACHE_FILE, compression="gzip")
    return feats


def load_feature_cache() -> pd.DataFrame:
    if not CACHE_FILE.exists():
        return build_feature_cache()
    return pd.read_csv(CACHE_FILE, index_col="bar", parse_dates=["time"])


if __name__ == "__main__":
    build_feature_cache()
