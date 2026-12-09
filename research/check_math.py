"""Statistical sanity checks for the quant-math layer (run: python -m research.check_math).

1. No look-ahead: v2 features at bar t are identical whether or not future bars exist.
2. Variance ratio is unbiased under the null: on a simulated random walk VR(4) ~ 1.0
   and its z-statistic ~ N(0, 1) (both the v2 rolling version and the live v1 function).
3. Hurst R/S small-sample bias: on a random walk the raw 60-bar R/S estimate is biased
   upward, which is why v1 labels pure noise as "trending/persistent".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.quant_math.fractal_hurst import compute_hurst_exponent, compute_variance_ratio  # noqa: E402
from core.quant_math.scale_free_features import FEATURE_COLUMNS_V2, _rolling_vr, compute_scale_free_features  # noqa: E402


def random_walk_bars(n: int, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    logp = np.log(2000.0) + np.cumsum(rng.normal(0, 0.001, n))
    c = np.exp(logp)
    o = np.r_[c[0], c[:-1]]
    noise = np.abs(rng.normal(0, 0.0005, n)) * c
    return pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=n, freq="15min"),
        "open": o, "high": np.maximum(o, c) + noise, "low": np.minimum(o, c) - noise, "close": c,
        "tick_volume": rng.integers(100, 1000, n), "spread": 30,
    })


def check_no_lookahead() -> bool:
    bars = random_walk_bars(2000)
    full = compute_scale_free_features(bars)
    part = compute_scale_free_features(bars.iloc[:1500])
    a = full.loc[:1499, FEATURE_COLUMNS_V2].to_numpy()
    b = part[FEATURE_COLUMNS_V2].to_numpy()
    same = np.allclose(a, b, equal_nan=True)
    print(f"[{'PASS' if same else 'FAIL'}] v2 features are causal (no look-ahead)")
    return same


def check_variance_ratio_null() -> bool:
    bars = random_walk_bars(60000, seed=3)
    vr, z = _rolling_vr(np.log(bars["close"]), 4, 128)
    vr_ok = abs(vr.mean() - 1.0) < 0.03
    # The asymptotic z has a small known finite-sample bias for a 128-bar window
    # (overlapping q-period returns), so allow |mean| < 0.15 rather than exactly 0.
    z_ok = abs(z.mean()) < 0.15 and 0.85 < z.std() < 1.25
    print(f"[{'PASS' if vr_ok and z_ok else 'FAIL'}] v2 VR(4) under random walk: mean={vr.mean():.3f} (expect 1.0), z mean={z.mean():.3f} sd={z.std():.3f}")

    closes = bars["close"].to_numpy()
    v1 = [compute_variance_ratio(closes[i:i + 60], q=4)[0] for i in range(0, 59000, 600)]
    v1_ok = abs(np.mean(v1) - 1.0) < 0.1
    print(f"[{'PASS' if v1_ok else 'FAIL'}] v1 compute_variance_ratio under random walk: mean={np.mean(v1):.3f} (expect ~1.0)")
    return vr_ok and z_ok and v1_ok


def report_hurst_bias() -> None:
    closes = random_walk_bars(60000, seed=4)["close"].to_numpy()
    h = [compute_hurst_exponent(closes[i:i + 60]) for i in range(0, 59000, 300)]
    print(f"[INFO] v1 R/S Hurst on 60-bar random walk windows: mean={np.mean(h):.3f} (true H=0.5); "
          f"share > 0.55 = {np.mean(np.array(h) > 0.55):.0%}")


if __name__ == "__main__":
    ok = check_no_lookahead() & check_variance_ratio_null()
    report_hurst_bias()
    sys.exit(0 if ok else 1)
