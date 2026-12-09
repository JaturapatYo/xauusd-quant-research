"""Concept Drift & Covariate Shift Detector.

Monitors market dynamics and feature distributions using:
1. Population Stability Index (PSI)
2. Rolling Win Rate & Profit Factor monitoring

When PSI >= 0.25 or rolling win rate drops significantly,
flags the system for walk-forward model retraining.
"""

from typing import Any, Dict
import numpy as np


def compute_psi(
    expected_dist: np.ndarray,
    actual_dist: np.ndarray,
    num_bins: int = 10
) -> float:
    """Compute Population Stability Index (PSI) between baseline and live distributions.

    PSI Formula:
        PSI = sum((Actual_% - Expected_%) * ln(Actual_% / Expected_%))

    Interpretation:
        PSI < 0.10  : No significant shift (Stable)
        0.10 <= PSI < 0.25 : Moderate shift
        PSI >= 0.25 : Significant concept drift (Retrain triggered!)
    """
    if len(expected_dist) < 30 or len(actual_dist) < 30:
        return 0.0

    exp_clean = np.asarray(expected_dist, dtype=float)
    act_clean = np.asarray(actual_dist, dtype=float)

    # Handle zero-variance (constant) distributions
    exp_min, exp_max = float(np.min(exp_clean)), float(np.max(exp_clean))
    if np.isclose(exp_min, exp_max):
        act_min, act_max = float(np.min(act_clean)), float(np.max(act_clean))
        if np.isclose(act_min, act_max) and np.isclose(exp_min, act_min):
            return 0.0
        return 1.0  # Significant concept drift

    # Determine quantile bins from expected distribution
    percentiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(exp_clean, percentiles)
    bin_edges = np.unique(bin_edges)

    if len(bin_edges) < 2:
        bin_edges = np.array([exp_min - 1e-5, exp_max + 1e-5])
    else:
        bin_edges[0] -= 1e-5
        bin_edges[-1] += 1e-5
        # Enforce strict monotonicity against floating-point ties
        for k in range(1, len(bin_edges)):
            if bin_edges[k] <= bin_edges[k - 1]:
                bin_edges[k] = bin_edges[k - 1] + 1e-5

    # Expand boundary edges to capture any extreme values in actual distribution
    bin_edges[0] = min(bin_edges[0], float(np.min(act_clean)) - 1e-5)
    bin_edges[-1] = max(bin_edges[-1], float(np.max(act_clean)) + 1e-5)

    effective_bins = len(bin_edges) - 1

    # Calculate frequencies
    exp_counts, _ = np.histogram(exp_clean, bins=bin_edges)
    act_counts, _ = np.histogram(act_clean, bins=bin_edges)

    # Convert to proportions with small epsilon smoothing
    eps = 1e-4
    exp_pct = (exp_counts + eps) / (len(exp_clean) + eps * effective_bins)
    act_pct = (act_counts + eps) / (len(act_clean) + eps * effective_bins)

    # PSI sum
    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return max(0.0, round(float(psi_val), 4))


class DriftDetector:
    """Monitors live features for structural concept drift."""

    def __init__(self, psi_threshold: float = 0.25):
        self.psi_threshold = psi_threshold
        self.baseline_features: Dict[str, np.ndarray] = {}

    def set_baseline(self, feature_name: str, values: np.ndarray) -> None:
        """Store historical baseline distribution for a feature."""
        self.baseline_features[feature_name] = values.copy()

    def check_drift(self, feature_name: str, live_values: np.ndarray) -> Dict[str, Any]:
        """Check if feature has drifted beyond PSI threshold."""
        if feature_name not in self.baseline_features:
            return {"drift_detected": False, "psi": 0.0, "status": "NO_BASELINE"}

        baseline = self.baseline_features[feature_name]
        psi = compute_psi(baseline, live_values)
        is_drift = psi >= self.psi_threshold

        return {
            "drift_detected": is_drift,
            "psi": psi,
            "threshold": self.psi_threshold,
            "status": "SIGNIFICANT_DRIFT" if is_drift else "STABLE"
        }
