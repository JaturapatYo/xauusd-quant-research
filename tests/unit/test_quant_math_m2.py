"""Comprehensive Unit Test Suite for Milestone 2: Core Quantitative Mathematics & Zero-NaN Hardening.

Covers all 5 modules in core/quant_math/:
1. mean_reversion_ou.py (Ornstein-Uhlenbeck)
2. fractal_hurst.py (Fractal Hurst & Variance Ratio)
3. volatility_garch.py (Yang-Zhang, GARCH, Wilder ATR)
4. state_kalman.py (2D Kinematic Kalman Filter & Dynamic VWAP)
5. intermarket.py (Cross-Asset Timestamp Alignment & USD/JPY Confluence)
"""

import unittest
import warnings
import numpy as np
import pandas as pd

from core.quant_math.mean_reversion_ou import fit_ornstein_uhlenbeck
from core.quant_math.fractal_hurst import (
    compute_hurst_exponent,
    compute_variance_ratio,
    analyze_fractal_regime
)
from core.quant_math.fractional_diff import (
    compute_fractional_diff_latest,
    fractional_diff_series
)
from core.quant_math.volatility_garch import (
    compute_yang_zhang_volatility,
    compute_garch_volatility,
    compute_atr
)
from core.quant_math.state_kalman import KalmanStateFilter, compute_dynamic_vwap
from core.quant_math.intermarket import compute_intermarket_metrics, _align_pair_by_time
from core.quant_math import compute_full_quant_snapshot


class TestQuantMathM2ZeroNaN(unittest.TestCase):
    """Test Case A: Zero-NaN property on flat price series across all 5 modules."""

    def setUp(self):
        self.flat_prices = np.full(100, 2000.0)
        dates = pd.date_range("2024-01-01", periods=100, freq="15min")
        self.flat_df = pd.DataFrame({
            "time": dates,
            "open": self.flat_prices,
            "high": self.flat_prices,
            "low": self.flat_prices,
            "close": self.flat_prices,
            "tick_volume": np.full(100, 100)
        })

    def test_ou_flat_series_zero_nan(self):
        res = fit_ornstein_uhlenbeck(self.flat_prices)
        for k, v in res.items():
            if isinstance(v, float):
                self.assertTrue(np.isfinite(v), f"OU key '{k}' is not finite: {v}")
        self.assertEqual(res["theta"], 0.0)
        self.assertEqual(res["is_mean_reverting"], False)
        self.assertEqual(res["half_life_bars"], 999.0)

    def test_hurst_flat_series_zero_nan(self):
        h = compute_hurst_exponent(self.flat_prices)
        self.assertTrue(np.isfinite(h))
        self.assertEqual(h, 0.50, "Flat series must return 0.50 random walk fallback")

        regime = analyze_fractal_regime(self.flat_prices)
        self.assertTrue(np.isfinite(regime["hurst_exponent"]))
        self.assertTrue(np.isfinite(regime["variance_ratio"]))
        self.assertEqual(regime["market_regime"], "RANDOM_WALK")
        self.assertEqual(regime["is_tradeable"], False)

    def test_volatility_flat_series_zero_nan(self):
        yz = compute_yang_zhang_volatility(self.flat_df)
        self.assertTrue(np.isfinite(yz))
        self.assertGreaterEqual(yz, 0.0)

        garch = compute_garch_volatility(self.flat_prices)
        for k, v in garch.items():
            self.assertTrue(np.isfinite(v), f"GARCH key '{k}' is not finite: {v}")

        atr = compute_atr(self.flat_df)
        self.assertTrue(np.isfinite(atr))
        self.assertGreaterEqual(atr, 0.50)

    def test_kalman_flat_series_zero_nan(self):
        kf = KalmanStateFilter()
        res = kf.filter_series(self.flat_prices)
        self.assertTrue(np.all(np.isfinite(res["filtered_prices"])))
        self.assertTrue(np.all(np.isfinite(res["velocities"])))

        vwap = compute_dynamic_vwap(self.flat_df)
        for k, v in vwap.items():
            self.assertTrue(np.isfinite(v), f"VWAP key '{k}' is not finite: {v}")
        self.assertEqual(vwap["vwap"], 2000.0)
        self.assertEqual(vwap["vwap_z_score"], 0.0)

    def test_intermarket_flat_series_zero_nan(self):
        metrics = compute_intermarket_metrics(self.flat_df, self.flat_df, self.flat_df)
        for k, v in metrics.items():
            self.assertTrue(np.isfinite(v), f"Intermarket key '{k}' is not finite: {v}")

    def test_full_quant_snapshot_flat_series_zero_nan(self):
        snap = compute_full_quant_snapshot(self.flat_df)
        self.assertGreater(len(snap), 0)
        for k, v in snap.items():
            if isinstance(v, float):
                self.assertTrue(np.isfinite(v), f"Full snapshot key '{k}' is not finite: {v}")


class TestQuantMathM2NaNInjection(unittest.TestCase):
    """Test Case B: Zero-NaN property on NaN-injected series (isolated, trailing, leading, all-NaN)."""

    def setUp(self):
        np.random.seed(42)
        base = np.linspace(2000.0, 2050.0, 100)
        self.isolated_nan = base.copy()
        self.isolated_nan[50] = np.nan

        self.trailing_nan = base.copy()
        self.trailing_nan[-5:] = np.nan

        self.leading_nan = base.copy()
        self.leading_nan[:5] = np.nan

        self.all_nan = np.full(100, np.nan)

    def test_kalman_state_preservation_after_isolated_nan(self):
        kf = KalmanStateFilter()
        # Feed clean prices
        for p in np.linspace(2000.0, 2020.0, 20):
            kf.update(p)

        pos_before = float(kf.x[0, 0])
        vel_before = float(kf.x[1, 0])

        # Update with NaN
        p_nan, v_nan = kf.update(np.nan)
        self.assertTrue(np.isfinite(p_nan), f"Returned price on NaN input was not finite: {p_nan}")
        self.assertTrue(np.isfinite(v_nan), f"Returned velocity on NaN input was not finite: {v_nan}")
        self.assertTrue(np.all(np.isfinite(kf.x)), "Filter state x was corrupted with NaN")
        self.assertTrue(np.all(np.isfinite(kf.p)), "Filter covariance P was corrupted with NaN")

        # Update with valid price: filter must recover and continue seamlessly
        p_next, v_next = kf.update(2025.0)
        self.assertTrue(np.isfinite(p_next), f"Filter failed to recover after NaN: {p_next}")
        self.assertTrue(np.isfinite(v_next), f"Filter velocity failed to recover after NaN: {v_next}")

    def test_kalman_filter_series_non_destructive(self):
        kf = KalmanStateFilter()
        kf.update(2000.0)
        kf.update(2010.0)
        pos_before = float(kf.x[0, 0])

        hist = np.array([100.0, 105.0, 110.0])
        kf.filter_series(hist)

        # Ensure filter_series did not mutate kf.x
        self.assertEqual(float(kf.x[0, 0]), pos_before, "filter_series() mutated caller instance state in-place!")

    def test_kalman_filter_series_all_nan(self):
        kf = KalmanStateFilter()
        res = kf.filter_series(self.all_nan)
        self.assertTrue(np.all(np.isfinite(res["filtered_prices"])))
        self.assertTrue(np.all(np.isfinite(res["velocities"])))

    def test_dynamic_vwap_trailing_nan(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="15min")
        df = pd.DataFrame({
            "time": dates,
            "high": [2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, np.nan],
            "low": [1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, np.nan],
            "close": [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, np.nan],
            "tick_volume": [100] * 10
        })
        vwap = compute_dynamic_vwap(df)
        self.assertTrue(np.isfinite(vwap["vwap"]))
        self.assertTrue(np.isfinite(vwap["upper_band"]))
        self.assertTrue(np.isfinite(vwap["lower_band"]))
        self.assertTrue(np.isfinite(vwap["vwap_z_score"]))

    def test_full_snapshot_trailing_nan(self):
        """Verify compute_full_quant_snapshot returns finite price_close & frac_diff_m15 on trailing NaNs."""
        closes = np.linspace(2000.0, 2050.0, 100)
        closes[-5:] = np.nan
        df = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=100, freq="15min"),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "tick_volume": np.full(100, 100)
        })
        snap = compute_full_quant_snapshot(df)
        self.assertGreater(len(snap), 0)
        self.assertTrue(np.isfinite(snap["price_close"]), f"price_close is non-finite: {snap['price_close']}")
        self.assertTrue(np.isfinite(snap["frac_diff_m15"]), f"frac_diff_m15 is non-finite: {snap['frac_diff_m15']}")
        for k, v in snap.items():
            if isinstance(v, float):
                self.assertTrue(np.isfinite(v), f"Snapshot key '{k}' leaked non-finite value: {v}")

    def test_fractional_diff_nan_and_inf(self):
        """Verify fractional diff routines return finite values on leading/trailing NaNs and Inf spikes."""
        s = np.linspace(2000.0, 2050.0, 100)
        s[0] = np.nan
        s[-1] = np.nan
        s[25] = -float("inf")
        s[50] = float("inf")

        latest_val = compute_fractional_diff_latest(s)
        self.assertTrue(np.isfinite(latest_val), f"compute_fractional_diff_latest returned non-finite: {latest_val}")

        series_res = fractional_diff_series(s)
        self.assertEqual(len(series_res), len(s))
        self.assertTrue(np.all(np.isfinite(series_res)), "fractional_diff_series returned non-finite values")

    def test_ou_infinite_spikes(self):
        """Verify fit_ornstein_uhlenbeck handles infinite spikes warning-free."""
        arr = np.linspace(2000.0, 2050.0, 100)
        arr[0] = float("inf")
        arr[50] = float("inf")
        arr[75] = -float("inf")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = fit_ornstein_uhlenbeck(arr)

        self.assertTrue(np.isfinite(res["theta"]))
        self.assertTrue(np.isfinite(res["mu"]))
        self.assertTrue(np.isfinite(res["sigma"]))
        self.assertTrue(np.isfinite(res["half_life_bars"]))
        self.assertTrue(np.isfinite(res["z_score"]))


class TestQuantMathM2Regimes(unittest.TestCase):
    """Test Case C & D: Trending, Mean-Reverting, and Hurst Fallback."""

    def test_trending_series_identification(self):
        np.random.seed(42)
        drift_series = 2000.0 + np.cumsum(np.random.normal(0.5, 0.1, 150))
        h = compute_hurst_exponent(drift_series)
        self.assertTrue(np.isfinite(h))
        self.assertGreater(h, 0.50, f"Trending series should have Hurst > 0.50, got {h}")

    def test_mean_reverting_series_ou_fit(self):
        np.random.seed(42)
        # Generate OU process: dx = theta*(mu - x)*dt + sigma*dW
        theta = 0.20
        mu = 2000.0
        sigma = 2.0
        n = 200
        x = np.zeros(n)
        x[0] = mu + 5.0
        for t in range(1, n):
            x[t] = x[t - 1] + theta * (mu - x[t - 1]) + sigma * np.random.normal()

        res = fit_ornstein_uhlenbeck(x)
        self.assertTrue(np.isfinite(res["theta"]))
        self.assertGreater(res["theta"], 0.0)
        self.assertTrue(res["is_mean_reverting"])
        self.assertAlmostEqual(res["mu"], mu, delta=5.0)

    def test_hurst_degenerate_series_returns_point_five(self):
        # Short series (< 60 bars)
        short_series = np.array([2000.0, 2001.0, 2002.0])
        self.assertEqual(compute_hurst_exponent(short_series), 0.50)

        # Constant prices
        const_series = np.full(120, 2000.0)
        self.assertEqual(compute_hurst_exponent(const_series), 0.50)

        # All-NaN series
        nan_series = np.full(100, np.nan)
        self.assertEqual(compute_hurst_exponent(nan_series), 0.50)


class TestQuantMathM2WilderATR(unittest.TestCase):
    """Test Case E: Wilder's ATR matching signals.py formula."""

    def test_wilder_atr_formula_consistency(self):
        np.random.seed(42)
        n = 100
        c = np.cumprod(1 + np.random.normal(0, 0.01, n)) * 2000.0
        df = pd.DataFrame({
            "high": c + 5.0,
            "low": c - 5.0,
            "close": c
        })

        period = 14
        atr_result = compute_atr(df, period=period)

        # Reference formula from core/strategy_v3/signals.py:46
        prev_close = df["close"].shift()
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs()
        ], axis=1).max(axis=1)
        expected_atr = tr.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1]

        self.assertAlmostEqual(
            atr_result,
            round(float(expected_atr), 2),
            delta=0.05,
            msg="compute_atr does not match Wilder's smoothing from signals.py!"
        )


class TestQuantMathM2VolatilityHardening(unittest.TestCase):
    """Test Case F: GARCH and Yang-Zhang volatility hardening."""

    def test_garch_fallback_on_all_nan(self):
        res = compute_garch_volatility(np.full(100, np.nan))
        self.assertTrue(np.isfinite(res["current_vol"]))
        self.assertTrue(np.isfinite(res["forecast_vol"]))
        self.assertTrue(np.isfinite(res["persistence"]))
        self.assertGreater(res["current_vol"], 0.0)

    def test_yang_zhang_handles_empty_or_missing_columns(self):
        df_empty = pd.DataFrame()
        self.assertEqual(compute_yang_zhang_volatility(df_empty), 0.01)

        df_missing = pd.DataFrame({"open": [2000.0]*30, "close": [2000.0]*30})
        self.assertEqual(compute_yang_zhang_volatility(df_missing), 0.01)


class TestQuantMathM2Intermarket(unittest.TestCase):
    """Test Case G: Timestamp alignment and USD/JPY integration."""

    def test_intermarket_timestamp_inner_join_alignment(self):
        # Gold has 30 bars from 10:00 to 17:15
        gold_times = pd.date_range("2024-01-01 10:00", periods=30, freq="15min")
        gold_df = pd.DataFrame({"time": gold_times, "close": np.linspace(2000.0, 2030.0, 30)})

        # EUR/USD has 30 bars shifted by 5 hours (05:00 to 12:15)
        eur_times_shifted = pd.date_range("2024-01-01 05:00", periods=30, freq="15min")
        eur_df_shifted = pd.DataFrame({"time": eur_times_shifted, "close": np.linspace(1.05, 1.08, 30)})

        # With timestamp inner join, only overlapping timestamps (10:00 to 12:15 = 10 bars)
        # Since 10 bars < rolling_window (20), it must fall back to historical default 0.65
        metrics = compute_intermarket_metrics(gold_df, eur_df_shifted, rolling_window=20)
        self.assertEqual(metrics["corr_gold_eurusd"], 0.65, "Did not enforce timestamp inner join requirement!")

    def test_intermarket_usdjpy_confluence_integration(self):
        times = pd.date_range("2024-01-01 10:00", periods=25, freq="15min")
        gold_df = pd.DataFrame({"time": times, "close": np.linspace(2000.0, 2025.0, 25)})
        eur_df = pd.DataFrame({"time": times, "close": np.linspace(1.05, 1.08, 25)})

        # Surging USD/JPY (Rising US yields -> Bearish headwind for Gold)
        jpy_rising = pd.DataFrame({"time": times, "close": np.linspace(150.0, 155.0, 25)})
        # Plunging USD/JPY (Falling US yields -> Bullish tailwind for Gold)
        jpy_falling = pd.DataFrame({"time": times, "close": np.linspace(155.0, 150.0, 25)})

        m_rising = compute_intermarket_metrics(gold_df, eur_df, jpy_rising)
        m_falling = compute_intermarket_metrics(gold_df, eur_df, jpy_falling)

        # Confluence when USD/JPY is falling must be higher than when USD/JPY is surging
        self.assertNotEqual(
            m_rising["intermarket_confluence"],
            m_falling["intermarket_confluence"],
            "USD/JPY dynamics are completely ignored in confluence score!"
        )
        self.assertGreater(
            m_falling["intermarket_confluence"],
            m_rising["intermarket_confluence"],
            "Falling yields should produce higher bullish confluence for Gold than surging yields!"
        )


if __name__ == "__main__":
    unittest.main()
