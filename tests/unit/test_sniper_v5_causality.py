"""Zero-Lookahead Causality, Vault Protection, and Simulator Invariant Tests for Sniper v5."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import pandas as pd

from research.sniper_v5.backtest_engine import (
    ACCOUNT_PROFILES,
    COST_PROFILES,
    RiskThrottleConfig,
    compute_dd_throttle_mult,
    run_backtest,
    size_position,
)
from research.sniper_v5.causal_primitives import (
    apply_math_regime_gate,
    combine_ict_orderflow_signals,
    compute_causal_liquidity_levels,
    compute_orderflow_features,
    compute_quant_math_layer,
    detect_causal_swings,
    empty_signal_frame,
    generate_ict_signals,
    generate_orderflow_signals,
    generate_smc_signals,
)
from research.sniper_v5.data_loader import BLIND_VAULT_DIR, load_dataset, merge_htf_causal


def _make_synthetic_bars(n: int = 450, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.0012, size=n)
    close = 2350.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 2350.0
    wick_u = rng.uniform(0.5, 3.0, size=n)
    wick_d = rng.uniform(0.5, 3.0, size=n)
    high = np.maximum(open_, close) + wick_u
    low = np.minimum(open_, close) - wick_d
    vol = rng.integers(250, 1600, size=n)
    spr = rng.integers(25, 45, size=n)
    return pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": vol,
            "spread": spr,
        }
    )


def _assert_val_equal(tc: unittest.TestCase, a: Any, b: Any, msg: str) -> None:
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return
        tc.assertAlmostEqual(float(a), float(b), places=9, msg=msg)
    else:
        tc.assertEqual(a, b, msg=msg)


class TestSniperV5Causality(unittest.TestCase):
    def test_blind_holdout_vault_lock(self) -> None:
        with self.assertRaises(PermissionError):
            load_dataset("M15", split="holdout", holdout_unlocked=False)
        with self.assertRaises(PermissionError):
            load_dataset("M15", split="full", holdout_unlocked=False)

        if not (BLIND_VAULT_DIR / "vault_train" / "GOLD_M15_LIVE.csv.gz").exists():
            return

        df_val, val_mask = load_dataset("M15", split="val", holdout_unlocked=False, include_htf=True)
        self.assertTrue((pd.to_datetime(df_val["time"]) <= pd.Timestamp("2025-12-31 23:59:59")).all())
        eval_times = pd.to_datetime(df_val.loc[val_mask, "time"])
        self.assertGreater(len(eval_times), 10000)
        self.assertGreaterEqual(eval_times.min(), pd.Timestamp("2025-03-08 00:00:00"))
        self.assertLessEqual(eval_times.max(), pd.Timestamp("2025-12-31 23:59:59"))

    def test_htf_merge_uses_strict_close_time(self) -> None:
        ltf = pd.DataFrame(
            {
                "time": pd.to_datetime(
                    [
                        "2024-06-03 08:00:00",
                        "2024-06-03 08:45:00",
                        "2024-06-03 09:00:00",
                        "2024-06-03 09:30:00",
                        "2024-06-03 09:45:00",
                    ]
                ),
                "open": [100.0] * 5,
                "high": [101.0] * 5,
                "low": [99.0] * 5,
                "close": [100.0] * 5,
                "tick_volume": [500] * 5,
                "spread": [30] * 5,
            }
        )
        # H1 bar 09:00 closes at 10:00, so it MUST NOT be visible at 09:00 or 09:30 LTF!
        h1 = pd.DataFrame(
            {
                "time": pd.to_datetime(["2024-06-03 08:00:00", "2024-06-03 09:00:00"]),
                "open": [2000.0, 2010.0],
                "high": [2005.0, 2099.0],
                "low": [1995.0, 2005.0],
                "close": [2002.0, 2088.0],
            }
        )
        merged = merge_htf_causal(ltf, h1, ltf_tf="M15", htf_tf="H1", prefix="h1")
        # At 08:45 close (=09:00), H1 08:00 (closes 09:00) becomes visible -> 2002.0
        self.assertEqual(merged.loc[1, "h1_close"], 2002.0)
        # At 09:30 close (=09:45), H1 09:00 (closes 10:00) MUST NOT be visible yet -> still 2002.0!
        self.assertEqual(merged.loc[3, "h1_close"], 2002.0)
        # At 09:45 close (=10:00), H1 09:00 (closes 10:00) is finally closed -> 2088.0!
        self.assertEqual(merged.loc[4, "h1_close"], 2088.0)

    def test_swing_pivot_delay_is_strictly_causal(self) -> None:
        # Peak at index 5 must ONLY appear at index 5 + right (8), NEVER at index 5, 6, or 7
        high = np.array([10, 11, 12, 13, 14, 25, 16, 15, 14, 13, 12, 11], dtype=float)
        low = high - 2.0
        sw = detect_causal_swings(high, low, left=3, right=3)
        self.assertTrue(np.isnan(sw["last_sh"][5]))
        self.assertTrue(np.isnan(sw["last_sh"][6]))
        self.assertTrue(np.isnan(sw["last_sh"][7]))
        self.assertEqual(sw["last_sh"][8], 25.0)
        self.assertTrue(sw["new_sh"][8])

    def test_prefix_invariance_all_pillars(self) -> None:
        df_full = _make_synthetic_bars(420, seed=99)
        # Attach fake causal HTF columns matching loader schema
        h1 = _make_synthetic_bars(150, seed=77)
        h1["time"] = pd.date_range("2024-06-01 00:00:00", periods=150, freq="1h")
        df_full = merge_htf_causal(df_full, h1, "M15", "H1", "h4")

        m_full = compute_quant_math_layer(df_full)
        of_full = compute_orderflow_features(df_full, m_full)
        liq_full = compute_causal_liquidity_levels(df_full["time"], df_full["high"].to_numpy(), df_full["low"].to_numpy())

        smc_cfg = {"swing_left": 3, "swing_right": 3, "disp_atr": 0.4, "entry_style": "ob_retest", "session_mode": "all", "use_htf_bias": False}
        ict_cfg = {"sweep_min_atr": 0.05, "entry_style": "sweep_reclaim_close", "session_mode": "all"}
        of_cfg = {"setup_type": "absorption_reversal", "vol_z_min": 0.5, "wick_min": 0.35, "vwap_z_min": 0.5, "session_mode": "all"}

        sig_smc_full = generate_smc_signals(df_full, m_full, smc_cfg)
        sig_ict_full = generate_ict_signals(df_full, m_full, ict_cfg)
        sig_of_full = generate_orderflow_signals(df_full, m_full, of_cfg)
        sig_math_full = apply_math_regime_gate(sig_ict_full, m_full, {"math_vr_max": 1.3})
        sig_comb_full = combine_ict_orderflow_signals(df_full, m_full, sig_ict_full, of_full, {"require_of": False})

        for k in (180, 260, 350, 419):
            df_sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
            m_sub = compute_quant_math_layer(df_sub)
            of_sub = compute_orderflow_features(df_sub, m_sub)
            liq_sub = compute_causal_liquidity_levels(df_sub["time"], df_sub["high"].to_numpy(), df_sub["low"].to_numpy())

            for col in ("atr", "vwap_z_40", "vr4_128", "rs_hurst_proxy", "session_vwap_z", "tick_vol_z"):
                _assert_val_equal(self, m_sub.loc[k, col], m_full.loc[k, col], f"Math {col} leaked at k={k}")
            for col in ("clv", "delta_z", "cvd_24"):
                _assert_val_equal(self, of_sub.loc[k, col], of_full.loc[k, col], f"OF {col} leaked at k={k}")
            for col in ("pdh", "pdl", "asian_hi", "asian_lo", "asian_ready"):
                _assert_val_equal(self, liq_sub[col][k], liq_full[col][k], f"Liq {col} leaked at k={k}")

            sig_smc_sub = generate_smc_signals(df_sub, m_sub, smc_cfg)
            sig_ict_sub = generate_ict_signals(df_sub, m_sub, ict_cfg)
            sig_of_sub = generate_orderflow_signals(df_sub, m_sub, of_cfg)
            sig_math_sub = apply_math_regime_gate(sig_ict_sub, m_sub, {"math_vr_max": 1.3})
            sig_comb_sub = combine_ict_orderflow_signals(df_sub, m_sub, sig_ict_sub, of_sub, {"require_of": False})

            for name, sf, ss in (
                ("SMC", sig_smc_full, sig_smc_sub),
                ("ICT", sig_ict_full, sig_ict_sub),
                ("OF", sig_of_full, sig_of_sub),
                ("MATH", sig_math_full, sig_math_sub),
                ("COMB", sig_comb_full, sig_comb_sub),
            ):
                for col in ("sig_dir", "sl_price", "tp_price", "entry_price", "risk_tier"):
                    _assert_val_equal(self, ss.loc[k, col], sf.loc[k, col], f"{name}.{col} leaked at k={k}")

    def test_backtest_sl_before_tp_and_limit_realism(self) -> None:
        # Construct 4 bars: signal at 0 -> fill market at 1 -> bar 2 hits BOTH SL & TP -> MUST resolve SL!
        df = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-01 09:00:00", periods=5, freq="15min"),
                "open": [2500.0, 2500.0, 2500.0, 2500.0, 2500.0],
                "high": [2502.0, 2502.0, 2530.0, 2505.0, 2505.0],
                "low": [2498.0, 2498.0, 2480.0, 2498.0, 2498.0],
                "close": [2500.0, 2500.0, 2510.0, 2501.0, 2501.0],
                "spread": [15] * 5,
            }
        )
        sig = empty_signal_frame(5)
        sig.at[0, "sig_dir"] = 1
        sig.at[0, "entry_mode"] = "market"
        sig.at[0, "entry_price"] = 2500.0
        sig.at[0, "ttl_bars"] = 1
        sig.at[0, "sl_price"] = 2490.0
        sig.at[0, "tp_price"] = 2525.0
        sig.at[0, "risk_tier"] = 2

        res = run_backtest(
            df,
            sig,
            np.ones(5, dtype=bool),
            cost=COST_PROFILES["RAW_15"],
            acct=ACCOUNT_PROFILES["USD_1000"],
        )
        self.assertEqual(res["trades"], 1)
        self.assertLess(res["end_eq"], 1000.0)
        self.assertEqual(res["pf"], 0.0)

        # Limit realism: touching exact limit without strict cross must NOT fill;
        # crossing limit fills, and same-bar TP is disallowed.
        df_lim = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-01 09:00:00", periods=5, freq="15min"),
                "open": [2505.0, 2505.0, 2505.0, 2503.0, 2520.0],
                # Bar 1 touches 2500.15 - spread(0.15) == 2500.00? low=2500.00 -> ask low=2500.15 NOT < 2500.00 -> NO FILL!
                # Bar 2 crosses strictly: low=2499.00 -> ask low=2499.15 < 2500.00 -> FILLS! Even though high[2]=2530, same-bar TP is blocked!
                # Bar 3 hits TP=2525? No, bar 4 hits TP=2525!
                "high": [2506.0, 2508.0, 2530.0, 2510.0, 2528.0],
                "low": [2504.0, 2500.0, 2499.0, 2502.0, 2515.0],
                "close": [2505.0, 2504.0, 2504.0, 2509.0, 2526.0],
                "spread": [15] * 5,
            }
        )
        sig_lim = empty_signal_frame(5)
        sig_lim.at[0, "sig_dir"] = 1
        sig_lim.at[0, "entry_mode"] = "limit"
        sig_lim.at[0, "entry_price"] = 2500.0
        sig_lim.at[0, "ttl_bars"] = 3
        sig_lim.at[0, "sl_price"] = 2490.0
        sig_lim.at[0, "tp_price"] = 2525.0
        sig_lim.at[0, "risk_tier"] = 2

        res_lim = run_backtest(df_lim, sig_lim, np.ones(5, dtype=bool), cost=COST_PROFILES["RAW_15"])
        self.assertEqual(res_lim["trades"], 1)
        self.assertGreater(res_lim["end_eq"], 1000.0)
        # Hold bars MUST be >= 2 (entered bar 2, TP only allowed bar 3+)
        self.assertGreaterEqual(res_lim["med_hold_hrs"], 0.49)

    def test_gentle_dd_throttle_and_cent_sizing(self) -> None:
        rcfg = RiskThrottleConfig()
        self.assertEqual(compute_dd_throttle_mult(0.0, rcfg), 1.0)
        self.assertEqual(compute_dd_throttle_mult(-0.099, rcfg), 1.0)
        self.assertEqual(compute_dd_throttle_mult(-0.10, rcfg), 0.75)
        self.assertEqual(compute_dd_throttle_mult(-0.159, rcfg), 0.75)
        self.assertEqual(compute_dd_throttle_mult(-0.16, rcfg), 0.50)
        self.assertEqual(compute_dd_throttle_mult(-0.249, rcfg), 0.50)
        self.assertEqual(compute_dd_throttle_mult(-0.25, rcfg), 0.0)

        # Cent 5,000 USC ($50), 3.0% risk = 150 USC, SL $10 -> 0.15 Cent lots
        lot_c, pct_c = size_position(5000.0, 0.030, 10.0, ACCOUNT_PROFILES["CENT_5000"], 0.030)
        self.assertAlmostEqual(lot_c, 0.15, places=4)
        self.assertAlmostEqual(pct_c, 0.030, places=4)

        # USD $1,000, 3.0% risk = $30, SL $6 -> 0.050 lots
        lot_u, pct_u = size_position(1000.0, 0.030, 6.0, ACCOUNT_PROFILES["USD_1000"], 0.030)
        self.assertAlmostEqual(lot_u, 0.050, places=4)
        self.assertAlmostEqual(pct_u, 0.030, places=4)

    def test_limit_gap_through_sl_and_wednesday_rollover_swap(self) -> None:
        # 1) Resting BUY limit @ 2500 (SL 2490) where bar 1 gaps open to 2480 -> must realize GAP_FILL_SL loss!
        df_gap = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-02 09:00:00", periods=4, freq="15min"),
                "open": [2505.0, 2480.0, 2485.0, 2490.0],
                "high": [2506.0, 2482.0, 2488.0, 2492.0],
                "low": [2504.0, 2479.0, 2484.0, 2488.0],
                "close": [2505.0, 2481.0, 2486.0, 2491.0],
                "spread": [15] * 4,
            }
        )
        sig_gap = empty_signal_frame(4)
        sig_gap.at[0, "sig_dir"] = 1
        sig_gap.at[0, "entry_mode"] = "limit"
        sig_gap.at[0, "entry_price"] = 2500.0
        sig_gap.at[0, "ttl_bars"] = 3
        sig_gap.at[0, "sl_price"] = 2490.0
        sig_gap.at[0, "tp_price"] = 2525.0
        sig_gap.at[0, "risk_tier"] = 2
        res_gap = run_backtest(df_gap, sig_gap, np.ones(4, dtype=bool), cost=COST_PROFILES["RAW_15"])
        self.assertEqual(res_gap["trades"], 1)
        self.assertLess(res_gap["end_eq"], 950.0)

        # 2) Wednesday rollover swap check across 00:xx Thursday bar: must charge 3x swap at 01:00 Thu rollover!
        df_wed = pd.DataFrame(
            {
                "time": pd.to_datetime([
                    "2025-04-02 22:00:00",  # Wed sday
                    "2025-04-02 23:00:00",  # Wed sday
                    "2025-04-03 00:45:00",  # STILL Wed sday (before 01:00 rollover!)
                    "2025-04-03 01:00:00",  # Thu sday -> 3x swap charged here
                ]),
                "open": [2500.0] * 4,
                "high": [2501.0] * 4,
                "low": [2499.0] * 4,
                "close": [2500.0] * 4,
                "spread": [0] * 4,
            }
        )
        sig_wed = empty_signal_frame(4)
        sig_wed.at[0, "sig_dir"] = 1
        sig_wed.at[0, "entry_mode"] = "market"
        sig_wed.at[0, "entry_price"] = 2500.0
        sig_wed.at[0, "ttl_bars"] = 1
        sig_wed.at[0, "sl_price"] = 2490.15
        sig_wed.at[0, "tp_price"] = 2525.0
        sig_wed.at[0, "risk_tier"] = 2
        res_wed = run_backtest(df_wed, sig_wed, np.ones(4, dtype=bool), cost=COST_PROFILES["RAW_15"])
        # 1 trade, lot=0.030, Wed 3x swap = -69.5 * 0.03 * 3 = -$6.255 -> end_eq ~ 993.29
        self.assertAlmostEqual(res_wed["end_eq"], 1000.0 - 0.15 * 0.03 * 100 - 69.5 * 0.03 * 3.0, places=2)


if __name__ == "__main__":
    unittest.main()
