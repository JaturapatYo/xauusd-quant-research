"""Zero-Lookahead Causality, Vault Protection, and Simulator Invariant Tests for Sniper v5.1 Tracks 1-3."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research.sniper_v5.causal_primitives import compute_orderflow_features, compute_quant_math_layer
from research.sniper_v5.data_loader import merge_htf_causal
from research.sniper_v5_1.track1_ict_vol import (
    compute_multisession_liquidity_sweeps,
    generate_ict_vol_signals,
    get_preregistered_trials as t1_trials,
)
from research.sniper_v5_1.track2_struct_of import (
    compute_causal_sl_dist,
    compute_causal_smc_state,
    generate_pb_ema20_of_smc_signals,
    generate_regime_gated_of_mr,
    get_preregistered_trials as t2_trials,
)
from research.sniper_v5_1.track3_multi_asset import (
    MANIFEST_PATH,
    MULTI_ASSET_DIR,
    MULTI_COST_PROFILES,
    PORTFOLIO_TRIAL_SPECS,
    PortfolioRiskConfig,
    SLEEVE_REGISTRY,
    SleeveStream,
    SymbolSpec,
    compute_multi_asset_math_layer,
    generate_c3_gbpusd_h4_signals,
    generate_c3_gold_h1_signals,
    generate_d1_structural_pb_signals,
    generate_h1h4_sweep_of_signals,
    generate_h4_mr_of_signals,
    load_multi_asset_dataset,
    load_symbol_specs,
    run_multi_asset_portfolio,
)
from research.sniper_v5.causal_primitives import empty_signal_frame

ROOT = Path(__file__).resolve().parent.parent.parent


def _make_ohlcv(n: int = 420, freq: str = "15min", base: float = 2350.0, seed: int = 202612) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq=freq)
    rets = rng.normal(0.0, 0.0014, size=n)
    close = base * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = base
    wick = base * 0.0015
    high = np.maximum(open_, close) + rng.uniform(0.1 * wick, wick, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.1 * wick, wick, size=n)
    return pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(300, 2000, size=n),
            "spread": rng.integers(15, 40, size=n),
        }
    )


def _assert_equal_val(tc: unittest.TestCase, a: Any, b: Any, msg: str) -> None:
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return
        tc.assertAlmostEqual(float(a), float(b), places=9, msg=msg)
    elif pd.isna(a) and pd.isna(b):
        return
    else:
        tc.assertEqual(a, b, msg=msg)


class TestSniperV51Causality(unittest.TestCase):
    def test_track1_prefix_invariance_and_session_pool_causality(self) -> None:
        df_full = _make_ohlcv(n=420, freq="15min", base=2350.0, seed=202612)
        h1 = _make_ohlcv(n=140, freq="1h", base=2340.0, seed=11)
        h1["time"] = pd.date_range("2024-06-01 00:00:00", periods=140, freq="1h")
        df_full = merge_htf_causal(df_full, h1, "M15", "H1", "h1")
        df_full = merge_htf_causal(df_full, h1, "M15", "H1", "h4")

        m_full = compute_quant_math_layer(df_full)
        sw_full = compute_multisession_liquidity_sweeps(df_full, m_full, sweep_min_atr=0.05, swing_lr=3)
        cfg = {
            "sweep_min_atr": 0.05,
            "use_london_pool": True,
            "use_ny_pool": True,
            "use_swings": True,
            "swing_lr": 3,
            "session_mode": "no_rollover",
            "htf_mode": "h1_h4",
            "fvg_min_atr": 0.10,
            "mss_window": 5,
            "fvg_ttl": 10,
            "fvg_entry_frac": 0.50,
            "rr": 2.5,
            "min_sl_atr": 0.8,
            "max_sl_atr": 3.0,
            "max_spread_atr": 0.30,
            "min_atr_pct": 0.0005,
            "min_vol_ratio": 0.50,
        }
        sig_full = generate_ict_vol_signals(df_full, m_full, cfg)

        for k in (180, 250, 330, 419):
            df_sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
            m_sub = compute_quant_math_layer(df_sub)
            sw_sub = compute_multisession_liquidity_sweeps(df_sub, m_sub, sweep_min_atr=0.05, swing_lr=3)
            sig_sub = generate_ict_vol_signals(df_sub, m_sub, cfg)

            for col in ("bull_sweep", "bear_sweep", "bull_pool", "bear_pool", "bull_fvg", "bear_fvg", "fvg_prox", "fvg_dist"):
                _assert_equal_val(self, sw_sub.loc[k, col], sw_full.loc[k, col], f"T1 sweep.{col} leaked at k={k}")
            for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "risk_tier", "setup_tag"):
                _assert_equal_val(self, sig_sub.loc[k, col], sig_full.loc[k, col], f"T1 sig.{col} leaked at k={k}")

        # Pool timing invariants: Asian/London/NY pools cannot fire before session closes
        hours = pd.to_datetime(df_full["time"]).dt.hour
        self.assertFalse(((sw_full["bull_pool"].isin(["ASIAN_L"])) & (hours < 8)).any())
        self.assertFalse(((sw_full["bear_pool"].isin(["ASIAN_H"])) & (hours < 8)).any())
        self.assertFalse(((sw_full["bull_pool"].isin(["LON_L"])) & (hours < 12)).any())
        self.assertFalse(((sw_full["bear_pool"].isin(["LON_H"])) & (hours < 12)).any())
        self.assertFalse(((sw_full["bull_pool"].isin(["NY_L"])) & (hours < 18)).any())
        self.assertFalse(((sw_full["bear_pool"].isin(["NY_H"])) & (hours < 18)).any())

    def test_track2_prefix_invariance_and_structural_invariants(self) -> None:
        df_full = _make_ohlcv(n=360, freq="15min", base=2400.0, seed=2026)
        h1 = _make_ohlcv(n=120, freq="1h", base=2395.0, seed=22)
        h1["time"] = pd.date_range("2024-06-01 00:00:00", periods=120, freq="1h")
        df_full = merge_htf_causal(df_full, h1, "M15", "H1", "h1")
        df_full = merge_htf_causal(df_full, h1, "M15", "H1", "d1")

        m_full = compute_quant_math_layer(df_full)
        of_full = compute_orderflow_features(df_full, m_full)
        smc_full = compute_causal_smc_state(df_full, m_full, left=3, right=3)
        sl_full = compute_causal_sl_dist(m_full["atr"].to_numpy(), 1.8, 5.0, 12.0)

        pb_cfg = {
            "session_mode": "all",
            "use_d1_ema50": False,
            "use_m15_ema_align": False,
            "of_mode": "delta",
            "smc_mode": "bos",
            "tier_mode": "of_smc_aplus",
            "clv_min": 0.1,
            "delta_z_min": 0.0,
            "cooldown_bars": 2,
        }
        mr_cfg = {
            "mr_mode": "both",
            "session_mode": "all",
            "vr_max": 1.0,
            "vwap_z_min": 1.6,
            "vol_z_min": 0.5,
            "wick_min": 0.3,
            "cooldown_bars": 2,
        }
        sig_pb_full = generate_pb_ema20_of_smc_signals(df_full, m_full, of_full, smc_full, pb_cfg)
        sig_mr_full = generate_regime_gated_of_mr(df_full, m_full, of_full, mr_cfg)

        for k in (160, 220, 290, 359):
            sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
            m_sub = compute_quant_math_layer(sub)
            of_sub = compute_orderflow_features(sub, m_sub)
            smc_sub = compute_causal_smc_state(sub, m_sub, left=3, right=3)
            sl_sub = compute_causal_sl_dist(m_sub["atr"].to_numpy(), 1.8, 5.0, 12.0)

            for col in ("smc_bias", "bos_age", "bos_level", "is_choch"):
                _assert_equal_val(self, smc_sub.loc[k, col], smc_full.loc[k, col], f"T2 SMC.{col} leaked at k={k}")
            _assert_equal_val(self, sl_sub[k], sl_full[k], f"T2 sl_dist leaked at k={k}")

            sig_pb_sub = generate_pb_ema20_of_smc_signals(sub, m_sub, of_sub, smc_sub, pb_cfg)
            sig_mr_sub = generate_regime_gated_of_mr(sub, m_sub, of_sub, mr_cfg)
            for name, sf, ss in (("T2_PB", sig_pb_full, sig_pb_sub), ("T2_MR", sig_mr_full, sig_mr_sub)):
                for col in ("sig_dir", "sl_price", "tp_price", "risk_tier"):
                    _assert_equal_val(self, ss.loc[k, col], sf.loc[k, col], f"{name}.{col} leaked at k={k}")

        # SL clamp bounds invariant
        valid_sl = sl_full[np.isfinite(sl_full)]
        self.assertTrue(np.all((valid_sl >= 5.0) & (valid_sl <= 12.0)))

        # Regime-gated MR invariant: never fires if vr >= vr_max or |vwap_z| < vwap_z_min
        mr_active = sig_mr_full["sig_dir"] != 0
        if mr_active.any():
            self.assertTrue((m_full.loc[mr_active, "vr4_128"] < 1.0).all())
            self.assertTrue((m_full.loc[mr_active, "vwap_z_40"].abs() >= 1.6).all())

    def test_track3_vault_lock_prefix_invariance_and_broker_specs(self) -> None:
        with self.assertRaises(PermissionError):
            load_multi_asset_dataset("GBPUSD", "H4", split="holdout", holdout_unlocked=False)
        with self.assertRaises(PermissionError):
            load_multi_asset_dataset("US500Cash", "H4", split="full", holdout_unlocked=False)

        if MANIFEST_PATH.exists() and (MULTI_ASSET_DIR / "GBPUSD_H4.csv.gz").exists():
            df_val, val_mask = load_multi_asset_dataset("GBPUSD", "H4", split="val", holdout_unlocked=False, include_htf=True)
            self.assertTrue((pd.to_datetime(df_val["time"]) <= pd.Timestamp("2025-12-31 23:59:59")).all())
            self.assertGreater(int(val_mask.sum()), 200)

            specs = load_symbol_specs()
            self.assertAlmostEqual(specs["USDJPY"].usd_per_unit_per_lot, specs["USDJPY"].tick_value / specs["USDJPY"].tick_size, places=6)
            self.assertEqual(specs["US100Cash"].volume_min, 0.1)
            self.assertEqual(specs["US100Cash"].triple_swap_weekday, 4)  # Friday
            self.assertEqual(specs["GOLD"].triple_swap_weekday, 2)       # Wednesday
            self.assertGreater(specs["OILCash"].fallback_spread_pts, 0.0)
            for sym, sp in specs.items():
                self.assertLessEqual(sp.swap_short, 0.0, f"{sym} must enforce conservative swap_short <= 0")
            spec = specs["EURUSD"]
        else:
            spec = SymbolSpec(
                symbol="EURUSD",
                digits=5,
                point=1e-5,
                contract_size=100000.0,
                tick_size=1e-5,
                tick_value=1.0,
                volume_min=0.01,
                volume_max=50.0,
                volume_step=0.01,
                swap_mode=0,
                swap_long=-5.0,
                swap_short=-5.0,
                triple_swap_weekday=2,
                fallback_spread_pts=12.0,
                slip_pts=2.0,
            )

        df_full = _make_ohlcv(n=520, freq="1h", base=1.1000, seed=2026)
        d1 = _make_ohlcv(n=250, freq="1D", base=1.0800, seed=33)
        d1["time"] = pd.date_range("2023-09-01 00:00:00", periods=250, freq="1D")
        df_full = merge_htf_causal(df_full, d1, ltf_tf="H1", htf_tf="D1", prefix="d1")

        m_full = compute_multi_asset_math_layer(df_full, spec)
        of_full = compute_orderflow_features(df_full, m_full)

        sw_cfg = {"sweep_min_atr": 0.03, "clv_min": 0.05, "wick_min": 0.1, "session_mode": "all"}
        pb_cfg = {"d1_spread_min": 0.05, "pb_tol_atr": 0.8, "clv_min": 0.05, "body_atr_min": 0.1, "session_mode": "all"}
        mr_cfg = {"bb_z_min": 1.0, "vwap_z_min": 0.5, "rsi_os": 45.0, "rsi_ob": 55.0, "vr_max": 2.0}

        s_sw_f = generate_h1h4_sweep_of_signals(df_full, m_full, of_full, sw_cfg)
        s_pb_f = generate_d1_structural_pb_signals(df_full, m_full, of_full, pb_cfg)
        s_mr_f = generate_h4_mr_of_signals(df_full, m_full, of_full, mr_cfg)
        s_c3g_f = generate_c3_gold_h1_signals(df_full, m_full)
        s_c3b_f = generate_c3_gbpusd_h4_signals(df_full, m_full)

        for k in (240, 360, 480, 519):
            sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
            m_sub = compute_multi_asset_math_layer(sub, spec)
            of_sub = compute_orderflow_features(sub, m_sub)
            for col in ("atr", "spread_atr", "bb_z_20", "rsi_14", "ema20_dist_atr", "d1_ema50_dir"):
                _assert_equal_val(self, m_sub.loc[k, col], m_full.loc[k, col], f"T3 math.{col} leaked at k={k}")

            pairs = [
                ("MA_SWEEP", s_sw_f, generate_h1h4_sweep_of_signals(sub, m_sub, of_sub, sw_cfg)),
                ("MA_D1PB", s_pb_f, generate_d1_structural_pb_signals(sub, m_sub, of_sub, pb_cfg)),
                ("MA_H4MR", s_mr_f, generate_h4_mr_of_signals(sub, m_sub, of_sub, mr_cfg)),
                ("MA_C3G", s_c3g_f, generate_c3_gold_h1_signals(sub, m_sub)),
                ("MA_C3B", s_c3b_f, generate_c3_gbpusd_h4_signals(sub, m_sub)),
            ]
            for nm, sf, ss in pairs:
                for col in ("sig_dir", "sl_price", "tp_price", "entry_price"):
                    _assert_equal_val(self, ss.loc[k, col], sf.loc[k, col], f"{nm}.{col} leaked at k={k}")

    def test_track3_portfolio_simulator_sl_before_tp_and_limit_realism(self) -> None:
        if MANIFEST_PATH.exists():
            spec = load_symbol_specs()["GOLD"]
        else:
            spec = SymbolSpec(
                symbol="GOLD",
                digits=2,
                point=0.01,
                contract_size=100.0,
                tick_size=0.01,
                tick_value=1.0,
                volume_min=0.01,
                volume_max=50.0,
                volume_step=0.01,
                swap_mode=0,
                swap_long=-15.0,
                swap_short=-15.0,
                triple_swap_weekday=2,
                fallback_spread_pts=15.0,
                slip_pts=2.0,
            )

        # Bar 0 emits market BUY -> fills bar 1 open -> bar 2 hits BOTH SL & TP -> MUST resolve SL!
        df = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-01 08:00:00", periods=5, freq="4h"),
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

        strm = SleeveStream("TEST_G", "GOLD", "H4", spec, df, sig, np.ones(5, dtype=bool))
        res = run_multi_asset_portfolio(
            [strm],
            cost=MULTI_COST_PROFILES["STD_XM"],
            rcfg=PortfolioRiskConfig(risk_per_sleeve_pct=0.015),
            start_equity=1000.0,
            n_trials_dsr=48,
        )
        self.assertEqual(res["trades"], 1)
        self.assertLess(res["end_eq"], 1000.0)
        self.assertEqual(res["pf"], 0.0)

        # Limit strict cross + same-bar limit TP blocked
        df_lim = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-01 08:00:00", periods=5, freq="4h"),
                "open": [2505.0, 2505.0, 2505.0, 2503.0, 2520.0],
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

        strm_lim = SleeveStream("TEST_G_LIM", "GOLD", "H4", spec, df_lim, sig_lim, np.ones(5, dtype=bool))
        res_lim = run_multi_asset_portfolio(
            [strm_lim],
            cost=MULTI_COST_PROFILES["STD_XM"],
            rcfg=PortfolioRiskConfig(risk_per_sleeve_pct=0.015),
            start_equity=1000.0,
            n_trials_dsr=48,
        )
        self.assertEqual(res_lim["trades"], 1)
        self.assertGreater(res_lim["end_eq"], 1000.0)
        self.assertGreaterEqual(res_lim["med_hold_hrs"], 8.0)

    def test_preregistered_budgets_and_json_integrity(self) -> None:
        self.assertLessEqual(len(t1_trials()), 16)
        self.assertLessEqual(len(t2_trials()), 16)
        self.assertLessEqual(len(SLEEVE_REGISTRY) + len(PORTFOLIO_TRIAL_SPECS), 16)

        j1 = json.loads((ROOT / "data" / "multi_asset" / "sniper_v5_1_track1_ict.json").read_text(encoding="utf-8"))
        j2 = json.loads((ROOT / "data" / "multi_asset" / "sniper_v5_1_track2_struct_of.json").read_text(encoding="utf-8"))
        j3 = json.loads((ROOT / "data" / "multi_asset" / "sniper_v5_1_track3_multi_asset.json").read_text(encoding="utf-8"))

        self.assertTrue(j1["prefix_invariance"]["passed"])
        self.assertEqual(j1["n_combined_dsr"], 48)
        self.assertLessEqual(j1["n_trials_track"], 16)
        self.assertTrue(j1["holdout_unlocked"])

        self.assertTrue(j2["prefix_invariance_self_check"]["passed"])
        self.assertEqual(j2["n_trials_dsr"], 48)
        self.assertLessEqual(j2["n_trials_track"], 16)
        self.assertTrue(j2["holdout_unlocked"])

        self.assertTrue(j3["prefix_invariance_self_check"]["passed"])
        self.assertEqual(j3["n_combined_dsr"], 48)
        self.assertLessEqual(j3["total_trials"], 16)
        self.assertTrue(j3["holdout_unlocked"])


if __name__ == "__main__":
    unittest.main()
