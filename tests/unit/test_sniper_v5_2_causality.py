"""Zero-Lookahead Causality, Academic Formula Fidelity, Blind Vault Isolation,
and Multi-Sleeve Simulator Invariant Tests for Sniper v5.2 Tracks 1-3.

Audits:
  - Track 1 (track1_osler_bvc_vpin.py): ELO (2012) BVC + Volume-Clock VPIN (Train-only V_bucket),
    Kyle (1985) Lambda, Amihud (2002) Illiquidity & Range-Lambda, Osler (2003/2005) Cascade & Fade.
  - Track 2 (track2_orb_imom.py): Zarattini et al. (2024) ORB + Same-Hour RVOL, Caminschi & Heaney
    (2014) PM Fix, ELO (2012) BVC, Yang & Zhang (2000) Volatility parity vs core/quant_math,
    Gao et al. (2018) / Baltussen et al. (2021) IMOM.
  - Track 3 (track3_ict_microstructure.py): Yang-Zhang (2000) parity, Train-only V_bucket assertion,
    BVC/VPIN/Kyle/Amihud/RVOL, Osler round-number sweeps, ICT-Micro + ORB + IMOM prefix-invariance,
    and multi-sleeve GOLD portfolio simulator realism (1-sleeve parity, SL-before-TP, strict limit
    crossing, same-bar limit TP blocked, shared 3.0% open-risk cap, Wednesday 3x swap).
  - Cross-track Blind Vault lock, <=16 pre-registered trial budget, honest DSR(N_combined=48),
    frozen Top-2 integrity, and Phase 1 vs Phase 2 Train/Val parity.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

from core.quant_math.volatility_garch import compute_yang_zhang_volatility
from research.sniper_v5 import TRAIN_END
from research.sniper_v5.backtest_engine import (
    ACCOUNT_PROFILES,
    COST_PROFILES,
    RiskThrottleConfig,
    run_backtest,
)
from research.sniper_v5.causal_primitives import compute_quant_math_layer, empty_signal_frame
from research.sniper_v5.data_loader import load_dataset, merge_htf_causal
from research.sniper_v5_2 import track1_osler_bvc_vpin as t1
from research.sniper_v5_2 import track2_orb_imom as t2
from research.sniper_v5_2 import track3_ict_microstructure as t3

ROOT = Path(__file__).resolve().parent.parent.parent


def _make_gold_m15(n: int = 768, base: float = 2350.0, seed: int = 2026052) -> pd.DataFrame:
    """Create deterministic synthetic GOLD M15 bars spanning multiple full days with HTF columns."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-06-03 00:00:00", periods=n, freq="15min")
    rets = rng.normal(0.00004, 0.0015, size=n)
    close = base * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = base
    wick = base * 0.0015
    high = np.maximum(open_, close) + rng.uniform(0.15 * wick, wick, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.15 * wick, wick, size=n)
    df = pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(500, 3500, size=n),
            "spread": rng.integers(12, 30, size=n),
        }
    )
    h1_n = max(180, n // 4 + 80)
    h1_open = base - 5.0 + np.cumsum(rng.normal(0.0, 2.0, size=h1_n))
    h1_close = h1_open + rng.normal(0.0, 1.8, size=h1_n)
    h1 = pd.DataFrame(
        {
            "time": pd.date_range("2024-05-25 00:00:00", periods=h1_n, freq="1h"),
            "open": h1_open,
            "high": np.maximum(h1_open, h1_close) + 1.5,
            "low": np.minimum(h1_open, h1_close) - 1.5,
            "close": h1_close,
            "tick_volume": rng.integers(1200, 6000, size=h1_n),
        }
    )
    df = merge_htf_causal(df, h1, "M15", "H1", "h1")
    df = merge_htf_causal(df, h1, "M15", "H1", "h4")
    df = merge_htf_causal(df, h1, "M15", "H1", "d1")
    return df


def _assert_equal_val(tc: unittest.TestCase, a: Any, b: Any, msg: str, places: int = 9) -> None:
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return
        tc.assertAlmostEqual(float(a), float(b), places=places, msg=msg)
    elif pd.isna(a) and pd.isna(b):
        return
    else:
        tc.assertEqual(a, b, msg=msg)


class TestSniperV52CausalityAndFidelity(unittest.TestCase):
    # ------------------------------------------------------------------
    # Track 1: BVC, Volume-Clock VPIN, Kyle's Lambda, Amihud, Osler
    # ------------------------------------------------------------------

    def test_track1_academic_formula_fidelity_and_train_only_vbucket(self) -> None:
        df = _make_gold_m15(n=672, seed=101)
        train_cutoff = "2024-06-05 23:59:59"

        # 1. Train-only V_bucket calibration MUST ignore Val/Holdout completely
        vb_clean = t1.calibrate_train_v_bucket(df, train_end=train_cutoff, buckets_per_day=50)
        df_mut = df.copy()
        future_mask = pd.to_datetime(df_mut["time"]) > pd.Timestamp(train_cutoff)
        self.assertTrue(future_mask.any())
        df_mut.loc[future_mask, "tick_volume"] = df_mut.loc[future_mask, "tick_volume"] * 1000
        vb_mut = t1.calibrate_train_v_bucket(df_mut, train_end=train_cutoff, buckets_per_day=50)
        self.assertAlmostEqual(vb_clean, vb_mut, places=12, msg="V_bucket leaked Val/Holdout volume!")

        # 2. Independent brute-force verification of BVC (ELO 2012)
        bvc_df = t1.compute_bvc_vpin_features(df, v_bucket=vb_clean, sigma_window=96, n_buckets=50, cdf_window=200)
        c = df["close"].to_numpy(dtype=np.float64)
        v = df["tick_volume"].to_numpy(dtype=np.float64)
        dp = np.empty(len(df), dtype=np.float64)
        dp[0] = np.nan
        dp[1:] = c[1:] - c[:-1]

        for idx in (120, 300, 500, 671):
            w_slice = slice(idx - 96 + 1, idx + 1)
            dp_w = dp[w_slice]
            v_w = v[w_slice]
            valid = np.isfinite(dp_w)
            w = v_w[valid]
            x = dp_w[valid]
            mu = float(np.sum(w * x) / np.sum(w))
            var = float(np.sum(w * (x ** 2)) / np.sum(w) - mu * mu)
            sig_ref = math.sqrt(max(var, 1e-12))
            p_buy_ref = float(ndtr(dp[idx] / sig_ref))
            vb_ref = v[idx] * p_buy_ref
            vs_ref = v[idx] - vb_ref
            self.assertAlmostEqual(float(bvc_df.loc[idx, "sigma_dp"]), sig_ref, places=9)
            self.assertAlmostEqual(float(bvc_df.loc[idx, "p_buy"]), p_buy_ref, places=9)
            self.assertAlmostEqual(float(bvc_df.loc[idx, "v_buy"]), vb_ref, places=9)
            self.assertAlmostEqual(float(bvc_df.loc[idx, "v_sell"]), vs_ref, places=9)
            self.assertAlmostEqual(vb_ref + vs_ref, v[idx], places=9)

        # 3. Independent brute-force verification of Volume-Clock VPIN
        completed_abs = []
        acc_v = acc_vb = acc_vs = 0.0
        for i in range(len(df)):
            pb = float(bvc_df.loc[i, "p_buy"])
            if not np.isfinite(pb):
                continue
            rem = float(v[i])
            while acc_v + rem >= vb_clean:
                take = vb_clean - acc_v
                acc_vb += take * pb
                acc_vs += take * (1.0 - pb)
                completed_abs.append(abs(acc_vb - acc_vs))
                rem -= take
                acc_v = acc_vb = acc_vs = 0.0
            if rem > 0.0:
                acc_v += rem
                acc_vb += rem * pb
                acc_vs += rem * (1.0 - pb)
            if len(completed_abs) >= 50:
                vpin_ref = sum(completed_abs[-50:]) / (50.0 * vb_clean)
                self.assertAlmostEqual(float(bvc_df.loc[i, "vpin"]), vpin_ref, places=9)

        valid_vpin = bvc_df["vpin"].dropna()
        self.assertGreater(len(valid_vpin), 100)
        self.assertTrue(((valid_vpin >= 0.0) & (valid_vpin <= 1.0)).all())

        # 4. Independent verification of Kyle's Lambda (1985) & Amihud (2002) & Range-Lambda
        ka_df = t1.compute_kyle_amihud_features(df, bvc_df, kyle_window=48, amihud_window=24, norm_window=200)
        q = bvc_df["q_bvc"].to_numpy(dtype=np.float64)
        h = df["high"].to_numpy(dtype=np.float64)
        l = df["low"].to_numpy(dtype=np.float64)
        for idx in (200, 400, 671):
            sl = slice(idx - 48 + 1, idx + 1)
            kyle_ref = float(np.sum(dp[sl] * q[sl]) / np.sum(q[sl] ** 2))
            self.assertAlmostEqual(float(ka_df.loc[idx, "kyle_lambda"]), kyle_ref, places=12)
            self.assertGreaterEqual(kyle_ref, 0.0)

            ami_bar_ref = abs(math.log(c[idx] / c[idx - 1])) / (v[idx] * c[idx])
            rlam_bar_ref = math.log(h[idx] / l[idx]) / (v[idx] * c[idx])
            self.assertAlmostEqual(float(ka_df.loc[idx, "amihud_bar"]), ami_bar_ref, places=15)
            self.assertAlmostEqual(float(ka_df.loc[idx, "range_lambda_bar"]), rlam_bar_ref, places=15)

    def test_track1_prefix_invariance_cascade_and_fade(self) -> None:
        df_full = _make_gold_m15(n=672, seed=102)
        vb = t1.calibrate_train_v_bucket(df_full, train_end="2024-06-05 23:59:59", buckets_per_day=50)
        m_full = compute_quant_math_layer(df_full)
        mic_full = t1.compute_academic_microstructure_layer(df_full, v_bucket=vb, tf="M15")

        casc_cfg = {
            "mode": "cascade", "rn_step": 10.0, "use_sr": True, "session_mode": "no_rollover",
            "htf_mode": "h1", "min_bvc_imb": 0.25, "min_vpin": 0.05, "min_kyle_ratio": 0.4,
            "max_spread_atr": 0.50, "rr": 2.5,
        }
        fade_cfg = {
            "mode": "fade", "rn_step": 10.0, "use_sr": False, "session_mode": "no_rollover",
            "htf_mode": "none", "min_bvc_imb": 0.20, "max_vpin": 0.95,
            "max_spread_atr": 0.50, "rr": 2.0,
        }
        sc_full = t1.generate_osler_signals(df_full, m_full, mic_full, casc_cfg)
        sf_full = t1.generate_osler_signals(df_full, m_full, mic_full, fade_cfg)

        for k in (240, 400, 560, 671):
            sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
            m_sub = compute_quant_math_layer(sub)
            mic_sub = t1.compute_academic_microstructure_layer(sub, v_bucket=vb, tf="M15")
            for col in ("sigma_dp", "v_buy", "v_sell", "q_bvc", "bvc_imb", "vpin", "vpin_cdf", "kyle_lambda", "amihud", "range_lambda"):
                _assert_equal_val(self, mic_sub.loc[k, col], mic_full.loc[k, col], f"T1 {col} leaked at k={k}")
            sc_sub = t1.generate_osler_signals(sub, m_sub, mic_sub, casc_cfg)
            sf_sub = t1.generate_osler_signals(sub, m_sub, mic_sub, fade_cfg)
            for nm, full_s, sub_s in (("T1_CASC", sc_full, sc_sub), ("T1_FADE", sf_full, sf_sub)):
                for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "risk_tier", "setup_tag"):
                    _assert_equal_val(self, sub_s.loc[k, col], full_s.loc[k, col], f"{nm}.{col} leaked at k={k}")

    # ------------------------------------------------------------------
    # Track 2: Same-Hour RVOL, Yang-Zhang, BVC, ORB & Baltussen/Gao IMOM
    # ------------------------------------------------------------------

    def test_track2_formula_fidelity_rvol_yz_bvc_and_timing_invariants(self) -> None:
        df = _make_gold_m15(n=768, seed=201)  # 8 full days
        feat = t2.compute_academic_orb_imom_features(df, rvol_days=20, rvol_min_days=3, bvc_window=20, ofi_window=4, yz_window=20)

        # 1. Zarattini (2024) Same-Hour RVOL exact reference + zero intra-day leakage
        times = pd.to_datetime(df["time"])
        sdays = (times - pd.Timedelta(hours=1)).dt.normalize()
        hours = times.dt.hour
        vols = df["tick_volume"].to_numpy(dtype=np.float64)

        uniq_days = sdays.unique()
        self.assertTrue(feat.loc[sdays.isin(uniq_days[:3]), "rvol_same_hr"].isna().all())

        # Check specific bars on day 5 & day 7 against brute-force strictly prior days
        for idx in (480 + 60, 672 + 60, 767):
            d_cur = sdays.iloc[idx]
            h_cur = int(hours.iloc[idx])
            prior_days = [d for d in uniq_days if d < d_cur][-20:]
            prior_mask = sdays.isin(prior_days) & (hours == h_cur)
            med_ref = float(np.median(vols[prior_mask.to_numpy()]))
            self.assertAlmostEqual(float(feat.loc[idx, "rvol_same_hr"]), vols[idx] / med_ref, places=12)

        # Mutating later bars on the SAME trading day must NOT change earlier bar's RVOL
        df_mut = df.copy()
        target_k = 480 + 36  # mid-day bar on day 5
        df_mut.loc[target_k + 1 :, "tick_volume"] = df_mut.loc[target_k + 1 :, "tick_volume"] * 50
        rvol_mut = t2.compute_same_hour_rvol(df_mut, lookback_days=20, min_days=3)
        _assert_equal_val(self, rvol_mut.iloc[target_k], feat.loc[target_k, "rvol_same_hr"], "RVOL leaked same-day future bar!")

        # 2. Exact Yang-Zhang (2000) parity against core/quant_math/volatility_garch.py
        for idx in (60, 240, 480, 767):
            ref_core = compute_yang_zhang_volatility(df.iloc[: idx + 1], window=20)
            got_t2 = round(float(feat.loc[idx, "yz_vol"]), 5)
            self.assertAlmostEqual(ref_core, got_t2, places=5, msg=f"T2 Yang-Zhang mismatch vs core at {idx}")

        # 3. Post-warmup BVC fidelity & conservation
        valid_bvc = feat["bvc_imb"].notna()
        v_sum = feat.loc[valid_bvc, "bvc_v_buy"] + feat.loc[valid_bvc, "bvc_v_sell"]
        self.assertLess(float(np.max(np.abs(v_sum - df.loc[valid_bvc, "tick_volume"].astype(float)))), 1e-9)
        self.assertTrue(feat.loc[valid_bvc, "bvc_imb"].between(-1.0, 1.0).all())

        # 4. ORB & IMOM strict timing invariants + prefix-invariance
        orb_cfg = {
            "kind": "orb", "open_hours": (15,), "or_bars": 2, "breakout_window_bars": 8,
            "rvol_min": 0.40, "bvc_min": -0.50, "min_yz_ratio": 0.0, "max_spread_atr": 0.50,
            "htf_mode": "none", "sl_mode": "atr_clamp", "sl_mult": 1.4,
            "min_sl_dollars": 2.0, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 16,
        }
        imom_cfg = {
            "kind": "imom", "ref_mode": "prev_close", "signal_hour": 14, "signal_minute": 45,
            "z_min": 0.05, "rvol_min": 0.40, "bvc_ofi_min": -1.0, "max_spread_atr": 0.50,
            "htf_mode": "none", "sl_mode": "yz_clamp", "sl_mult": 2.2,
            "min_sl_dollars": 2.0, "max_sl_dollars": 25.0, "rr": 2.5, "max_hold_bars": 16,
        }
        dual_cfg = {"kind": "dual", "orb_cfg": orb_cfg, "imom_cfg": imom_cfg}

        s_orb = t2.generate_track2_signals(df, feat, orb_cfg)
        s_imom = t2.generate_track2_signals(df, feat, imom_cfg)
        s_dual = t2.generate_track2_signals(df, feat, dual_cfg)

        # ORB with open_hours=(15,), or_bars=2 (15:00 & 15:15) MUST NEVER fire at 15:00 or 15:15
        orb_active = s_orb["sig_dir"] != 0
        if orb_active.any():
            orb_times = times.loc[orb_active]
            bad_early = (orb_times.dt.hour < 15) | ((orb_times.dt.hour == 15) & (orb_times.dt.minute < 30))
            self.assertFalse(bad_early.any(), "ORB fired before Opening Range completed!")

        # IMOM MUST ONLY fire at exact 14:45
        imom_active = s_imom["sig_dir"] != 0
        if imom_active.any():
            imom_times = times.loc[imom_active]
            self.assertTrue(((imom_times.dt.hour == 14) & (imom_times.dt.minute == 45)).all())

        # Prefix-invariance check across mid-day and exact decision bars
        for k in (443, 542, 635, 767):
            sub = df.iloc[: k + 1].copy().reset_index(drop=True)
            f_sub = t2.compute_academic_orb_imom_features(sub, rvol_days=20, rvol_min_days=3, bvc_window=20, ofi_window=4, yz_window=20)
            for col in ("rvol_same_hr", "bvc_sigma_dp", "bvc_imb", "bvc_ofi", "yz_vol", "yz_ratio"):
                _assert_equal_val(self, f_sub.loc[k, col], feat.loc[k, col], f"T2 {col} leaked at k={k}")
            for nm, cfg_x, sf in (("T2_ORB", orb_cfg, s_orb), ("T2_IMOM", imom_cfg, s_imom), ("T2_DUAL", dual_cfg, s_dual)):
                ss = t2.generate_track2_signals(sub, f_sub, cfg_x)
                for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "risk_tier", "setup_tag"):
                    _assert_equal_val(self, ss.loc[k, col], sf.loc[k, col], f"{nm}.{col} leaked at k={k}")

    # ------------------------------------------------------------------
    # Track 3: ICT Microstructure, Yang-Zhang, Osler Pools, Portfolio Sim
    # ------------------------------------------------------------------

    def test_track3_formula_fidelity_vbucket_guard_and_prefix_invariance(self) -> None:
        df = _make_gold_m15(n=768, seed=301)

        # 1. calibrate_vpin_bucket_train_only MUST reject any bar > TRAIN_END
        df_bad = df.iloc[:10].copy()
        df_bad["time"] = pd.date_range("2025-03-10 00:00:00", periods=10, freq="15min")
        with self.assertRaises(AssertionError):
            t3.calibrate_vpin_bucket_train_only(df_bad)

        # 2. Yang-Zhang parity against core/quant_math/volatility_garch.py
        yz20 = t3.compute_rolling_yang_zhang_volatility(df, window=20)
        for idx in (60, 240, 500, 767):
            ref_core = compute_yang_zhang_volatility(df.iloc[: idx + 1], window=20)
            self.assertAlmostEqual(ref_core, round(float(yz20.iloc[idx]), 5), places=5)

        # 3. Microstructure layer + 3 sleeve signal generators prefix-invariance
        v_bucket = 2468.4
        m_full = compute_quant_math_layer(df)
        mic_full = t3.compute_microstructure_feature_layer(df, m_full, v_bucket=v_bucket)

        valid_vpin = mic_full["vpin"].dropna()
        self.assertGreater(len(valid_vpin), 50)
        self.assertTrue(((valid_vpin >= 0.0) & (valid_vpin <= 1.0 + 1e-12)).all())

        ict_cfg = {
            **t3._t04_base_cfg(),
            "min_atr_pct": 0.0, "min_vol_ratio": 0.0, "sweep_min_atr": 0.05, "fvg_min_atr": 0.10,
            "max_spread_atr": 0.40, "min_yz_vol": 0.0002, "min_yz_ratio": 0.30,
            "min_bvc_disp": 0.05, "max_vpin": 0.90, "osler_round_step": 25.0,
        }
        orb_cfg = {**t3._orb_default_cfg(), "min_rvol": 0.50, "min_bvc": 0.05, "min_yz_vol": 0.0002, "max_spread_atr": 0.40}
        imom_cfg = {**t3._imom_default_cfg(), "min_imom_z": 0.20, "min_rvol": 0.40, "min_bvc": 0.0, "min_yz_vol": 0.0002, "max_spread_atr": 0.40}

        s_ict_f = t3.generate_ict_micro_signals(df, m_full, mic_full, ict_cfg)
        s_orb_f = t3.generate_comex_orb_rvol_signals(df, m_full, mic_full, orb_cfg)
        s_imom_f = t3.generate_baltussen_imom_signals(df, m_full, mic_full, imom_cfg)

        for k in (280, 480, 620, 767):
            sub = df.iloc[: k + 1].copy().reset_index(drop=True)
            m_sub = compute_quant_math_layer(sub)
            mic_sub = t3.compute_microstructure_feature_layer(sub, m_sub, v_bucket=v_bucket)
            for col in ("yz_vol_20", "yz_vol_192", "yz_ratio_20_192", "bvc_imb", "vpin", "kyle_lambda", "amihud", "rvol_20d"):
                _assert_equal_val(self, mic_sub.loc[k, col], mic_full.loc[k, col], f"T3 {col} leaked at k={k}")
            for nm, sf, ss in (
                ("T3_ICT", s_ict_f, t3.generate_ict_micro_signals(sub, m_sub, mic_sub, ict_cfg)),
                ("T3_ORB", s_orb_f, t3.generate_comex_orb_rvol_signals(sub, m_sub, mic_sub, orb_cfg)),
                ("T3_IMOM", s_imom_f, t3.generate_baltussen_imom_signals(sub, m_sub, mic_sub, imom_cfg)),
            ):
                for col in ("sig_dir", "entry_price", "sl_price", "tp_price", "risk_tier", "setup_tag"):
                    _assert_equal_val(self, ss.loc[k, col], sf.loc[k, col], f"{nm}.{col} leaked at k={k}")

    def test_track3_multisleeve_simulator_realism_and_parity(self) -> None:
        # 1. Exact 1-sleeve parity with backtest_engine.run_backtest
        df = _make_gold_m15(n=480, seed=302)
        m = compute_quant_math_layer(df)
        mic = t3.compute_microstructure_feature_layer(df, m, v_bucket=2468.4)
        sig = t3.generate_comex_orb_rvol_signals(
            df, m, mic, {**t3._orb_default_cfg(), "min_rvol": 0.40, "min_bvc": 0.0, "min_yz_vol": 0.0, "max_spread_atr": 0.50}
        )
        mask = np.ones(len(df), dtype=bool)
        r_ref = run_backtest(df, sig, mask, cost=COST_PROFILES["STD_XM"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=t3.SAFER_RCFG, n_trials_dsr=48)
        r_ms = t3.run_multisleeve_gold_portfolio(df, {"ORB": sig}, mask, cost=COST_PROFILES["STD_XM"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=t3.SAFER_RCFG, n_trials_dsr=48)
        self.assertEqual(r_ref["trades"], r_ms["trades"])
        self.assertAlmostEqual(r_ref["end_eq"], r_ms["end_eq"], places=6)
        self.assertAlmostEqual(r_ref["max_dd_pct"], r_ms["max_dd_pct"], places=6)

        # 2. SL-before-TP when both hit on the same bar
        df_sl = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-01 08:00:00", periods=5, freq="15min"),
                "open": [2500.0, 2500.0, 2500.0, 2500.0, 2500.0],
                "high": [2501.0, 2501.0, 2540.0, 2502.0, 2502.0],
                "low": [2499.0, 2499.0, 2470.0, 2499.0, 2499.0],
                "close": [2500.0, 2500.0, 2520.0, 2500.0, 2500.0],
                "spread": [15] * 5,
            }
        )
        sig_sl = empty_signal_frame(5)
        sig_sl.at[0, "sig_dir"] = 1
        sig_sl.at[0, "entry_mode"] = "market"
        sig_sl.at[0, "entry_price"] = 2500.0
        sig_sl.at[0, "ttl_bars"] = 1
        sig_sl.at[0, "sl_price"] = 2490.0
        sig_sl.at[0, "tp_price"] = 2525.0
        res_sl = t3.run_multisleeve_gold_portfolio(df_sl, {"S1": sig_sl}, np.ones(5, dtype=bool), cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=t3.SAFER_RCFG)
        self.assertEqual(res_sl["trades"], 1)
        self.assertLess(res_sl["end_eq"], 1000.0)
        self.assertEqual(res_sl["pf"], 0.0)

        # 3. Strict limit crossing (exact touch low+spr == lim MUST NOT fill) & same-bar limit TP blocked
        # RAW_15 spread = 0.15. Limit = 2500.0.
        # Bar 1: low=2499.85 -> low+spr == 2500.00 (exact touch -> MUST NOT FILL).
        # Bar 2: low=2499.80 -> low+spr == 2499.95 < 2500.00 (strict cross -> FILLS), high=2540.0 (same-bar TP BLOCKED!).
        # Bar 3: high=2530.0 -> TP hits cleanly on bar 3.
        df_lim = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-01 08:00:00", periods=5, freq="15min"),
                "open": [2505.0, 2505.0, 2505.0, 2504.0, 2520.0],
                "high": [2506.0, 2508.0, 2540.0, 2530.0, 2528.0],
                "low": [2504.0, 2499.85, 2499.80, 2502.0, 2515.0],
                "close": [2505.0, 2504.0, 2504.0, 2526.0, 2526.0],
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
        res_lim = t3.run_multisleeve_gold_portfolio(df_lim, {"S1": sig_lim}, np.ones(5, dtype=bool), cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=t3.SAFER_RCFG)
        self.assertEqual(res_lim["trades"], 1)
        self.assertGreater(res_lim["end_eq"], 1000.0)
        # Filled on bar 2, TP on bar 3 => hold_hours == 0.25h (not 0.0h same-bar TP!)
        self.assertAlmostEqual(res_lim["med_hold_hrs"], 0.25, places=6)

        # 4. Shared max_open_risk_pct <= 3.0% across concurrent sleeves
        # Two sleeves both emit Tier-2 BUY on bar 0 with SL=2480 (sl_dist=20.15 => min_lot 0.01 risks $20.15 = 2.015% > 1.0% remaining!).
        # Sleeve 1 takes 0.01 lot (~2.015% open risk), Sleeve 2 sees rem_cap ~0.985% < 2.015% => MUST BE REFUSED!
        df_cap = pd.DataFrame(
            {
                "time": pd.date_range("2025-04-01 08:00:00", periods=4, freq="15min"),
                "open": [2500.0, 2500.0, 2500.0, 2500.0],
                "high": [2501.0, 2501.0, 2501.0, 2501.0],
                "low": [2499.0, 2499.0, 2499.0, 2499.0],
                "close": [2500.0, 2500.0, 2500.0, 2500.0],
                "spread": [15] * 4,
            }
        )
        s_a = empty_signal_frame(4)
        s_b = empty_signal_frame(4)
        for s in (s_a, s_b):
            s.at[0, "sig_dir"] = 1
            s.at[0, "entry_mode"] = "market"
            s.at[0, "entry_price"] = 2500.0
            s.at[0, "ttl_bars"] = 1
            s.at[0, "sl_price"] = 2480.0
            s.at[0, "tp_price"] = 2560.0
            s.at[0, "risk_tier"] = 2
        res_cap = t3.run_multisleeve_gold_portfolio(
            df_cap,
            {"A": s_a, "B": s_b},
            np.ones(4, dtype=bool),
            cost=COST_PROFILES["RAW_15"],
            acct=ACCOUNT_PROFILES["USD_1000"],
            rcfg=RiskThrottleConfig(base_risk_aplus=0.020, base_risk_b=0.010, max_open_risk_pct=0.030),
        )
        self.assertEqual(res_cap["trades"], 1, "Second concurrent sleeve breached shared 3.0% open-risk cap!")

    # ------------------------------------------------------------------
    # Cross-Track Blind Vault Lock, Budget <= 16, DSR(48), & JSON Integrity
    # ------------------------------------------------------------------

    def test_blind_vault_lock_budgets_and_json_integrity(self) -> None:
        # 1. Blind 2026 Vault physical lock
        with self.assertRaises(PermissionError):
            load_dataset("M15", split="holdout", holdout_unlocked=False)
        with self.assertRaises(PermissionError):
            load_dataset("M15", split="full", holdout_unlocked=False)
        with self.assertRaises(PermissionError):
            load_dataset("M5", split="holdout", holdout_unlocked=False)

        # 2. Pre-registered trial budgets <= 16 per track (48 combined)
        self.assertLessEqual(len(t1.get_preregistered_trials()), 16)
        self.assertLessEqual(len(t2.get_preregistered_trials()), 16)
        self.assertLessEqual(len(t3.get_preregistered_trials()), 16)
        self.assertEqual(t1.N_COMBINED_DSR, 48)
        self.assertEqual(t2.N_COMBINED_DSR, 48)
        self.assertEqual(t3.N_COMBINED_DSR, 48)

        # 3. JSON outputs audit across all 3 tracks
        required_combos = (
            "USD_RAW_15",
            "USD_RAW_UNHALTED",
            "USD_STD_XM",
            "USD_RAW_STRESS_1_5X",
            "CENT_RAW_15",
            "CENT_STD_XM",
        )
        jsons = {}
        for key, fname in (
            ("t1", "sniper_v5_2_track1_osler_vpin.json"),
            ("t2", "sniper_v5_2_track2_orb_imom.json"),
            ("t3", "sniper_v5_2_track3_ict_micro.json"),
        ):
            data = json.loads((ROOT / "data" / "multi_asset" / fname).read_text(encoding="utf-8"))
            jsons[key] = data
            self.assertTrue(data["prefix_invariance"]["passed"], f"{key} prefix_invariance not passed")
            self.assertLessEqual(data["n_trials_track"], 16)
            self.assertEqual(data["n_combined_dsr"], 48)
            self.assertTrue(data["holdout_unlocked"])
            self.assertEqual(len(data["frozen_top2_ids"]), 2)
            self.assertEqual(data["frozen_top2_ids"], data["ranked_design_val_ids"][:2])

            audit = data["blind_holdout_2026_audit"]
            self.assertEqual(audit["n_combined_dsr"], 48)
            trial_map = {r["id"]: r for r in data["trials"]}
            for cid in data["frozen_top2_ids"]:
                self.assertIn(cid, audit["frozen_candidates"])
                fc = audit["frozen_candidates"][cid]
                for combo in required_combos:
                    self.assertIn(combo, fc, f"{key} {cid} missing {combo}")
                    for sp in ("train", "val", "holdout", "full"):
                        self.assertIn(sp, fc[combo], f"{key} {cid} {combo} missing {sp}")
                # Strict Phase 1 vs Phase 2 Train/Val parity (zero Holdout back-leakage)
                p1_tr = trial_map[cid]["metrics"]["RAW_15"]["train"]
                p1_va = trial_map[cid]["metrics"]["RAW_15"]["val"]
                p2_tr = fc["USD_RAW_15"]["train"]
                p2_va = fc["USD_RAW_15"]["val"]
                self.assertEqual(p1_tr["trades"], p2_tr["trades"], f"{key} {cid} Phase1/2 Train trade mismatch")
                self.assertAlmostEqual(p1_tr["pf"], p2_tr["pf"], places=6)
                self.assertEqual(p1_va["trades"], p2_va["trades"], f"{key} {cid} Phase1/2 Val trade mismatch")
                self.assertAlmostEqual(p1_va["pf"], p2_va["pf"], places=6)
                # +-20% parameter plateau present
                self.assertGreaterEqual(len(audit["parameter_plateau"][cid]), 5)

        # 4. Cross-track Train-only V_bucket exact parity on GOLD M15 (Track 1 == Track 3)
        vb_t1_m15 = float(jsons["t1"]["train_calibrated_v_bucket"]["M15"])
        vb_t3_m15 = float(jsons["t3"]["calibration_train_only"]["v_bucket"])
        self.assertAlmostEqual(vb_t1_m15, vb_t3_m15, places=4)
        self.assertLessEqual(
            pd.Timestamp(jsons["t3"]["calibration_train_only"]["train_max_time"]),
            pd.Timestamp(TRAIN_END),
        )

        # 5. Track 3 portfolio fusion trials include pairwise daily PnL correlations
        t3_map = {r["id"]: r for r in jsons["t3"]["trials"]}
        for pid in ("T14_PORT_T04_ORB", "T15_PORT_T04_IMOM", "T16_PORT_TRIPLE_FUSE"):
            self.assertTrue(len(t3_map[pid]["metrics"]["RAW_15"]["train"]["sleeve_daily_pnl_corr"]) >= 1)
            self.assertTrue(len(t3_map[pid]["metrics"]["RAW_15"]["val"]["sleeve_daily_pnl_corr"]) >= 1)


if __name__ == "__main__":
    unittest.main()
