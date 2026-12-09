"""Stage A-E Clean-Slate Standalone Ablation & Controlled Combinations (Design + Val ONLY).

Strictly enforces holdout_unlocked=False (Blind 2026 vault is untouched).
Total pre-registered trials across Stages A-E: N = 48 (within N <= 48 budget).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.sniper_v5.backtest_engine import (
    ACCOUNT_PROFILES,
    COST_PROFILES,
    RiskThrottleConfig,
    run_backtest,
)
from research.sniper_v5.causal_primitives import (
    apply_math_regime_gate,
    combine_ict_orderflow_signals,
    compute_orderflow_features,
    compute_quant_math_layer,
    generate_ict_signals,
    generate_orderflow_signals,
    generate_smc_signals,
)
from research.sniper_v5.data_loader import load_dataset

OUT_PATH = ROOT / "data" / "multi_asset" / "sniper_v5_ablation_results.json"


def _strip_daily_returns(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "daily_returns"}


def _eval_split_pair(
    df: pd.DataFrame,
    sig: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    n_trials: int,
) -> Dict[str, Any]:
    acct = ACCOUNT_PROFILES["USD_1000"]
    rcfg = RiskThrottleConfig()
    out: Dict[str, Any] = {}
    for cost_key in ("RAW_15", "STD_XM"):
        cost = COST_PROFILES[cost_key]
        tr = _strip_daily_returns(run_backtest(df, sig, train_mask, cost=cost, acct=acct, rcfg=rcfg, n_trials_dsr=n_trials))
        va = _strip_daily_returns(run_backtest(df, sig, val_mask, cost=cost, acct=acct, rcfg=rcfg, n_trials_dsr=n_trials))
        out[cost_key] = {"train": tr, "val": va}
    return out


def _score_candidate(row: Dict[str, Any], cost_key: str = "RAW_15") -> float:
    """Rank candidates using Val Calmar & PF, penalizing tiny trade counts or Design failure."""
    tr = row["metrics"][cost_key]["train"]
    va = row["metrics"][cost_key]["val"]
    if tr["trades"] < 30 or va["trades"] < 20:
        return -999.0 + va["trades"] * 0.01
    if tr["pf"] < 0.90:
        return -50.0 + va["calmar"]
    return float(va["calmar"]) + 0.5 * (float(va["pf"]) - 1.0)


def _print_row(r: Dict[str, Any]) -> None:
    raw_t = r["metrics"]["RAW_15"]["train"]
    raw_v = r["metrics"]["RAW_15"]["val"]
    std_v = r["metrics"]["STD_XM"]["val"]
    print(
        f"{r['id']:22s} | {r['tf']:3s} | {r['pillar']:10s} | "
        f"TR RAW: PF={raw_t['pf']:5.2f} CAGR={raw_t['cagr_pct']:+6.1f}% DD={raw_t['max_dd_pct']:+5.1f}% n={raw_t['trades']:3d} | "
        f"VAL RAW: PF={raw_v['pf']:5.2f} CAGR={raw_v['cagr_pct']:+6.1f}% DD={raw_v['max_dd_pct']:+5.1f}% Cal={raw_v['calmar']:+5.2f} SL={raw_v['avg_sl_pts']:5.0f} n={raw_v['trades']:3d} ({raw_v['trades_per_day']:.2f}/d) | "
        f"VAL STD: PF={std_v['pf']:5.2f} CAGR={std_v['cagr_pct']:+6.1f}% DD={std_v['max_dd_pct']:+5.1f}%"
    )


def main() -> None:
    t0 = time.time()
    N_TOTAL_BUDGET = 48  # Pre-registered total trial budget across Stages A-E

    print("Loading M15 dataset (holdout_unlocked=False)...")
    df_m15, val_mask_m15 = load_dataset("M15", split="val", holdout_unlocked=False, include_htf=True)
    _, train_mask_m15 = load_dataset("M15", split="train", holdout_unlocked=False, include_htf=False)
    # Align train_mask_m15 length onto combined train+val M15 frame
    train_mask_m15_full = np.zeros(len(df_m15), dtype=bool)
    train_mask_m15_full[: len(train_mask_m15)] = train_mask_m15

    math_m15 = compute_quant_math_layer(df_m15)
    of_m15 = compute_orderflow_features(df_m15, math_m15)

    trials: List[Dict[str, Any]] = []

    def _run_spec(tid: str, tf: str, pillar: str, stage: str, cfg: Dict[str, Any], df_x: pd.DataFrame, m_x: pd.DataFrame, tm: np.ndarray, vm: np.ndarray, sig: pd.DataFrame) -> Dict[str, Any]:
        metrics = _eval_split_pair(df_x, sig, tm, vm, n_trials=N_TOTAL_BUDGET)
        rec = {
            "id": tid,
            "tf": tf,
            "pillar": pillar,
            "stage": stage,
            "cfg": cfg,
            "metrics": metrics,
        }
        trials.append(rec)
        _print_row(rec)
        return rec

    # ------------------------------------------------------------------
    # STAGE A: 18 Standalone Pillar Configs on M15 (6 SMC, 6 ICT, 6 OF)
    # ------------------------------------------------------------------
    print("\n=== STAGE A: STANDALONE PILLARS ON GOLD M15 (18 Configs) ===")
    smc_specs = [
        ("M15_SMC_1_OB_R25", {"swing_left": 3, "swing_right": 3, "disp_atr": 0.85, "entry_style": "ob_retest", "use_htf_bias": True, "use_discount_premium": True, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_SMC_2_OB_R30", {"swing_left": 3, "swing_right": 3, "disp_atr": 0.85, "entry_style": "ob_retest", "use_htf_bias": True, "use_discount_premium": True, "session_mode": "london_ny", "rr": 3.0}),
        ("M15_SMC_3_OB_L53", {"swing_left": 5, "swing_right": 3, "disp_atr": 0.80, "entry_style": "ob_retest", "use_htf_bias": True, "use_discount_premium": True, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_SMC_4_CONF_HTF", {"swing_left": 3, "swing_right": 3, "disp_atr": 0.80, "entry_style": "bos_pullback_confirm", "use_htf_bias": True, "use_discount_premium": True, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_SMC_5_CONF_RAW", {"swing_left": 3, "swing_right": 3, "disp_atr": 0.85, "entry_style": "bos_pullback_confirm", "use_htf_bias": False, "use_discount_premium": False, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_SMC_6_KZ_BE", {"swing_left": 3, "swing_right": 3, "disp_atr": 0.75, "entry_style": "bos_pullback_confirm", "use_htf_bias": True, "use_discount_premium": False, "session_mode": "killzones", "rr": 3.0, "be_r": 1.5, "trail_start_r": 2.5}),
    ]
    smc_sigs: Dict[str, Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]] = {}
    for tid, cfg in smc_specs:
        sig = generate_smc_signals(df_m15, math_m15, cfg)
        rec = _run_spec(tid, "M15", "SMC", "A", cfg, df_m15, math_m15, train_mask_m15_full, val_mask_m15, sig)
        smc_sigs[tid] = (cfg, sig, rec)

    ict_specs = [
        ("M15_ICT_1_FVG_KZ", {"sweep_min_atr": 0.10, "use_swings": True, "swing_lr": 4, "entry_style": "sweep_fvg_retest", "fvg_min_atr": 0.20, "session_mode": "killzones", "rr": 2.5}),
        ("M15_ICT_2_FVG_SES", {"sweep_min_atr": 0.10, "use_swings": False, "entry_style": "sweep_fvg_retest", "fvg_min_atr": 0.18, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_ICT_3_FVG_CE", {"sweep_min_atr": 0.12, "use_swings": True, "swing_lr": 4, "entry_style": "sweep_fvg_retest", "fvg_min_atr": 0.20, "fvg_ce_50": True, "session_mode": "london_ny", "rr": 3.0}),
        ("M15_ICT_4_REC_KZ", {"sweep_min_atr": 0.10, "use_swings": True, "swing_lr": 4, "entry_style": "sweep_reclaim_close", "session_mode": "killzones", "rr": 2.5}),
        ("M15_ICT_5_REC_LNY", {"sweep_min_atr": 0.10, "use_swings": True, "swing_lr": 4, "entry_style": "sweep_reclaim_close", "session_mode": "london_ny", "rr": 2.5}),
        ("M15_ICT_6_REC_ASPD", {"sweep_min_atr": 0.10, "use_swings": False, "entry_style": "sweep_reclaim_close", "session_mode": "london_ny", "rr": 3.0, "be_r": 1.5}),
    ]
    ict_sigs: Dict[str, Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]] = {}
    for tid, cfg in ict_specs:
        sig = generate_ict_signals(df_m15, math_m15, cfg)
        rec = _run_spec(tid, "M15", "ICT", "A", cfg, df_m15, math_m15, train_mask_m15_full, val_mask_m15, sig)
        ict_sigs[tid] = (cfg, sig, rec)

    of_specs = [
        ("M15_OF_1_ABS_LNY", {"setup_type": "absorption_reversal", "vol_z_min": 1.0, "wick_min": 0.45, "vwap_z_min": 1.2, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_OF_2_ABS_STR", {"setup_type": "absorption_reversal", "vol_z_min": 1.3, "wick_min": 0.50, "vwap_z_min": 1.5, "session_mode": "killzones", "rr": 3.0}),
        ("M15_OF_3_CVDDIV_24", {"setup_type": "cvd_divergence", "div_win": 24, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_OF_4_CVDDIV_32", {"setup_type": "cvd_divergence", "div_win": 32, "session_mode": "killzones", "rr": 3.0}),
        ("M15_OF_5_INITPB_LNY", {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5}),
        ("M15_OF_6_INITPB_BE", {"setup_type": "initiative_flow_pullback", "vol_z_min": 1.1, "session_mode": "london_ny", "rr": 3.0, "be_r": 1.5}),
    ]
    of_sigs: Dict[str, Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]] = {}
    for tid, cfg in of_specs:
        sig = generate_orderflow_signals(df_m15, math_m15, cfg)
        rec = _run_spec(tid, "M15", "OrderFlow", "A", cfg, df_m15, math_m15, train_mask_m15_full, val_mask_m15, sig)
        of_sigs[tid] = (cfg, sig, rec)

    # Pick top candidate per pillar on Design+Val score (no 2026 touched!)
    best_smc_id = max(smc_sigs, key=lambda k: _score_candidate(smc_sigs[k][2]))
    best_ict_id = max(ict_sigs, key=lambda k: _score_candidate(ict_sigs[k][2]))
    best_of_id = max(of_sigs, key=lambda k: _score_candidate(of_sigs[k][2]))
    best_a_id = max([best_smc_id, best_ict_id, best_of_id], key=lambda k: _score_candidate((smc_sigs | ict_sigs | of_sigs)[k][2]))
    print(f"\nStage A Top per Pillar -> SMC: {best_smc_id}, ICT: {best_ict_id}, OF: {best_of_id} | Overall Best A: {best_a_id}")

    # ------------------------------------------------------------------
    # STAGE B: 8 Quant Math Regime Gate Trials on Stage A Winners
    # ------------------------------------------------------------------
    print("\n=== STAGE B: QUANT MATH REGIME GATE LIFT ON M15 (8 Configs) ===")
    all_a = smc_sigs | ict_sigs | of_sigs
    math_specs = [
        ("M15_MATH_1_ICT_H1", best_ict_id, {"math_align_h1": True, "math_max_spread_atr": 0.25}),
        ("M15_MATH_2_ICT_D1", best_ict_id, {"math_align_d1": True, "math_max_spread_atr": 0.25}),
        ("M15_MATH_3_ICT_VR", best_ict_id, {"math_vr_max": 1.15, "math_min_abs_vwap_z": 0.8, "math_max_spread_atr": 0.25}),
        ("M15_MATH_4_OF_H1", best_of_id, {"math_align_h1": True, "math_max_spread_atr": 0.25}),
        ("M15_MATH_5_OF_D1", best_of_id, {"math_align_d1": True, "math_max_spread_atr": 0.25}),
        ("M15_MATH_6_OF_MR", best_of_id, {"math_vr_max": 1.15, "math_min_abs_vwap_z": 1.0, "math_max_spread_atr": 0.25}),
        ("M15_MATH_7_SMC_HURST", best_smc_id, {"math_hurst_min": 0.90, "math_align_d1": True, "math_max_spread_atr": 0.25}),
        ("M15_MATH_8_SMC_H1", best_smc_id, {"math_align_h1": True, "math_vr_min": 0.95, "math_max_spread_atr": 0.25}),
    ]
    stage_b_sigs: Dict[str, Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]] = {}
    for tid, src_id, mcfg in math_specs:
        src_cfg, src_sig, _ = all_a[src_id]
        gated = apply_math_regime_gate(src_sig, math_m15, mcfg)
        merged_cfg = {"base": src_id, **src_cfg, **mcfg}
        rec = _run_spec(tid, "M15", "MathGate", "B", merged_cfg, df_m15, math_m15, train_mask_m15_full, val_mask_m15, gated)
        stage_b_sigs[tid] = (merged_cfg, gated, rec)

    # ------------------------------------------------------------------
    # STAGE C: 8 Controlled Cross-Pillar Combinations on M15
    # ------------------------------------------------------------------
    print("\n=== STAGE C: CONTROLLED CROSS-PILLAR COMBINATIONS ON M15 (8 Configs) ===")
    ict_fvg_base_cfg = ict_sigs["M15_ICT_2_FVG_SES"][0]
    ict_rec_base_cfg = ict_sigs["M15_ICT_5_REC_LNY"][0]
    best_ict_sig = ict_sigs[best_ict_id][1]
    best_ict_cfg = ict_sigs[best_ict_id][0]

    combo_specs: List[Tuple[str, Dict[str, Any], pd.DataFrame]] = []

    # C1 & C2: Best ICT + OrderFlow Filter vs Tiering
    c1 = combine_ict_orderflow_signals(df_m15, math_m15, best_ict_sig, of_m15, {"require_of": True, "of_vol_z_min": 0.5, "of_clv_min": 0.15})
    combo_specs.append(("M15_CMB_1_ICT_OF_REQ", {"base": best_ict_id, "require_of": True, "of_vol_z_min": 0.5}, c1))

    c2 = combine_ict_orderflow_signals(df_m15, math_m15, best_ict_sig, of_m15, {"require_of": False, "of_vol_z_min": 0.8, "of_clv_min": 0.25})
    combo_specs.append(("M15_CMB_2_ICT_OF_TIER", {"base": best_ict_id, "require_of": False, "of_vol_z_min": 0.8}, c2))

    # C3 & C4: ICT Reclaim + OF + D1/H1 Math Alignment
    c3 = apply_math_regime_gate(c1, math_m15, {"math_align_d1": True, "math_max_spread_atr": 0.25})
    combo_specs.append(("M15_CMB_3_ICT_OF_D1", {"base": best_ict_id, "require_of": True, "math_align_d1": True}, c3))

    c4 = apply_math_regime_gate(c1, math_m15, {"math_align_h1": True, "math_max_spread_atr": 0.25})
    combo_specs.append(("M15_CMB_4_ICT_OF_H1", {"base": best_ict_id, "require_of": True, "math_align_h1": True}, c4))

    # C5: ICT Sweep Reclaim + OF Strict Absorption (tighter CLV/vol_z + trailing BE)
    rec_sig_tr = generate_ict_signals(df_m15, math_m15, {**ict_rec_base_cfg, "rr": 3.0, "be_r": 1.5})
    c5 = combine_ict_orderflow_signals(df_m15, math_m15, rec_sig_tr, of_m15, {"require_of": True, "of_vol_z_min": 0.9, "of_clv_min": 0.25})
    combo_specs.append(("M15_CMB_5_REC_OF_BE", {"base": "ICT_REC", "require_of": True, "of_vol_z_min": 0.9, "rr": 3.0, "be_r": 1.5}, c5))

    # C6: SMC OB/Confirm + OrderFlow Confirmation
    best_smc_sig = smc_sigs[best_smc_id][1]
    c6 = combine_ict_orderflow_signals(df_m15, math_m15, best_smc_sig, of_m15, {"require_of": True, "of_vol_z_min": 0.4, "of_clv_min": 0.15})
    combo_specs.append(("M15_CMB_6_SMC_OF", {"base": best_smc_id, "require_of": True, "of_vol_z_min": 0.4}, c6))

    # C7: SMC + OrderFlow + D1 Math
    c7 = apply_math_regime_gate(c6, math_m15, {"math_align_d1": True, "math_max_spread_atr": 0.25})
    combo_specs.append(("M15_CMB_7_SMC_OF_D1", {"base": best_smc_id, "require_of": True, "math_align_d1": True}, c7))

    # C8: ICT FVG + OF + H1 Math
    fvg_sig = ict_sigs["M15_ICT_1_FVG_KZ"][1] if "M15_ICT_1_FVG_KZ" in ict_sigs else generate_ict_signals(df_m15, math_m15, ict_fvg_base_cfg)
    c8_of = combine_ict_orderflow_signals(df_m15, math_m15, fvg_sig, of_m15, {"require_of": True, "of_vol_z_min": 0.5, "of_clv_min": 0.15})
    c8 = apply_math_regime_gate(c8_of, math_m15, {"math_align_h1": True, "math_max_spread_atr": 0.25})
    combo_specs.append(("M15_CMB_8_FVG_OF_H1", {"base": "M15_ICT_1_FVG_KZ", "require_of": True, "math_align_h1": True}, c8))

    for tid, cfg, sig in combo_specs:
        _run_spec(tid, "M15", "Combo", "C", cfg, df_m15, math_m15, train_mask_m15_full, val_mask_m15, sig)

    # ------------------------------------------------------------------
    # STAGE D: Secondary TF (GOLD M5) Benchmark (10 Configs, Design+Val ONLY)
    # ------------------------------------------------------------------
    print("\n=== STAGE D: SECONDARY TF GOLD M5 BENCHMARK (10 Configs) ===")
    df_m5, val_mask_m5 = load_dataset("M5", split="val", holdout_unlocked=False, include_htf=True)
    _, train_mask_m5_sub = load_dataset("M5", split="train", holdout_unlocked=False, include_htf=False)
    train_mask_m5 = np.zeros(len(df_m5), dtype=bool)
    train_mask_m5[: len(train_mask_m5_sub)] = train_mask_m5_sub

    math_m5 = compute_quant_math_layer(df_m5)
    of_m5 = compute_orderflow_features(df_m5, math_m5)

    m5_specs: List[Tuple[str, str, Dict[str, Any], pd.DataFrame]] = []

    # 2 SMC on M5
    m5_smc1_cfg = {"swing_left": 4, "swing_right": 3, "disp_atr": 0.9, "entry_style": "bos_pullback_confirm", "use_htf_bias": True, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 3.0}
    m5_smc2_cfg = {"swing_left": 4, "swing_right": 3, "disp_atr": 0.9, "entry_style": "ob_retest", "use_htf_bias": True, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 3.0}
    m5_specs.append(("M5_SMC_1_CONF", "SMC", m5_smc1_cfg, generate_smc_signals(df_m5, math_m5, m5_smc1_cfg)))
    m5_specs.append(("M5_SMC_2_OB", "SMC", m5_smc2_cfg, generate_smc_signals(df_m5, math_m5, m5_smc2_cfg)))

    # 3 ICT on M5
    m5_ict1_cfg = {"sweep_min_atr": 0.12, "use_swings": True, "swing_lr": 5, "entry_style": "sweep_fvg_retest", "fvg_min_atr": 0.25, "session_mode": "killzones", "rr": 2.5, "min_sl_dollars": 3.0}
    m5_ict2_cfg = {"sweep_min_atr": 0.12, "use_swings": True, "swing_lr": 5, "entry_style": "sweep_reclaim_close", "session_mode": "killzones", "rr": 2.5, "min_sl_dollars": 3.0}
    m5_ict3_cfg = {"sweep_min_atr": 0.12, "use_swings": False, "entry_style": "sweep_reclaim_close", "session_mode": "london_ny", "rr": 3.0, "min_sl_dollars": 3.0}
    m5_ict1 = generate_ict_signals(df_m5, math_m5, m5_ict1_cfg)
    m5_ict2 = generate_ict_signals(df_m5, math_m5, m5_ict2_cfg)
    m5_ict3 = generate_ict_signals(df_m5, math_m5, m5_ict3_cfg)
    m5_specs.append(("M5_ICT_1_FVG_KZ", "ICT", m5_ict1_cfg, m5_ict1))
    m5_specs.append(("M5_ICT_2_REC_KZ", "ICT", m5_ict2_cfg, m5_ict2))
    m5_specs.append(("M5_ICT_3_REC_ASPD", "ICT", m5_ict3_cfg, m5_ict3))

    # 3 OrderFlow on M5
    m5_of1_cfg = {"setup_type": "absorption_reversal", "vol_z_min": 1.3, "wick_min": 0.50, "vwap_z_min": 1.4, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 3.0}
    m5_of2_cfg = {"setup_type": "cvd_divergence", "div_win": 36, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 3.0}
    m5_of3_cfg = {"setup_type": "initiative_flow_pullback", "vol_z_min": 1.2, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 3.0}
    m5_of1 = generate_orderflow_signals(df_m5, math_m5, m5_of1_cfg)
    m5_of2 = generate_orderflow_signals(df_m5, math_m5, m5_of2_cfg)
    m5_of3 = generate_orderflow_signals(df_m5, math_m5, m5_of3_cfg)
    m5_specs.append(("M5_OF_1_ABS_LNY", "OrderFlow", m5_of1_cfg, m5_of1))
    m5_specs.append(("M5_OF_2_CVDDIV", "OrderFlow", m5_of2_cfg, m5_of2))
    m5_specs.append(("M5_OF_3_INITPB", "OrderFlow", m5_of3_cfg, m5_of3))

    # 2 Combo/Math on M5
    m5_cmb1 = apply_math_regime_gate(
        combine_ict_orderflow_signals(df_m5, math_m5, m5_ict2, of_m5, {"require_of": True, "of_vol_z_min": 0.8, "of_clv_min": 0.20}),
        math_m5,
        {"math_align_h1": True, "math_max_spread_atr": 0.30},
    )
    m5_cmb2 = apply_math_regime_gate(
        m5_of3,
        math_m5,
        {"math_align_d1": True, "math_hurst_min": 0.90, "math_max_spread_atr": 0.30},
    )
    m5_specs.append(("M5_CMB_1_ICT_OF_H1", "Combo", {"base": "M5_ICT_2_REC_KZ", "require_of": True, "math_align_h1": True}, m5_cmb1))
    m5_specs.append(("M5_CMB_2_OF_INIT_D1", "MathGate", {"base": "M5_OF_3_INITPB", "math_align_d1": True, "math_hurst_min": 0.90}, m5_cmb2))

    for tid, pillar, cfg, sig in m5_specs:
        _run_spec(tid, "M5", pillar, "D", cfg, df_m5, math_m5, train_mask_m5, val_mask_m5, sig)

    # ------------------------------------------------------------------
    # STAGE E: Final 4 Pre-Registered Slots (M15 SL >= 500 pts + HTF Trend on Best Val Setups)
    # ------------------------------------------------------------------
    print("\n=== STAGE E: SL >= 500 PTS + HTF TREND ALIGNMENT ON TOP VAL SETUPS (4 Configs) ===")
    e_specs = [
        (
            "M15_E1_INITPB_D1",
            "MathGate",
            {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5, "math_align_d1": True},
            apply_math_regime_gate(
                of_sigs["M15_OF_5_INITPB_LNY"][1],
                math_m15,
                {"math_align_d1": True, "math_max_spread_atr": 0.30},
            ),
        ),
        (
            "M15_E2_INITPB_SL5_D1",
            "MathGate",
            {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 5.0, "math_align_d1": True},
            apply_math_regime_gate(
                generate_orderflow_signals(df_m15, math_m15, {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 5.0}),
                math_m15,
                {"math_align_d1": True, "math_max_spread_atr": 0.30},
            ),
        ),
        (
            "M15_E3_FVGCE_SL5_H1",
            "MathGate",
            {"base": "M15_ICT_3_FVG_CE", "min_sl_dollars": 5.0, "math_align_h1": True},
            apply_math_regime_gate(
                generate_ict_signals(df_m15, math_m15, {**ict_sigs["M15_ICT_3_FVG_CE"][0], "min_sl_dollars": 5.0}),
                math_m15,
                {"math_align_h1": True, "math_max_spread_atr": 0.30},
            ),
        ),
        (
            "M15_E4_INITPB_SL5_H1",
            "MathGate",
            {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5, "be_r": 1.5, "min_sl_dollars": 5.0, "math_align_h1": True},
            apply_math_regime_gate(
                generate_orderflow_signals(df_m15, math_m15, {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5, "be_r": 1.5, "min_sl_dollars": 5.0}),
                math_m15,
                {"math_align_h1": True, "math_max_spread_atr": 0.30},
            ),
        ),
    ]
    for tid, pillar, cfg, sig in e_specs:
        _run_spec(tid, "M15", pillar, "E", cfg, df_m15, math_m15, train_mask_m15_full, val_mask_m15, sig)

    # Rank overall top candidates on Val RAW_15 & Val STD_XM (NEVER having looked at 2026!)
    ranked_raw = sorted(trials, key=lambda r: _score_candidate(r, "RAW_15"), reverse=True)
    ranked_std = sorted(trials, key=lambda r: _score_candidate(r, "STD_XM"), reverse=True)

    print("\n=== TOP 8 ON VAL (OOS-1, NO 2026 TOUCHED) — RAW_15 RANKING ===")
    for r in ranked_raw[:8]:
        _print_row(r)

    payload = {
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "total_trials": len(trials),
        "n_budget": N_TOTAL_BUDGET,
        "holdout_unlocked": False,
        "top_val_raw_ids": [r["id"] for r in ranked_raw[:5]],
        "top_val_std_ids": [r["id"] for r in ranked_std[:5]],
        "trials": trials,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {len(trials)} trials to {OUT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
