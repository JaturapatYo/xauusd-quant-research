"""Stage 3 Final Audit: One-Time Blind 2026 Holdout Unlock, Cost/Account Stress, Plateau, & Benchmarks.

Evaluates ONLY frozen Val-selected candidates on Blind 2026 Holdout (2026-01-08 .. 2026-11-23),
computes Cent 5,000 USC & USD 1,000 results, 1.5x Cost Stress, Parameter Sensitivity Plateau,
Block-Bootstrap p-values, and Honest DSR(N_total = 48).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.sniper_v5 import EMBARGO_1_END, EMBARGO_1_START, EMBARGO_2_END, EMBARGO_2_START, HOLDOUT_START, TRAIN_END, VAL_END, VAL_START
from research.sniper_v5.backtest_engine import (
    ACCOUNT_PROFILES,
    COST_PROFILES,
    RiskThrottleConfig,
    run_backtest,
)
from research.sniper_v5.causal_primitives import (
    apply_math_regime_gate,
    compute_quant_math_layer,
    generate_ict_signals,
    generate_orderflow_signals,
)
from research.sniper_v5.data_loader import load_dataset

ABLATION_JSON = ROOT / "data" / "multi_asset" / "sniper_v5_ablation_results.json"


def _strip(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "daily_returns"}


def _build_masks(df: pd.DataFrame, max_holdout_time: str = "2026-11-23 15:00:00") -> Dict[str, np.ndarray]:
    t = pd.to_datetime(df["time"])
    tr = (t <= pd.Timestamp(TRAIN_END)).to_numpy(dtype=bool)
    va = ((t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END))).to_numpy(dtype=bool)
    ho = ((t >= pd.Timestamp(HOLDOUT_START)) & (t <= pd.Timestamp(max_holdout_time))).to_numpy(dtype=bool)
    e1 = ((t >= pd.Timestamp(EMBARGO_1_START)) & (t <= pd.Timestamp(EMBARGO_1_END))).to_numpy(dtype=bool)
    e2 = ((t >= pd.Timestamp(EMBARGO_2_START)) & (t <= pd.Timestamp(EMBARGO_2_END))).to_numpy(dtype=bool)
    full = (~(e1 | e2)) & (t <= pd.Timestamp(max_holdout_time)).to_numpy(dtype=bool)
    return {"train": tr, "val": va, "holdout": ho, "full": full}


def _build_frozen_signal(cid: str, df: pd.DataFrame, math_df: pd.DataFrame) -> pd.DataFrame:
    if cid == "M15_E4_INITPB_SL5_H1":
        sig = generate_orderflow_signals(
            df, math_df,
            {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5, "be_r": 1.5, "min_sl_dollars": 5.0},
        )
        return apply_math_regime_gate(sig, math_df, {"math_align_h1": True, "math_max_spread_atr": 0.30})
    if cid == "M15_OF_6_INITPB_BE":
        return generate_orderflow_signals(
            df, math_df,
            {"setup_type": "initiative_flow_pullback", "vol_z_min": 1.1, "session_mode": "london_ny", "rr": 3.0, "be_r": 1.5},
        )
    if cid == "M15_OF_5_INITPB_LNY":
        return generate_orderflow_signals(
            df, math_df,
            {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5},
        )
    if cid == "M15_E3_FVGCE_SL5_H1":
        sig = generate_ict_signals(
            df, math_df,
            {"sweep_min_atr": 0.12, "use_swings": True, "swing_lr": 4, "entry_style": "sweep_fvg_retest", "fvg_min_atr": 0.20, "fvg_ce_50": True, "session_mode": "london_ny", "rr": 3.0, "min_sl_dollars": 5.0},
        )
        return apply_math_regime_gate(sig, math_df, {"math_align_h1": True, "math_max_spread_atr": 0.30})
    if cid == "M15_E2_INITPB_SL5_D1":
        sig = generate_orderflow_signals(
            df, math_df,
            {"setup_type": "initiative_flow_pullback", "vol_z_min": 0.9, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 5.0},
        )
        return apply_math_regime_gate(sig, math_df, {"math_align_d1": True, "math_max_spread_atr": 0.30})
    if cid == "M5_OF_1_ABS_LNY":
        return generate_orderflow_signals(
            df, math_df,
            {"setup_type": "absorption_reversal", "vol_z_min": 1.3, "wick_min": 0.50, "vwap_z_min": 1.4, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 3.0},
        )
    if cid == "M5_OF_2_CVDDIV":
        return generate_orderflow_signals(
            df, math_df,
            {"setup_type": "cvd_divergence", "div_win": 36, "session_mode": "london_ny", "rr": 2.5, "min_sl_dollars": 3.0},
        )
    raise ValueError(f"Unknown frozen id: {cid}")


def _buy_and_hold_stats(df: pd.DataFrame, mask: np.ndarray) -> Dict[str, Any]:
    sub = df.loc[mask].copy()
    sub["sday"] = (pd.to_datetime(sub["time"]) - pd.Timedelta(hours=1)).dt.normalize()
    daily_close = sub.groupby("sday")["close"].last().sort_index()
    eq = daily_close / daily_close.iloc[0]
    yrs = max(1e-6, (daily_close.index[-1] - daily_close.index[0]).days / 365.25)
    ret = eq.pct_change().dropna()
    dd = ((eq - eq.cummax()) / eq.cummax()).min() * 100.0
    cagr = ((eq.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    sr = float(ret.mean() / ret.std(ddof=1) * np.sqrt(252.0)) if len(ret) > 2 and ret.std(ddof=1) > 0 else 0.0
    return {
        "cagr_pct": round(float(cagr), 2),
        "total_ret_pct": round(float((eq.iloc[-1] - 1.0) * 100.0), 2),
        "max_dd_pct": round(float(dd), 2),
        "sharpe": round(sr, 2),
        "calmar": round(float(cagr / abs(dd)) if abs(dd) > 1e-6 else 0.0, 2),
    }


def main() -> None:
    t0 = time.time()
    ablation = json.loads(ABLATION_JSON.read_text(encoding="utf-8"))
    n_trials = int(ablation.get("total_trials", 48))

    print("Unlocking Blind 2026 Holdout ONCE for frozen Val candidates...")
    df_m15, _ = load_dataset("M15", split="full", holdout_unlocked=True, include_htf=True)
    math_m15 = compute_quant_math_layer(df_m15)
    masks_m15 = _build_masks(df_m15)

    df_m5, _ = load_dataset("M5", split="full", holdout_unlocked=True, include_htf=True)
    math_m5 = compute_quant_math_layer(df_m5)
    masks_m5 = _build_masks(df_m5)

    frozen_specs = [
        ("M15_E4_INITPB_SL5_H1", "M15"),
        ("M15_OF_6_INITPB_BE", "M15"),
        ("M15_OF_5_INITPB_LNY", "M15"),
        ("M15_E3_FVGCE_SL5_H1", "M15"),
        ("M15_E2_INITPB_SL5_D1", "M15"),
        ("M5_OF_1_ABS_LNY", "M5"),
        ("M5_OF_2_CVDDIV", "M5"),
    ]

    rcfg = RiskThrottleConfig()
    rcfg_unhalted = RiskThrottleConfig(dd_halt=-999.0)  # keeps 1.0/0.75/0.50 throttle, disables permanent Train latch
    holdout_results: Dict[str, Any] = {}
    ho_daily_returns: Dict[str, pd.Series] = {}

    for cid, tf in frozen_specs:
        df_x, m_x, mk = (df_m15, math_m15, masks_m15) if tf == "M15" else (df_m5, math_m5, masks_m5)
        sig = _build_frozen_signal(cid, df_x, m_x)

        res_block: Dict[str, Any] = {"tf": tf}
        combos = [
            ("USD_RAW_15", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], rcfg),
            ("USD_RAW_UNHALTED", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_15"], rcfg_unhalted),
            ("USD_STD_XM", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["STD_XM"], rcfg),
            ("USD_RAW_STRESS_1_5X", ACCOUNT_PROFILES["USD_1000"], COST_PROFILES["RAW_STRESS_1_5X"], rcfg),
            ("CENT_RAW_15", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["RAW_15"], rcfg),
            ("CENT_STD_XM", ACCOUNT_PROFILES["CENT_5000"], COST_PROFILES["STD_XM"], rcfg),
        ]
        for label, acct, cost, rc in combos:
            sp_out = {}
            for sp_name in ("train", "val", "holdout", "full"):
                r = run_backtest(df_x, sig, mk[sp_name], cost=cost, acct=acct, rcfg=rc, n_trials_dsr=n_trials)
                if label == "USD_RAW_15" and sp_name == "holdout":
                    ho_daily_returns[cid] = r["daily_returns"]
                sp_out[sp_name] = _strip(r)
            res_block[label] = sp_out

        holdout_results[cid] = res_block
        h_raw = res_block["USD_RAW_15"]["holdout"]
        h_std = res_block["USD_STD_XM"]["holdout"]
        h_str = res_block["USD_RAW_STRESS_1_5X"]["holdout"]
        h_cent = res_block["CENT_RAW_15"]["holdout"]
        f_unh = res_block["USD_RAW_UNHALTED"]["full"]
        print(
            f"{cid:22s} | HO26 RAW: PF={h_raw['pf']:4.2f} WR={h_raw['wr_pct']:4.1f}% Ret={h_raw['total_ret_pct']:+6.1f}% DD={h_raw['max_dd_pct']:+5.1f}% SL={h_raw['avg_sl_pts']:4.0f} n={h_raw['trades']:3d} ({h_raw['trades_per_day']:.2f}/d) p={h_raw['p_boot']:.4f} | "
            f"STD PF={h_std['pf']:4.2f} ({h_std['total_ret_pct']:+5.1f}%) | 1.5x PF={h_str['pf']:4.2f} | CENT PF={h_cent['pf']:4.2f} ({h_cent['total_ret_pct']:+5.1f}%) | "
            f"FULL_UNHALT: PF={f_unh['pf']:4.2f} CAGR={f_unh['cagr_pct']:+5.1f}% DD={f_unh['max_dd_pct']:+5.1f}% n={f_unh['trades']:3d} DSR={f_unh['dsr']:.3f}"
        )

    # Parameter Sensitivity Plateau around top Val+H1 candidates (M15_E4_INITPB_SL5_H1 & M15_E3_FVGCE_SL5_H1)
    print("\n=== PARAMETER SENSITIVITY PLATEAU (M15_E4 & M15_E3) ===")
    plateau: Dict[str, List[Dict[str, Any]]] = {"M15_E4_INITPB_SL5_H1": [], "M15_E3_FVGCE_SL5_H1": []}

    e4_perturbations = [
        ("vol_z=0.7", {"vol_z_min": 0.7, "rr": 2.5, "min_sl_dollars": 5.0, "be_r": 1.5}),
        ("vol_z=0.9 (base)", {"vol_z_min": 0.9, "rr": 2.5, "min_sl_dollars": 5.0, "be_r": 1.5}),
        ("vol_z=1.1", {"vol_z_min": 1.1, "rr": 2.5, "min_sl_dollars": 5.0, "be_r": 1.5}),
        ("rr=2.0", {"vol_z_min": 0.9, "rr": 2.0, "min_sl_dollars": 5.0, "be_r": 1.5}),
        ("rr=3.0", {"vol_z_min": 0.9, "rr": 3.0, "min_sl_dollars": 5.0, "be_r": 1.5}),
        ("min_sl=4.0", {"vol_z_min": 0.9, "rr": 2.5, "min_sl_dollars": 4.0, "be_r": 1.5}),
        ("min_sl=6.0", {"vol_z_min": 0.9, "rr": 2.5, "min_sl_dollars": 6.0, "be_r": 1.5}),
        ("no_be", {"vol_z_min": 0.9, "rr": 2.5, "min_sl_dollars": 5.0, "be_r": np.nan}),
    ]
    for pname, p in e4_perturbations:
        sig = apply_math_regime_gate(
            generate_orderflow_signals(df_m15, math_m15, {"setup_type": "initiative_flow_pullback", "session_mode": "london_ny", **p}),
            math_m15,
            {"math_align_h1": True, "math_max_spread_atr": 0.30},
        )
        rv = _strip(run_backtest(df_m15, sig, masks_m15["val"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=n_trials))
        rh = _strip(run_backtest(df_m15, sig, masks_m15["holdout"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=n_trials))
        rf = _strip(run_backtest(df_m15, sig, masks_m15["full"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=n_trials))
        plateau["M15_E4_INITPB_SL5_H1"].append({"param": pname, "val": rv, "holdout": rh, "full": rf})
        print(f"  E4 {pname:18s} | VAL PF={rv['pf']:4.2f} ({rv['total_ret_pct']:+5.1f}%) | HO26 PF={rh['pf']:4.2f} ({rh['total_ret_pct']:+5.1f}%) | FULL PF={rf['pf']:4.2f} ({rf['cagr_pct']:+5.1f}%)")

    e3_perturbations = [
        ("sweep=0.08", {"sweep_min_atr": 0.08, "fvg_min_atr": 0.20, "rr": 3.0, "min_sl_dollars": 5.0}),
        ("sweep=0.12 (base)", {"sweep_min_atr": 0.12, "fvg_min_atr": 0.20, "rr": 3.0, "min_sl_dollars": 5.0}),
        ("sweep=0.16", {"sweep_min_atr": 0.16, "fvg_min_atr": 0.20, "rr": 3.0, "min_sl_dollars": 5.0}),
        ("fvg=0.15", {"sweep_min_atr": 0.12, "fvg_min_atr": 0.15, "rr": 3.0, "min_sl_dollars": 5.0}),
        ("fvg=0.25", {"sweep_min_atr": 0.12, "fvg_min_atr": 0.25, "rr": 3.0, "min_sl_dollars": 5.0}),
        ("rr=2.5", {"sweep_min_atr": 0.12, "fvg_min_atr": 0.20, "rr": 2.5, "min_sl_dollars": 5.0}),
        ("min_sl=4.0", {"sweep_min_atr": 0.12, "fvg_min_atr": 0.20, "rr": 3.0, "min_sl_dollars": 4.0}),
        ("min_sl=6.0", {"sweep_min_atr": 0.12, "fvg_min_atr": 0.20, "rr": 3.0, "min_sl_dollars": 6.0}),
    ]
    for pname, p in e3_perturbations:
        sig = apply_math_regime_gate(
            generate_ict_signals(df_m15, math_m15, {"use_swings": True, "swing_lr": 4, "entry_style": "sweep_fvg_retest", "fvg_ce_50": True, "session_mode": "london_ny", **p}),
            math_m15,
            {"math_align_h1": True, "math_max_spread_atr": 0.30},
        )
        rv = _strip(run_backtest(df_m15, sig, masks_m15["val"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=n_trials))
        rh = _strip(run_backtest(df_m15, sig, masks_m15["holdout"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=n_trials))
        rf = _strip(run_backtest(df_m15, sig, masks_m15["full"], cost=COST_PROFILES["RAW_15"], acct=ACCOUNT_PROFILES["USD_1000"], rcfg=rcfg, n_trials_dsr=n_trials))
        plateau["M15_E3_FVGCE_SL5_H1"].append({"param": pname, "val": rv, "holdout": rh, "full": rf})
        print(f"  E3 {pname:18s} | VAL PF={rv['pf']:4.2f} ({rv['total_ret_pct']:+5.1f}%) | HO26 PF={rh['pf']:4.2f} ({rh['total_ret_pct']:+5.1f}%) | FULL PF={rf['pf']:4.2f} ({rf['cagr_pct']:+5.1f}%)")

    # Buy & Hold GOLD benchmarks + daily return correlations on Holdout 2026
    bh_benchmarks = {sp: _buy_and_hold_stats(df_m15, masks_m15[sp]) for sp in ("train", "val", "holdout", "full")}
    ho_sub = df_m15.loc[masks_m15["holdout"]].copy()
    ho_sub["sday"] = (pd.to_datetime(ho_sub["time"]) - pd.Timedelta(hours=1)).dt.normalize()
    bh_ho_ret = ho_sub.groupby("sday")["close"].last().pct_change().dropna()

    corr_vs_bh = {}
    for cid, dr in ho_daily_returns.items():
        joined = pd.concat([dr.rename("strat"), bh_ho_ret.rename("bh")], axis=1).dropna()
        corr_vs_bh[cid] = round(float(joined["strat"].corr(joined["bh"])), 3) if len(joined) > 10 else None

    ablation["holdout_unlocked"] = True
    ablation["blind_holdout_2026_audit"] = {
        "audited_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "holdout_window": "2026-01-08 01:00:00 -> 2026-11-23 15:00:00",
        "frozen_candidates": holdout_results,
        "parameter_plateau": plateau,
        "buy_and_hold_gold": bh_benchmarks,
        "corr_vs_gold_bh_holdout_2026": corr_vs_bh,
    }
    ABLATION_JSON.write_text(json.dumps(ablation, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved complete Holdout 2026 audit to {ABLATION_JSON} in {time.time() - t0:.1f}s")
    print("Buy & Hold GOLD Benchmarks:", json.dumps(bh_benchmarks, indent=2))
    print("Correlation vs GOLD B&H (2026 Holdout):", corr_vs_bh)


if __name__ == "__main__":
    main()
