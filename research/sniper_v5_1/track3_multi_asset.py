"""Track 3: Uncorrelated Multi-Asset Sniper v5.1 Portfolio Research.

Strictly causal, scale-free multi-asset Sniper sleeves evaluated across 7 real XM
broker datasets (GOLD, EURUSD, GBPUSD, USDJPY, US100Cash, US500Cash, OILCash) with:
  - Exact XM specs from multi_asset_manifest.json (point, tick_size, tick_value,
    contract_size, volume_min, volume_step, swap_long, conservative swap_short<=0,
    Wed/Fri 3x swap, real bar spreads with nonzero fallback + 1.5x cost stress).
  - Exact Blind Vault temporal splits across ALL assets:
      Design:       2019-01-01 .. 2025-02-28 (2018 bars used for causal warmup)
      Embargo 1:    2025-03-01 .. 2025-03-07 (excluded)
      Val (OOS-1):  2025-03-08 .. 2025-12-31
      Embargo 2:    2026-01-01 .. 2026-01-07 (excluded)
      Blind HO26:   2026-01-08 .. 2026-11-23 (physically blocked until frozen)
  - Three strictly causal scale-free archetypes:
      1) H1/H4 Liquidity Sweep + Displacement / Order-Flow Delta
      2) Structural Pullback aligned with D1 EMA50
      3) H4 VWAP/BB + Order-Flow Mean Reversion
  - Synchronized multi-asset event-driven portfolio simulator enforcing:
      * 1.0% - 1.5% risk per sleeve
      * Portfolio open-risk cap <= 4.5%
      * Gentle DD Throttle (-10% -> 0.75x, -16% -> 0.50x, -25% -> Halt)
      * SL-before-TP, limit strict crossing, same-bar limit TP disallowed
  - Pairwise daily PnL correlation matrix across sleeves & vs C3_DUAL_ASSET.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from research.sniper_v5.causal_primitives import (
    compute_causal_liquidity_levels,
    compute_orderflow_features,
    compute_quant_math_layer,
    detect_causal_swings,
    empty_signal_frame,
)
from research.sniper_v5.data_loader import merge_htf_causal
from research.stats import block_bootstrap_mean_ci, deflated_sharpe

MULTI_ASSET_DIR = ROOT / "data" / "multi_asset"
MANIFEST_PATH = MULTI_ASSET_DIR / "multi_asset_manifest.json"
OUT_JSON_PATH = MULTI_ASSET_DIR / "sniper_v5_1_track3_multi_asset.json"

DESIGN_START = "2019-01-01 00:00:00"
HOLDOUT_END = "2026-11-23 23:59:59"
N_COMBINED_DSR = 48
MAX_PRE_REGISTERED_TRIALS = 16


# ---------------------------------------------------------------------------
# XM Broker Specs & Multi-Asset Cost Profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SymbolSpec:
    symbol: str
    digits: int
    point: float
    contract_size: float
    tick_size: float
    tick_value: float
    volume_min: float
    volume_max: float
    volume_step: float
    swap_mode: int
    swap_long: float
    swap_short: float               # conservative <= 0
    triple_swap_weekday: int        # Python weekday (Mon=0..Sun=6), Wed=2, Fri=4
    fallback_spread_pts: float
    slip_pts: float

    @property
    def usd_per_unit_per_lot(self) -> float:
        if self.tick_size > 0 and self.tick_value > 0:
            return self.tick_value / self.tick_size
        return self.contract_size


@dataclass(frozen=True)
class MultiAssetCostProfile:
    name: str
    spread_mult: float = 1.0
    slip_mult: float = 1.0


MULTI_COST_PROFILES: Dict[str, MultiAssetCostProfile] = {
    "LOW_COST": MultiAssetCostProfile("LOW_COST", spread_mult=0.60, slip_mult=0.0),
    "STD_XM": MultiAssetCostProfile("STD_XM", spread_mult=1.00, slip_mult=1.0),
    "STRESS_1_5X": MultiAssetCostProfile("STRESS_1_5X", spread_mult=1.50, slip_mult=1.5),
}


@dataclass(frozen=True)
class PortfolioRiskConfig:
    risk_per_sleeve_pct: float = 0.0125   # 1.0% - 1.5%
    max_open_risk_pct: float = 0.045      # <= 4.5% portfolio open-risk cap
    dd_tier1: float = -0.10               # > -10%: 1.00x
    dd_tier2: float = -0.16               # -16% < dd <= -10%: 0.75x
    dd_halt: float = -0.25                # <= -25%: Halt (Isolated -25%)
    daily_loss_stop_pct: float = -0.045   # -4.5% realized daily stop
    min_lot_hard_cap_pct: float = 0.035   # reject if broker min_lot risks > 3.5% equity
    max_pos_per_sleeve: int = 1


def load_symbol_specs(manifest_path: Path = MANIFEST_PATH) -> Dict[str, SymbolSpec]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    specs: Dict[str, SymbolSpec] = {}
    default_slip = {
        "GOLD": 2.0,
        "EURUSD": 2.0,
        "GBPUSD": 2.0,
        "USDJPY": 2.0,
        "US100Cash": 10.0,
        "US500Cash": 3.0,
        "OILCash": 1.0,
    }
    for sym, info in raw["symbols"].items():
        # Conservative nonzero fallback spread if historical bar spread == 0 (e.g. OILCash)
        h1_med = float(info["timeframes"]["H1"].get("median_spread_pts", 0.0) or 0.0)
        h4_med = float(info["timeframes"]["H4"].get("median_spread_pts", 0.0) or 0.0)
        fb_spr = max(h1_med, h4_med)
        if fb_spr <= 0.0:
            fb_spr = 4.0 if sym == "OILCash" else 20.0
        # MT5 swap_rollover3days: 0=Sun..3=Wed..5=Fri -> Python weekday (Mon=0..Sun=6)
        roll_mt5 = int(info.get("swap_rollover3days", 3))
        triple_wd = (roll_mt5 - 1) % 7
        specs[sym] = SymbolSpec(
            symbol=sym,
            digits=int(info["digits"]),
            point=float(info["point"]),
            contract_size=float(info["contract_size"]),
            tick_size=float(info["tick_size"]),
            tick_value=float(info["tick_value"]),
            volume_min=float(info["volume_min"]),
            volume_max=float(info["volume_max"]),
            volume_step=float(info["volume_step"]),
            swap_mode=int(info["swap_mode"]),
            swap_long=float(info["swap_long"]),
            swap_short=min(0.0, float(info["swap_short"])),  # conservative <= 0
            triple_swap_weekday=triple_wd,
            fallback_spread_pts=fb_spr,
            slip_pts=default_slip.get(sym, 2.0),
        )
    return specs


# ---------------------------------------------------------------------------
# Strictly Causal Multi-Asset Data Loader & Math Layer
# ---------------------------------------------------------------------------

def _read_csv_gz(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    return df


def build_split_masks(times: pd.Series) -> Dict[str, np.ndarray]:
    t = pd.to_datetime(times)
    d_start = pd.Timestamp(DESIGN_START)
    tr_end = pd.Timestamp(TRAIN_END)
    v_start = pd.Timestamp(VAL_START)
    v_end = pd.Timestamp(VAL_END)
    h_start = pd.Timestamp(HOLDOUT_START)
    h_end = pd.Timestamp(HOLDOUT_END)
    e1 = (t >= pd.Timestamp(EMBARGO_1_START)) & (t <= pd.Timestamp(EMBARGO_1_END))
    e2 = (t >= pd.Timestamp(EMBARGO_2_START)) & (t <= pd.Timestamp(EMBARGO_2_END))

    train_m = ((t >= d_start) & (t <= tr_end)).to_numpy(dtype=bool)
    val_m = ((t >= v_start) & (t <= v_end)).to_numpy(dtype=bool)
    hold_m = ((t >= h_start) & (t <= h_end)).to_numpy(dtype=bool)
    full_m = ((t >= d_start) & (t <= h_end) & (~(e1 | e2))).to_numpy(dtype=bool)
    return {"train": train_m, "val": val_m, "holdout": hold_m, "full": full_m}


def load_multi_asset_dataset(
    symbol: str,
    tf: str,
    split: str = "val",
    holdout_unlocked: bool = False,
    include_htf: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load real XM symbol H1/H4 bars with Blind Vault temporal guard and causal HTF context."""
    tf_u = tf.upper()
    sp = split.lower()
    if tf_u not in ("H1", "H4"):
        raise ValueError(f"Unsupported tf={tf!r}; expected H1 or H4")
    if sp not in ("train", "val", "holdout", "full"):
        raise ValueError(f"Unsupported split={split!r}")
    if sp in ("holdout", "full") and not holdout_unlocked:
        raise PermissionError(
            f"Access to split={split!r} for {symbol} {tf_u} blocked while holdout_unlocked=False."
        )

    ltf = _read_csv_gz(MULTI_ASSET_DIR / f"{symbol}_{tf_u}.csv.gz")
    if not holdout_unlocked:
        cutoff = pd.Timestamp(TRAIN_END) if sp == "train" else pd.Timestamp(VAL_END)
        ltf = ltf[ltf["time"] <= cutoff].reset_index(drop=True)
    else:
        cutoff = pd.Timestamp(HOLDOUT_END)
        ltf = ltf[ltf["time"] <= cutoff].reset_index(drop=True)

    if not holdout_unlocked:
        assert (ltf["time"] <= pd.Timestamp(VAL_END)).all(), f"Holdout leak detected in {symbol}!"

    if include_htf:
        d1 = _read_csv_gz(MULTI_ASSET_DIR / f"{symbol}_D1.csv.gz")
        if not holdout_unlocked:
            d1_cut = pd.Timestamp(TRAIN_END) if sp == "train" else pd.Timestamp(VAL_END)
            d1 = d1[d1["time"] <= d1_cut].reset_index(drop=True)
        else:
            d1 = d1[d1["time"] <= pd.Timestamp(HOLDOUT_END)].reset_index(drop=True)

        if tf_u == "H1":
            h4 = _read_csv_gz(MULTI_ASSET_DIR / f"{symbol}_H4.csv.gz")
            if not holdout_unlocked:
                h4 = h4[h4["time"] <= (pd.Timestamp(TRAIN_END) if sp == "train" else pd.Timestamp(VAL_END))].reset_index(drop=True)
            else:
                h4 = h4[h4["time"] <= pd.Timestamp(HOLDOUT_END)].reset_index(drop=True)
            ltf = merge_htf_causal(ltf, h4, ltf_tf="H1", htf_tf="H4", prefix="h4")

        ltf = merge_htf_causal(ltf, d1, ltf_tf=tf_u, htf_tf="D1", prefix="d1")

    masks = build_split_masks(ltf["time"])
    return ltf, masks[sp]


def _wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    zero_loss = loss == 0.0
    return rsi.where(~zero_loss, np.where(gain == 0.0, 50.0, 100.0))


def compute_multi_asset_math_layer(
    df: pd.DataFrame,
    spec: SymbolSpec,
) -> pd.DataFrame:
    """Strictly causal scale-free math layer with exact per-symbol spread/point scaling."""
    out = compute_quant_math_layer(df).reset_index(drop=True)
    work = df.reset_index(drop=True)
    c = work["close"].astype(float)
    atr = out["atr"].astype(float).replace(0.0, np.nan)

    # Fix spread_atr using exact symbol point + nonzero spread fallback
    raw_spr = work["spread"].astype(float) if "spread" in work else pd.Series(spec.fallback_spread_pts, index=work.index)
    eff_spr = raw_spr.where(raw_spr > 0.0, spec.fallback_spread_pts)
    out["eff_spread_pts"] = eff_spr
    out["spread_atr"] = (eff_spr * spec.point) / atr

    # Causal Bollinger(20, 2.0) z-score & Wilder RSI(14) & EMA20 distance
    sma20 = c.rolling(20, min_periods=20).mean()
    std20 = c.rolling(20, min_periods=20).std(ddof=0).replace(0.0, np.nan)
    out["sma20"] = sma20
    out["bb_z_20"] = (c - sma20) / std20
    out["rsi_14"] = _wilder_rsi(c, 14)
    out["ema20_dist_atr"] = (c - out["ema20"]) / atr
    out.index = df.index
    return out


# ---------------------------------------------------------------------------
# Strictly Causal Multi-Asset Sniper Signal Generators
# ---------------------------------------------------------------------------

def _session_allowed_ma(hour: int, mode: str) -> bool:
    if mode == "london_ny":
        return 8 <= hour < 20
    if mode == "tokyo_london_ny":
        return (2 <= hour < 6) or (8 <= hour < 20)
    if mode == "us_cash":
        return 15 <= hour < 22
    if mode == "no_rollover":
        return 2 <= hour < 22
    return True


def _atr_sl_ok(sl_dist: float, atr_val: float, min_sl_atr: float, max_sl_atr: float) -> bool:
    if not np.isfinite(sl_dist) or not np.isfinite(atr_val) or atr_val <= 0:
        return False
    return (min_sl_atr * atr_val) <= sl_dist <= (max_sl_atr * atr_val)


def generate_h1h4_sweep_of_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    of_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Archetype 1: H1/H4 Liquidity Sweep + Displacement / Order-Flow Delta confirmation."""
    n = len(df)
    sig = empty_signal_frame(n)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    d1_dir = math_df["d1_ema50_dir"].to_numpy(dtype=np.float64) if "d1_ema50_dir" in math_df else np.zeros(n)
    h4_dir = math_df["h4_ema50_dir"].to_numpy(dtype=np.float64) if "h4_ema50_dir" in math_df else np.zeros(n)

    clv = of_df["clv"].to_numpy(dtype=np.float64)
    delta_z = of_df["delta_z"].to_numpy(dtype=np.float64)
    vol_z = of_df["tick_vol_z"].to_numpy(dtype=np.float64)
    w_lo = of_df["wick_low_ratio"].to_numpy(dtype=np.float64)
    w_hi = of_df["wick_high_ratio"].to_numpy(dtype=np.float64)

    lr = int(cfg.get("swing_lr", 3))
    swings = detect_causal_swings(h, l, left=lr, right=lr)
    liq = compute_causal_liquidity_levels(df["time"], h, l, asian_start_hr=1, asian_end_hr=8)

    sweep_min_atr = float(cfg.get("sweep_min_atr", 0.08))
    clv_min = float(cfg.get("clv_min", 0.25))
    delta_z_min = float(cfg.get("delta_z_min", 0.20))
    vol_z_min = float(cfg.get("vol_z_min", 0.20))
    wick_min = float(cfg.get("wick_min", 0.28))
    align_d1 = bool(cfg.get("align_d1", False))
    align_h4 = bool(cfg.get("align_h4", False))
    session_mode = str(cfg.get("session_mode", "london_ny"))
    rr = float(cfg.get("rr", 2.5))
    sl_buf_atr = float(cfg.get("sl_buf_atr", 0.20))
    min_sl_atr = float(cfg.get("min_sl_atr", 0.65))
    max_sl_atr = float(cfg.get("max_sl_atr", 2.40))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.25))
    be_r = float(cfg.get("be_r", 1.5))
    trail_r = float(cfg.get("trail_start_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 48))
    tag_prefix = str(cfg.get("tag", "MA_SWEEP_OF"))

    used_sh = np.nan
    used_sl = np.nan
    t_dt = pd.to_datetime(df["time"])
    sdays = (t_dt - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    prev_day = None
    day_used_pdl = False
    day_used_pdh = False
    day_used_al = False
    day_used_ah = False

    warmup = max(100, lr * 2 + 10)
    for t in range(warmup, n):
        d = sdays[t]
        if prev_day is None or d != prev_day:
            prev_day = d
            day_used_pdl = False
            day_used_pdh = False
            day_used_al = False
            day_used_ah = False

        a = atr[t]
        if not np.isfinite(a) or a <= 0 or spr_atr[t] > max_spr_atr:
            continue
        if not _session_allowed_ma(int(hours[t]), session_mode):
            continue

        buf = sweep_min_atr * a

        # Bullish liquidity sweep + reclaim + Order-Flow Delta
        bull_pool = ""
        if np.isfinite(liq["pdl"][t]) and not day_used_pdl:
            lvl = liq["pdl"][t]
            if l[t] <= lvl - buf and c[t] > lvl:
                bull_pool = "PDL"
                day_used_pdl = True
        if not bull_pool and liq["asian_ready"][t] and not day_used_al:
            lvl = liq["asian_lo"][t]
            if l[t] <= lvl - buf and c[t] > lvl:
                bull_pool = "ASIAN_L"
                day_used_al = True
        if not bull_pool and np.isfinite(swings["last_sl"][t]):
            lvl = swings["last_sl"][t]
            if lvl != used_sl and l[t] <= lvl - buf and c[t] > lvl:
                bull_pool = "SWING_SSL"
                used_sl = lvl

        if bull_pool:
            of_ok = (
                clv[t] >= clv_min
                and w_lo[t] >= wick_min
                and (
                    (np.isfinite(delta_z[t]) and delta_z[t] >= delta_z_min)
                    or (np.isfinite(vol_z[t]) and vol_z[t] >= vol_z_min)
                )
            )
            d1_ok = (not align_d1) or (d1_dir[t] >= 0)
            h4_ok = (not align_h4) or (h4_dir[t] >= 0)
            if of_ok and d1_ok and h4_ok:
                sl_px = l[t] - sl_buf_atr * a
                sl_dist = c[t] - sl_px
                if _atr_sl_ok(sl_dist, a, min_sl_atr, max_sl_atr):
                    sig.at[t, "sig_dir"] = 1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] + rr * sl_dist
                    sig.at[t, "risk_tier"] = 2
                    sig.at[t, "setup_tag"] = f"{tag_prefix}_{bull_pool}"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold
                    continue

        # Bearish liquidity sweep + reclaim + Order-Flow Delta
        bear_pool = ""
        if np.isfinite(liq["pdh"][t]) and not day_used_pdh:
            lvl = liq["pdh"][t]
            if h[t] >= lvl + buf and c[t] < lvl:
                bear_pool = "PDH"
                day_used_pdh = True
        if not bear_pool and liq["asian_ready"][t] and not day_used_ah:
            lvl = liq["asian_hi"][t]
            if h[t] >= lvl + buf and c[t] < lvl:
                bear_pool = "ASIAN_H"
                day_used_ah = True
        if not bear_pool and np.isfinite(swings["last_sh"][t]):
            lvl = swings["last_sh"][t]
            if lvl != used_sh and h[t] >= lvl + buf and c[t] < lvl:
                bear_pool = "SWING_BSL"
                used_sh = lvl

        if bear_pool:
            of_ok = (
                clv[t] <= -clv_min
                and w_hi[t] >= wick_min
                and (
                    (np.isfinite(delta_z[t]) and delta_z[t] <= -delta_z_min)
                    or (np.isfinite(vol_z[t]) and vol_z[t] >= vol_z_min)
                )
            )
            d1_ok = (not align_d1) or (d1_dir[t] <= 0)
            h4_ok = (not align_h4) or (h4_dir[t] <= 0)
            if of_ok and d1_ok and h4_ok:
                sl_px = h[t] + sl_buf_atr * a
                sl_dist = sl_px - c[t]
                if _atr_sl_ok(sl_dist, a, min_sl_atr, max_sl_atr):
                    sig.at[t, "sig_dir"] = -1
                    sig.at[t, "entry_mode"] = "market"
                    sig.at[t, "entry_price"] = c[t]
                    sig.at[t, "ttl_bars"] = 1
                    sig.at[t, "sl_price"] = sl_px
                    sig.at[t, "tp_price"] = c[t] - rr * sl_dist
                    sig.at[t, "risk_tier"] = 2
                    sig.at[t, "setup_tag"] = f"{tag_prefix}_{bear_pool}"
                    sig.at[t, "be_r"] = be_r
                    sig.at[t, "trail_start_r"] = trail_r
                    sig.at[t, "max_hold_bars"] = max_hold

    return sig


def generate_d1_structural_pb_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    of_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Archetype 2: Structural Pullback aligned with closed-bar D1 EMA50 + Order-Flow turn."""
    n = len(df)
    sig = empty_signal_frame(n)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    ema20 = math_df["ema20"].to_numpy(dtype=np.float64)
    ema50 = math_df["ema50"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)
    hours = math_df["hour"].to_numpy(dtype=np.int32)
    d1_dir = math_df["d1_ema50_dir"].to_numpy(dtype=np.float64) if "d1_ema50_dir" in math_df else np.zeros(n)
    d1_spr = math_df["d1_ema_spread_atr"].to_numpy(dtype=np.float64) if "d1_ema_spread_atr" in math_df else np.zeros(n)
    h4_dir = math_df["h4_ema50_dir"].to_numpy(dtype=np.float64) if "h4_ema50_dir" in math_df else np.zeros(n)

    clv = of_df["clv"].to_numpy(dtype=np.float64)
    body_atr = of_df["body_atr"].to_numpy(dtype=np.float64)
    delta_z = of_df["delta_z"].to_numpy(dtype=np.float64)
    vol_z = of_df["tick_vol_z"].to_numpy(dtype=np.float64)

    d1_spread_min = float(cfg.get("d1_spread_min", 0.25))
    align_h4 = bool(cfg.get("align_h4", False))
    pb_tol_atr = float(cfg.get("pb_tol_atr", 0.30))
    clv_min = float(cfg.get("clv_min", 0.25))
    body_min = float(cfg.get("body_atr_min", 0.35))
    delta_z_min = float(cfg.get("delta_z_min", 0.25))
    session_mode = str(cfg.get("session_mode", "london_ny"))
    rr = float(cfg.get("rr", 2.8))
    sl_buf_atr = float(cfg.get("sl_buf_atr", 0.25))
    min_sl_atr = float(cfg.get("min_sl_atr", 0.70))
    max_sl_atr = float(cfg.get("max_sl_atr", 2.50))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.25))
    be_r = float(cfg.get("be_r", 1.5))
    trail_r = float(cfg.get("trail_start_r", 2.2))
    max_hold = int(cfg.get("max_hold_bars", 72))
    cooldown_bars = int(cfg.get("cooldown_bars", 6))
    long_only = bool(cfg.get("long_only", False))
    tag_prefix = str(cfg.get("tag", "MA_D1_PB"))

    last_sig_t = -999
    warmup = 100
    for t in range(warmup, n):
        if t - last_sig_t < cooldown_bars:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0 or not np.isfinite(ema20[t]) or not np.isfinite(ema50[t]):
            continue
        if spr_atr[t] > max_spr_atr or not _session_allowed_ma(int(hours[t]), session_mode):
            continue

        # Require D1 EMA50 directional alignment + EMA20/EMA50 separation
        if (
            d1_dir[t] > 0
            and ((not align_h4) or h4_dir[t] > 0)
            and np.isfinite(d1_spr[t]) and d1_spr[t] >= d1_spread_min
            and c[t] > ema50[t]
            and min(l[t], l[t - 1]) <= ema20[t] + pb_tol_atr * a
            and c[t] > ema20[t]
            and (c[t] - ema20[t]) <= 1.4 * a
            and c[t] > o[t]
            and clv[t] >= clv_min
            and body_atr[t] >= body_min
            and ((np.isfinite(delta_z[t]) and delta_z[t] >= delta_z_min) or (np.isfinite(vol_z[t]) and vol_z[t] >= 0.2))
        ):
            sl_px = min(l[t], l[t - 1]) - sl_buf_atr * a
            sl_dist = c[t] - sl_px
            if _atr_sl_ok(sl_dist, a, min_sl_atr, max_sl_atr):
                sig.at[t, "sig_dir"] = 1
                sig.at[t, "entry_mode"] = "market"
                sig.at[t, "entry_price"] = c[t]
                sig.at[t, "ttl_bars"] = 1
                sig.at[t, "sl_price"] = sl_px
                sig.at[t, "tp_price"] = c[t] + rr * sl_dist
                sig.at[t, "risk_tier"] = 2
                sig.at[t, "setup_tag"] = f"{tag_prefix}_L"
                sig.at[t, "be_r"] = be_r
                sig.at[t, "trail_start_r"] = trail_r
                sig.at[t, "max_hold_bars"] = max_hold
                last_sig_t = t

        elif (
            not long_only
            and d1_dir[t] < 0
            and ((not align_h4) or h4_dir[t] < 0)
            and np.isfinite(d1_spr[t]) and d1_spr[t] <= -d1_spread_min
            and c[t] < ema50[t]
            and max(h[t], h[t - 1]) >= ema20[t] - pb_tol_atr * a
            and c[t] < ema20[t]
            and (ema20[t] - c[t]) <= 1.4 * a
            and c[t] < o[t]
            and clv[t] <= -clv_min
            and body_atr[t] >= body_min
            and ((np.isfinite(delta_z[t]) and delta_z[t] <= -delta_z_min) or (np.isfinite(vol_z[t]) and vol_z[t] >= 0.2))
        ):
            sl_px = max(h[t], h[t - 1]) + sl_buf_atr * a
            sl_dist = sl_px - c[t]
            if _atr_sl_ok(sl_dist, a, min_sl_atr, max_sl_atr):
                sig.at[t, "sig_dir"] = -1
                sig.at[t, "entry_mode"] = "market"
                sig.at[t, "entry_price"] = c[t]
                sig.at[t, "ttl_bars"] = 1
                sig.at[t, "sl_price"] = sl_px
                sig.at[t, "tp_price"] = c[t] - rr * sl_dist
                sig.at[t, "risk_tier"] = 2
                sig.at[t, "setup_tag"] = f"{tag_prefix}_S"
                sig.at[t, "be_r"] = be_r
                sig.at[t, "trail_start_r"] = trail_r
                sig.at[t, "max_hold_bars"] = max_hold
                last_sig_t = t

    return sig


def generate_h4_mr_of_signals(
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    of_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Archetype 3: H4 VWAP/Bollinger + Order-Flow Mean-Reversion gated by Variance Ratio."""
    n = len(df)
    sig = empty_signal_frame(n)

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    bb_z = math_df["bb_z_20"].to_numpy(dtype=np.float64)
    vwap_z = math_df["vwap_z_40"].to_numpy(dtype=np.float64)
    rsi = math_df["rsi_14"].to_numpy(dtype=np.float64)
    vr = math_df["vr4_128"].to_numpy(dtype=np.float64)
    sma20 = math_df["sma20"].to_numpy(dtype=np.float64)
    spr_atr = math_df["spread_atr"].to_numpy(dtype=np.float64)

    clv = of_df["clv"].to_numpy(dtype=np.float64)
    w_lo = of_df["wick_low_ratio"].to_numpy(dtype=np.float64)
    w_hi = of_df["wick_high_ratio"].to_numpy(dtype=np.float64)

    bb_z_min = float(cfg.get("bb_z_min", 1.85))
    vwap_z_min = float(cfg.get("vwap_z_min", 1.50))
    rsi_os = float(cfg.get("rsi_os", 34.0))
    rsi_ob = float(cfg.get("rsi_ob", 66.0))
    vr_max = float(cfg.get("vr_max", 1.15))
    clv_turn = float(cfg.get("clv_turn", -0.05))
    wick_min = float(cfg.get("wick_min", 0.22))
    sl_atr_mult = float(cfg.get("sl_atr_mult", 1.8))
    rr = float(cfg.get("rr", 1.8))
    use_sma_tp = bool(cfg.get("use_sma_tp", True))
    max_spr_atr = float(cfg.get("max_spread_atr", 0.20))
    be_r = float(cfg.get("be_r", np.nan))
    max_hold = int(cfg.get("max_hold_bars", 36))
    cooldown_bars = int(cfg.get("cooldown_bars", 4))
    tag_prefix = str(cfg.get("tag", "MA_H4_MR"))

    last_sig_t = -999
    warmup = 135
    for t in range(warmup, n):
        if t - last_sig_t < cooldown_bars:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0 or spr_atr[t] > max_spr_atr:
            continue
        if np.isfinite(vr[t]) and vr[t] > vr_max:
            continue
        if not (np.isfinite(bb_z[t]) and np.isfinite(vwap_z[t]) and np.isfinite(rsi[t])):
            continue

        # Long oversold + Order-Flow exhaustion turn
        if (
            bb_z[t] <= -bb_z_min
            and vwap_z[t] <= -vwap_z_min
            and rsi[t] <= rsi_os
            and (clv[t] >= clv_turn or w_lo[t] >= wick_min)
        ):
            sl_dist = sl_atr_mult * a
            sl_px = c[t] - sl_dist
            tp_px = sma20[t] if (use_sma_tp and np.isfinite(sma20[t]) and (sma20[t] - c[t]) >= 1.2 * sl_dist) else (c[t] + rr * sl_dist)
            sig.at[t, "sig_dir"] = 1
            sig.at[t, "entry_mode"] = "market"
            sig.at[t, "entry_price"] = c[t]
            sig.at[t, "ttl_bars"] = 1
            sig.at[t, "sl_price"] = sl_px
            sig.at[t, "tp_price"] = tp_px
            sig.at[t, "risk_tier"] = 2
            sig.at[t, "setup_tag"] = f"{tag_prefix}_L"
            sig.at[t, "be_r"] = be_r
            sig.at[t, "trail_start_r"] = np.nan
            sig.at[t, "max_hold_bars"] = max_hold
            last_sig_t = t

        elif (
            bb_z[t] >= bb_z_min
            and vwap_z[t] >= vwap_z_min
            and rsi[t] >= rsi_ob
            and (clv[t] <= -clv_turn or w_hi[t] >= wick_min)
        ):
            sl_dist = sl_atr_mult * a
            sl_px = c[t] + sl_dist
            tp_px = sma20[t] if (use_sma_tp and np.isfinite(sma20[t]) and (c[t] - sma20[t]) >= 1.2 * sl_dist) else (c[t] - rr * sl_dist)
            sig.at[t, "sig_dir"] = -1
            sig.at[t, "entry_mode"] = "market"
            sig.at[t, "entry_price"] = c[t]
            sig.at[t, "ttl_bars"] = 1
            sig.at[t, "sl_price"] = sl_px
            sig.at[t, "tp_price"] = tp_px
            sig.at[t, "risk_tier"] = 2
            sig.at[t, "setup_tag"] = f"{tag_prefix}_S"
            sig.at[t, "be_r"] = be_r
            sig.at[t, "trail_start_r"] = np.nan
            sig.at[t, "max_hold_bars"] = max_hold
            last_sig_t = t

    return sig


# ---------------------------------------------------------------------------
# C3_DUAL_ASSET Reference Signal Generators (for Correlation Comparison ONLY)
# ---------------------------------------------------------------------------

def generate_c3_gold_h1_signals(df: pd.DataFrame, math_df: pd.DataFrame) -> pd.DataFrame:
    """Exact causal GOLD H1 Stateful Donchian (100/50) + D1 EMA50 matching core/strategy_v4."""
    n = len(df)
    sig = empty_signal_frame(n)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    d1_dir = math_df["d1_ema50_dir"].to_numpy(dtype=np.float64) if "d1_ema50_dir" in math_df else np.zeros(n)

    hhe = h.rolling(100, min_periods=100).max().shift(1).to_numpy()
    lle = l.rolling(100, min_periods=100).min().shift(1).to_numpy()
    hhx = h.rolling(50, min_periods=50).max().shift(1).to_numpy()
    llx = l.rolling(50, min_periods=50).min().shift(1).to_numpy()

    state = 0
    prev_entry_sig = 0
    for t in range(n):
        if not np.isfinite(hhe[t]) or not np.isfinite(atr[t]) or atr[t] <= 0:
            continue
        if state == 0:
            if c[t] > hhe[t]:
                state = 1
            elif c[t] < lle[t]:
                state = -1
        elif state == 1:
            if c[t] < lle[t]:
                state = -1
            elif c[t] < llx[t]:
                state = 0
        elif state == -1:
            if c[t] > hhe[t]:
                state = 1
            elif c[t] > hhx[t]:
                state = 0

        entry_sig = state if (state != 0 and state == int(d1_dir[t])) else 0
        if entry_sig != 0 and entry_sig != prev_entry_sig:
            sl_dist = 2.5 * atr[t]
            sig.at[t, "sig_dir"] = entry_sig
            sig.at[t, "entry_mode"] = "market"
            sig.at[t, "entry_price"] = c[t]
            sig.at[t, "ttl_bars"] = 1
            sig.at[t, "sl_price"] = c[t] - entry_sig * sl_dist
            sig.at[t, "tp_price"] = c[t] + entry_sig * 12.0 * sl_dist  # Chandelier trail drives exit
            sig.at[t, "risk_tier"] = 2
            sig.at[t, "setup_tag"] = "C3_GOLD_H1"
            sig.at[t, "be_r"] = 1.5
            sig.at[t, "trail_start_r"] = 2.5
            sig.at[t, "max_hold_bars"] = 0
        prev_entry_sig = entry_sig
    return sig


def generate_c3_gbpusd_h4_signals(df: pd.DataFrame, math_df: pd.DataFrame) -> pd.DataFrame:
    """Exact causal GBPUSD H4 BB(20,2.0)+RSI(14)<30/>70 matching core/strategy_v4."""
    n = len(df)
    sig = empty_signal_frame(n)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = math_df["atr"].to_numpy(dtype=np.float64)
    bb_z = math_df["bb_z_20"].to_numpy(dtype=np.float64)
    rsi = math_df["rsi_14"].to_numpy(dtype=np.float64)
    sma20 = math_df["sma20"].to_numpy(dtype=np.float64)

    for t in range(30, n):
        if not (np.isfinite(atr[t]) and atr[t] > 0 and np.isfinite(bb_z[t]) and np.isfinite(rsi[t]) and np.isfinite(sma20[t])):
            continue
        if bb_z[t] < -2.0 and rsi[t] < 30.0 and sma20[t] > c[t]:
            sig.at[t, "sig_dir"] = 1
            sig.at[t, "entry_mode"] = "market"
            sig.at[t, "entry_price"] = c[t]
            sig.at[t, "ttl_bars"] = 1
            sig.at[t, "sl_price"] = c[t] - 2.0 * atr[t]
            sig.at[t, "tp_price"] = sma20[t]
            sig.at[t, "risk_tier"] = 2
            sig.at[t, "setup_tag"] = "C3_GBPUSD_H4"
            sig.at[t, "be_r"] = np.nan
            sig.at[t, "trail_start_r"] = np.nan
            sig.at[t, "max_hold_bars"] = 0
        elif bb_z[t] > 2.0 and rsi[t] > 70.0 and sma20[t] < c[t]:
            sig.at[t, "sig_dir"] = -1
            sig.at[t, "entry_mode"] = "market"
            sig.at[t, "entry_price"] = c[t]
            sig.at[t, "ttl_bars"] = 1
            sig.at[t, "sl_price"] = c[t] + 2.0 * atr[t]
            sig.at[t, "tp_price"] = sma20[t]
            sig.at[t, "risk_tier"] = 2
            sig.at[t, "setup_tag"] = "C3_GBPUSD_H4"
            sig.at[t, "be_r"] = np.nan
            sig.at[t, "trail_start_r"] = np.nan
            sig.at[t, "max_hold_bars"] = 0
    return sig


# ---------------------------------------------------------------------------
# Synchronized Multi-Asset Event-Driven Portfolio Simulator
# ---------------------------------------------------------------------------

@dataclass
class SleeveStream:
    sleeve_id: str
    symbol: str
    tf: str
    spec: SymbolSpec
    df: pd.DataFrame
    signals: pd.DataFrame
    eval_mask: np.ndarray
    risk_pct_override: Optional[float] = None


@dataclass
class _MAPending:
    sleeve_id: str
    direction: int
    entry_mode: str
    limit_price: float
    sl_price: float
    tp_price: float
    be_r: float
    trail_start_r: float
    max_hold_bars: int
    expires_bar: int
    setup_tag: str


@dataclass
class _MAOpenPos:
    sleeve_id: str
    symbol: str
    spec: SymbolSpec
    direction: int
    entry_mode: str
    entry_bar: int
    entry_price: float
    sl_price: float
    initial_sl: float
    tp_price: float
    lot: float
    risk_cash: float
    setup_tag: str
    be_r: float
    trail_start_r: float
    max_hold_bars: int
    best_price: float
    be_moved: bool = False
    swap_accum: float = 0.0
    last_close: float = 0.0
    last_spr_px: float = 0.0


def _floor_lot(raw_lot: float, lot_step: float) -> float:
    if raw_lot <= 0 or lot_step <= 0:
        return 0.0
    steps = math.floor(round(raw_lot / lot_step, 8))
    return round(steps * lot_step, 6)


def _size_multi_asset_position(
    equity: float,
    target_risk_pct: float,
    sl_dist: float,
    spec: SymbolSpec,
    remaining_open_risk_pct: float,
    min_lot_hard_cap_pct: float,
) -> Tuple[float, float]:
    if equity <= 0 or target_risk_pct <= 0 or sl_dist <= 0 or remaining_open_risk_pct <= 0:
        return 0.0, 0.0
    usd_per_unit = spec.usd_per_unit_per_lot
    eff_pct = min(target_risk_pct, remaining_open_risk_pct)
    raw_lot = (equity * eff_pct) / (sl_dist * usd_per_unit)
    lot = min(spec.volume_max, _floor_lot(raw_lot, spec.volume_step))

    if lot < spec.volume_min:
        min_risk_pct = (spec.volume_min * sl_dist * usd_per_unit) / equity
        if min_risk_pct <= min(min_lot_hard_cap_pct, remaining_open_risk_pct + 1e-9):
            return spec.volume_min, min_risk_pct
        return 0.0, 0.0

    actual_risk_pct = (lot * sl_dist * usd_per_unit) / equity
    return lot, actual_risk_pct


def _compute_dd_mult(dd: float, rcfg: PortfolioRiskConfig) -> float:
    if dd <= rcfg.dd_halt:
        return 0.0
    if dd <= rcfg.dd_tier2:
        return 0.50
    if dd <= rcfg.dd_tier1:
        return 0.75
    return 1.00


def _swap_usd_per_lot_night(spec: SymbolSpec, direction: int, price: float) -> float:
    raw = spec.swap_long if direction == 1 else min(0.0, spec.swap_short)
    if spec.swap_mode == 1:
        return raw * spec.tick_value
    if spec.swap_mode == 3:
        return (raw / 100.0) * (spec.contract_size * price) / 360.0
    return 0.0


def run_multi_asset_portfolio(
    streams: List[SleeveStream],
    cost: MultiAssetCostProfile = MULTI_COST_PROFILES["STD_XM"],
    rcfg: PortfolioRiskConfig = PortfolioRiskConfig(),
    start_equity: float = 1000.0,
    n_trials_dsr: int = N_COMBINED_DSR,
    trail_atr_mult: float = 2.0,
) -> Dict[str, Any]:
    """Chronological two-phase (BAR_OPEN -> BAR_CLOSE) multi-asset portfolio simulator."""
    if not streams:
        return {"error": "empty_streams", "trades": 0}

    # Pre-extract numpy arrays per stream for fast execution
    s_data: List[Dict[str, Any]] = []
    events: List[Tuple[pd.Timestamp, int, int, int]] = []  # (time, phase:0=open/1=close, s_idx, bar_i)

    min_eval_t: Optional[pd.Timestamp] = None
    max_eval_t: Optional[pd.Timestamp] = None

    for s_idx, strm in enumerate(streams):
        df = strm.df
        mask = strm.eval_mask
        idx_arr = np.where(mask)[0]
        if len(idx_arr) == 0:
            continue
        start_i, end_i = int(idx_arr[0]), int(idx_arr[-1])
        times = pd.to_datetime(df["time"])
        tf_delta = pd.Timedelta(hours=1 if strm.tf.upper() == "H1" else 4)

        t0_eval = times.iloc[start_i]
        t1_eval = times.iloc[end_i]
        min_eval_t = t0_eval if min_eval_t is None or t0_eval < min_eval_t else min_eval_t
        max_eval_t = t1_eval if max_eval_t is None or t1_eval > max_eval_t else max_eval_t

        spr_raw = df["spread"].to_numpy(dtype=np.float64) if "spread" in df else np.zeros(len(df))
        spr_pts = np.where(spr_raw > 0.0, spr_raw, strm.spec.fallback_spread_pts)
        sdays = (times - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
        weekdays = (times - pd.Timedelta(hours=1)).dt.weekday.to_numpy(dtype=np.int32)

        sig = strm.signals
        tr_col = pd.concat(
            [
                df["high"].astype(float) - df["low"].astype(float),
                (df["high"].astype(float) - df["close"].astype(float).shift()).abs(),
                (df["low"].astype(float) - df["close"].astype(float).shift()).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr_arr = tr_col.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().to_numpy(dtype=np.float64)

        s_data.append(
            {
                "strm": strm,
                "times": times,
                "o": df["open"].to_numpy(dtype=np.float64),
                "h": df["high"].to_numpy(dtype=np.float64),
                "l": df["low"].to_numpy(dtype=np.float64),
                "c": df["close"].to_numpy(dtype=np.float64),
                "atr": atr_arr,
                "spr_pts": spr_pts,
                "sdays": sdays,
                "weekdays": weekdays,
                "mask": mask,
                "sig_dir": sig["sig_dir"].to_numpy(dtype=np.int8),
                "sig_mode": sig["entry_mode"].to_numpy(),
                "sig_px": sig["entry_price"].to_numpy(dtype=np.float64),
                "sig_ttl": sig["ttl_bars"].to_numpy(dtype=np.int32),
                "sig_sl": sig["sl_price"].to_numpy(dtype=np.float64),
                "sig_tp": sig["tp_price"].to_numpy(dtype=np.float64),
                "sig_tag": sig["setup_tag"].to_numpy(),
                "sig_be": sig["be_r"].to_numpy(dtype=np.float64),
                "sig_tr": sig["trail_start_r"].to_numpy(dtype=np.float64),
                "sig_mh": sig["max_hold_bars"].to_numpy(dtype=np.int32),
                "prev_day": None,
                "prev_wd": -1,
                "end_i": end_i,
            }
        )
        sd_idx = len(s_data) - 1
        for i in range(start_i, end_i + 1):
            t_open = times.iloc[i]
            t_close = t_open + tf_delta
            # At timestamp T, bars closing at T (phase=0) must resolve & emit signals
            # BEFORE bars opening at T (phase=1) fill pending orders!
            events.append((t_open, 1, sd_idx, i))
            events.append((t_close, 0, sd_idx, i))

    if not events or min_eval_t is None or max_eval_t is None:
        return {"error": "empty_events", "trades": 0}

    events.sort(key=lambda x: (x[0], x[1], x[2]))

    equity = float(start_equity)
    peak_equity = equity
    halted = False
    cur_global_sday = None
    day_start_eq = equity
    day_realized_pnl = 0.0

    pending_by_sleeve: Dict[str, Optional[_MAPending]] = {d["strm"].sleeve_id: None for d in s_data}
    open_positions: List[_MAOpenPos] = []
    filled_this_bar: Dict[Tuple[int, int], List[_MAOpenPos]] = {}
    trades: List[Dict[str, Any]] = []
    daily_eq: Dict[pd.Timestamp, float] = {}
    daily_sleeve_pnl: Dict[pd.Timestamp, Dict[str, float]] = {}

    def _close_pos(pos: _MAOpenPos, sd_idx: int, exit_bar: int, exit_px: float, reason: str) -> None:
        nonlocal equity, peak_equity, halted, day_realized_pnl
        sd = s_data[sd_idx]
        spec = pos.spec
        if pos.direction == 1:
            gross = (exit_px - pos.entry_price) * pos.lot * spec.usd_per_unit_per_lot
        else:
            gross = (pos.entry_price - exit_px) * pos.lot * spec.usd_per_unit_per_lot
        pnl = gross + pos.swap_accum
        pnl_r = pnl / pos.risk_cash if pos.risk_cash > 0 else 0.0
        equity += pnl
        day_realized_pnl += pnl
        if equity > peak_equity:
            peak_equity = equity
        dd_now = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
        if dd_now <= rcfg.dd_halt:
            halted = True

        ex_day = pd.Timestamp(sd["sdays"][exit_bar])
        daily_sleeve_pnl.setdefault(ex_day, {})
        daily_sleeve_pnl[ex_day][pos.sleeve_id] = daily_sleeve_pnl[ex_day].get(pos.sleeve_id, 0.0) + pnl

        trades.append(
            {
                "sleeve_id": pos.sleeve_id,
                "symbol": pos.symbol,
                "entry_time": sd["times"].iloc[pos.entry_bar],
                "exit_time": sd["times"].iloc[exit_bar],
                "direction": "BUY" if pos.direction == 1 else "SELL",
                "lot": pos.lot,
                "entry_price": pos.entry_price,
                "exit_price": exit_px,
                "pnl": pnl,
                "r": pnl_r,
                "swap": pos.swap_accum,
                "hold_hours": (sd["times"].iloc[exit_bar] - sd["times"].iloc[pos.entry_bar]).total_seconds() / 3600.0,
                "exit_reason": reason,
                "setup_tag": pos.setup_tag,
                "equity_after": equity,
            }
        )

    for ev_time, phase, sd_idx, i in events:
        sd = s_data[sd_idx]
        strm: SleeveStream = sd["strm"]
        spec: SymbolSpec = strm.spec
        sid = strm.sleeve_id
        in_eval = bool(sd["mask"][i])
        cur_day = sd["sdays"][i]
        cur_wd = int(sd["weekdays"][i])
        spr_px = float(sd["spr_pts"][i]) * cost.spread_mult * spec.point
        slip_px = spec.slip_pts * cost.slip_mult * spec.point

        if phase == 1:
            # BAR_OPEN: Global daily loss reset & pending order fill
            g_day = pd.Timestamp((ev_time - pd.Timedelta(hours=1)).normalize())
            if cur_global_sday is None or g_day != cur_global_sday:
                cur_global_sday = g_day
                day_start_eq = equity
                day_realized_pnl = 0.0

            # Per-stream rollover swap
            if sd["prev_day"] is None or cur_day != sd["prev_day"]:
                if sd["prev_day"] is not None:
                    swap_mult = 3.0 if sd["prev_wd"] == spec.triple_swap_weekday else 1.0
                    for pos in open_positions:
                        if pos.sleeve_id == sid:
                            rate = _swap_usd_per_lot_night(spec, pos.direction, pos.last_close)
                            pos.swap_accum += rate * pos.lot * swap_mult
                sd["prev_day"] = cur_day
            sd["prev_wd"] = cur_wd

            if not in_eval:
                pending_by_sleeve[sid] = None
                for pos in list(open_positions):
                    if pos.sleeve_id == sid:
                        ex_px = (sd["c"][i] - slip_px) if pos.direction == 1 else (sd["c"][i] + spr_px + slip_px)
                        _close_pos(pos, sd_idx, i, ex_px, "SPLIT_END")
                        open_positions.remove(pos)
                continue

            # Check pending order fill
            pend = pending_by_sleeve[sid]
            filled_this_bar[(sd_idx, i)] = []
            if pend is not None:
                sleeve_open_cnt = sum(1 for p in open_positions if p.sleeve_id == sid)
                if i > pend.expires_bar or halted or sleeve_open_cnt >= rcfg.max_pos_per_sleeve:
                    pending_by_sleeve[sid] = None
                else:
                    dd_now = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
                    dd_mult = _compute_dd_mult(dd_now, rcfg)
                    daily_loss_hit = (day_realized_pnl / max(day_start_eq, 1e-9)) <= rcfg.daily_loss_stop_pct

                    if dd_mult > 0 and not daily_loss_hit:
                        fill_px: Optional[float] = None
                        o_i, h_i, l_i = sd["o"][i], sd["h"][i], sd["l"][i]
                        if pend.entry_mode == "market":
                            fill_px = (o_i + spr_px + slip_px) if pend.direction == 1 else (o_i - slip_px)
                        else:
                            lim = pend.limit_price
                            if pend.direction == 1 and (l_i + spr_px < lim):
                                fill_px = (o_i + spr_px + slip_px) if (o_i + spr_px <= lim) else (lim + slip_px)
                            elif pend.direction == -1 and (h_i > lim):
                                fill_px = (o_i - slip_px) if (o_i >= lim) else (lim - slip_px)

                        if fill_px is not None:
                            valid_fill = (
                                (pend.direction == 1 and fill_px > pend.sl_price)
                                or (pend.direction == -1 and fill_px < pend.sl_price)
                            )
                            base_r = strm.risk_pct_override if strm.risk_pct_override is not None else rcfg.risk_per_sleeve_pct
                            target_pct = base_r * dd_mult
                            open_risk_used = sum(p.risk_cash for p in open_positions) / max(equity, 1e-9)
                            rem_cap = max(0.0, rcfg.max_open_risk_pct - open_risk_used)

                            if valid_fill:
                                sl_dist = abs(fill_px - pend.sl_price)
                                lot, _ = _size_multi_asset_position(
                                    equity, target_pct, sl_dist, spec, rem_cap, rcfg.min_lot_hard_cap_pct
                                )
                                if lot > 0:
                                    pos = _MAOpenPos(
                                        sleeve_id=sid,
                                        symbol=strm.symbol,
                                        spec=spec,
                                        direction=pend.direction,
                                        entry_mode=pend.entry_mode,
                                        entry_bar=i,
                                        entry_price=fill_px,
                                        sl_price=pend.sl_price,
                                        initial_sl=pend.sl_price,
                                        tp_price=pend.tp_price,
                                        lot=lot,
                                        risk_cash=lot * sl_dist * spec.usd_per_unit_per_lot,
                                        setup_tag=pend.setup_tag,
                                        be_r=pend.be_r,
                                        trail_start_r=pend.trail_start_r,
                                        max_hold_bars=pend.max_hold_bars,
                                        best_price=fill_px,
                                        last_close=sd["o"][i],
                                        last_spr_px=spr_px,
                                    )
                                    open_positions.append(pos)
                                    filled_this_bar[(sd_idx, i)].append(pos)
                            pending_by_sleeve[sid] = None
                    if pending_by_sleeve[sid] is not None and pend.entry_mode == "market":
                        pending_by_sleeve[sid] = None

        else:
            # phase == 0: BAR_CLOSE (SL before TP, Time Exit, BE/Trail, MTM, New Causal Signal)
            if not in_eval:
                continue

            o_i, h_i, l_i, c_i = sd["o"][i], sd["h"][i], sd["l"][i], sd["c"][i]
            atr_i = sd["atr"][i]
            bar_filled = filled_this_bar.pop((sd_idx, i), [])

            for pos in [p for p in open_positions if p.sleeve_id == sid]:
                is_new_limit = (pos in bar_filled) and (pos.entry_mode == "limit")
                closed = False
                if pos.direction == 1:
                    if o_i <= pos.sl_price and pos.entry_bar < i:
                        _close_pos(pos, sd_idx, i, o_i - slip_px, "GAP_SL")
                        closed = True
                    elif l_i <= pos.sl_price:
                        _close_pos(pos, sd_idx, i, pos.sl_price - slip_px, "SL")
                        closed = True
                    elif (not is_new_limit) and h_i >= pos.tp_price:
                        _close_pos(pos, sd_idx, i, pos.tp_price - slip_px, "TP")
                        closed = True
                else:
                    if (o_i + spr_px) >= pos.sl_price and pos.entry_bar < i:
                        _close_pos(pos, sd_idx, i, o_i + spr_px + slip_px, "GAP_SL")
                        closed = True
                    elif (h_i + spr_px) >= pos.sl_price:
                        _close_pos(pos, sd_idx, i, pos.sl_price + slip_px, "SL")
                        closed = True
                    elif (not is_new_limit) and ((l_i + spr_px) <= pos.tp_price):
                        _close_pos(pos, sd_idx, i, pos.tp_price + slip_px, "TP")
                        closed = True

                if not closed and pos.max_hold_bars > 0 and (i - pos.entry_bar) >= pos.max_hold_bars:
                    ex_px = (c_i - slip_px) if pos.direction == 1 else (c_i + spr_px + slip_px)
                    _close_pos(pos, sd_idx, i, ex_px, "TIME_EXIT")
                    closed = True

                if closed:
                    open_positions.remove(pos)
                else:
                    pos.last_close = c_i
                    pos.last_spr_px = spr_px
                    risk_dist = abs(pos.entry_price - pos.initial_sl)
                    if risk_dist > 0:
                        if pos.direction == 1:
                            if c_i > pos.best_price:
                                pos.best_price = c_i
                            cur_r = (c_i - pos.entry_price) / risk_dist
                            best_r = (pos.best_price - pos.entry_price) / risk_dist
                            if np.isfinite(pos.be_r) and not pos.be_moved and cur_r >= pos.be_r:
                                new_sl = pos.entry_price + 0.05 * risk_dist
                                if new_sl > pos.sl_price and new_sl < c_i - 0.1 * risk_dist:
                                    pos.sl_price = new_sl
                                    pos.be_moved = True
                            if np.isfinite(pos.trail_start_r) and best_r >= pos.trail_start_r and np.isfinite(atr_i):
                                trail_sl = pos.best_price - trail_atr_mult * atr_i
                                if trail_sl > pos.sl_price and trail_sl < c_i:
                                    pos.sl_price = trail_sl
                        else:
                            ask_c = c_i + spr_px
                            if ask_c < pos.best_price:
                                pos.best_price = ask_c
                            cur_r = (pos.entry_price - ask_c) / risk_dist
                            best_r = (pos.entry_price - pos.best_price) / risk_dist
                            if np.isfinite(pos.be_r) and not pos.be_moved and cur_r >= pos.be_r:
                                new_sl = pos.entry_price - 0.05 * risk_dist
                                if new_sl < pos.sl_price and new_sl > ask_c + 0.1 * risk_dist:
                                    pos.sl_price = new_sl
                                    pos.be_moved = True
                            if np.isfinite(pos.trail_start_r) and best_r >= pos.trail_start_r and np.isfinite(atr_i):
                                trail_sl = pos.best_price + trail_atr_mult * atr_i
                                if trail_sl < pos.sl_price and trail_sl > ask_c:
                                    pos.sl_price = trail_sl

            # Portfolio MTM equity mark
            mtm = equity
            for pos in open_positions:
                u_mult = pos.spec.usd_per_unit_per_lot
                if pos.direction == 1:
                    mtm += (pos.last_close - pos.entry_price) * pos.lot * u_mult + pos.swap_accum
                else:
                    mtm += (pos.entry_price - (pos.last_close + pos.last_spr_px)) * pos.lot * u_mult + pos.swap_accum
            daily_eq[pd.Timestamp(cur_day)] = mtm

            # Emit causal signal for next bar
            d = int(sd["sig_dir"][i])
            if d != 0 and not halted:
                mode = str(sd["sig_mode"][i]) or "market"
                ttl = max(1, int(sd["sig_ttl"][i]))
                pending_by_sleeve[sid] = _MAPending(
                    sleeve_id=sid,
                    direction=d,
                    entry_mode=mode,
                    limit_price=float(sd["sig_px"][i]),
                    sl_price=float(sd["sig_sl"][i]),
                    tp_price=float(sd["sig_tp"][i]),
                    be_r=float(sd["sig_be"][i]),
                    trail_start_r=float(sd["sig_tr"][i]),
                    max_hold_bars=int(sd["sig_mh"][i]),
                    expires_bar=i + (1 if mode == "market" else ttl),
                    setup_tag=str(sd["sig_tag"][i]),
                )

    # Close any lingering open positions at end of evaluation
    if open_positions:
        for pos in list(open_positions):
            sd_idx = next(idx for idx, d in enumerate(s_data) if d["strm"].sleeve_id == pos.sleeve_id)
            sd = s_data[sd_idx]
            ei = sd["end_i"]
            spr_end = float(sd["spr_pts"][ei]) * cost.spread_mult * pos.spec.point
            slip_end = pos.spec.slip_pts * cost.slip_mult * pos.spec.point
            ex_px = (sd["c"][ei] - slip_end) if pos.direction == 1 else (sd["c"][ei] + spr_end + slip_end)
            _close_pos(pos, sd_idx, ei, ex_px, "END_OF_EVAL")
        open_positions.clear()
        daily_eq[pd.Timestamp(max_eval_t.normalize())] = equity

    return _summarize_portfolio(
        trades=trades,
        daily_eq=daily_eq,
        daily_sleeve_pnl=daily_sleeve_pnl,
        sleeve_ids=[d["strm"].sleeve_id for d in s_data],
        start_equity=start_equity,
        start_time=min_eval_t,
        end_time=max_eval_t,
        halted=halted,
        n_trials_dsr=n_trials_dsr,
    )


def _summarize_portfolio(
    trades: List[Dict[str, Any]],
    daily_eq: Dict[pd.Timestamp, float],
    daily_sleeve_pnl: Dict[pd.Timestamp, Dict[str, float]],
    sleeve_ids: List[str],
    start_equity: float,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    halted: bool,
    n_trials_dsr: int,
) -> Dict[str, Any]:
    span_days = max(1.0, (end_time - start_time).total_seconds() / 86400.0)
    years = span_days / 365.25
    if not daily_eq:
        eq_series = pd.Series([start_equity], index=[pd.Timestamp(start_time.normalize())])
    else:
        eq_series = pd.Series(daily_eq).sort_index()
    eq_with_start = pd.concat([pd.Series([start_equity], index=[eq_series.index[0] - pd.Timedelta(days=1)]), eq_series])
    peak = eq_with_start.cummax()
    dd_series = (eq_with_start - peak) / peak
    max_dd_pct = float(dd_series.min() * 100.0)
    end_eq = float(eq_series.iloc[-1])
    total_ret_pct = (end_eq / start_equity - 1.0) * 100.0
    cagr_pct = ((end_eq / start_equity) ** (1.0 / years) - 1.0) * 100.0 if (end_eq > 0 and years > 0) else -100.0
    calmar = (cagr_pct / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-6 else 0.0

    daily_ret = eq_with_start.pct_change().dropna()
    sharpe = (
        float(daily_ret.mean() / daily_ret.std(ddof=1) * np.sqrt(252.0))
        if len(daily_ret) > 2 and daily_ret.std(ddof=1) > 0
        else 0.0
    )

    trading_days = max(1, len(daily_eq))
    tdf = pd.DataFrame(trades)
    n_trades = len(tdf)
    if n_trades == 0:
        return {
            "start_eq": round(start_equity, 2),
            "end_eq": round(end_eq, 2),
            "total_ret_pct": 0.0,
            "cagr_pct": 0.0,
            "max_dd_pct": 0.0,
            "calmar": 0.0,
            "sharpe": 0.0,
            "pf": 0.0,
            "wr_pct": 0.0,
            "avg_r": 0.0,
            "trades": 0,
            "trades_per_day": 0.0,
            "total_swap_usd": 0.0,
            "p_boot": 1.0,
            "dsr": 0.0,
            "halted": halted,
            "daily_returns": daily_ret,
            "daily_sleeve_pnl": pd.DataFrame(),
        }

    pnl = tdf["pnl"].to_numpy(dtype=np.float64)
    r_vals = tdf["r"].to_numpy(dtype=np.float64)
    wins_p = pnl[pnl > 0]
    loss_p = pnl[pnl <= 0]
    pf = float(wins_p.sum() / -loss_p.sum()) if loss_p.sum() < 0 else (99.0 if wins_p.sum() > 0 else 0.0)
    t_days = pd.to_datetime(tdf["entry_time"]).dt.floor("D").to_numpy()
    _, _, p_boot = block_bootstrap_mean_ci(r_vals, t_days, n_boot=2000, seed=42)
    dsr_val = deflated_sharpe(daily_ret.to_numpy(dtype=float), max(1, int(n_trials_dsr)))

    # Build aligned daily sleeve PnL frame for pairwise correlation
    all_days = sorted(eq_series.index)
    spnl_df = pd.DataFrame(0.0, index=all_days, columns=sleeve_ids)
    for d_ts, mp in daily_sleeve_pnl.items():
        if d_ts in spnl_df.index:
            for sid, val in mp.items():
                if sid in spnl_df.columns:
                    spnl_df.at[d_ts, sid] = val

    per_sleeve = {}
    for sid, grp in tdf.groupby("sleeve_id"):
        gp = grp["pnl"].to_numpy(dtype=np.float64)
        wp, lp = gp[gp > 0], gp[gp <= 0]
        g_pf = float(wp.sum() / -lp.sum()) if lp.sum() < 0 else (99.0 if wp.sum() > 0 else 0.0)
        per_sleeve[sid] = {
            "trades": int(len(grp)),
            "wr_pct": round(float((gp > 0).mean() * 100.0), 1),
            "pf": round(g_pf, 3),
            "net_pnl": round(float(gp.sum()), 2),
            "avg_r": round(float(grp["r"].mean()), 3),
        }

    return {
        "start_eq": round(start_equity, 2),
        "end_eq": round(end_eq, 2),
        "total_ret_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "pf": round(pf, 3),
        "wr_pct": round(float((pnl > 0).mean() * 100.0), 1),
        "avg_r": round(float(r_vals.mean()), 4),
        "med_hold_hrs": round(float(tdf["hold_hours"].median()), 2),
        "total_swap_usd": round(float(tdf["swap"].sum()), 2),
        "trades": int(n_trades),
        "trades_per_day": round(float(n_trades / trading_days), 2),
        "p_boot": round(float(p_boot), 4) if np.isfinite(p_boot) else 1.0,
        "dsr": round(float(dsr_val), 4) if np.isfinite(dsr_val) else 0.0,
        "halted": bool(halted),
        "per_sleeve": per_sleeve,
        "daily_returns": daily_ret,
        "daily_sleeve_pnl": spnl_df,
    }


def _strip_series(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("daily_returns", "daily_sleeve_pnl")}


# ---------------------------------------------------------------------------
# Pre-Registered Sleeve Definitions (10 Sleeves) & Portfolio Trials (<= 16)
# ---------------------------------------------------------------------------

SLEEVE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "S1_GOLD_H4_SWEEP_OF": {
        "symbol": "GOLD",
        "tf": "H4",
        "archetype": "sweep_of",
        "cfg": {
            "swing_lr": 4, "sweep_min_atr": 0.08, "clv_min": 0.25, "delta_z_min": 0.20,
            "vol_z_min": 0.20, "wick_min": 0.28, "align_d1": True, "session_mode": "all",
            "rr": 4.0, "sl_buf_atr": 0.80, "min_sl_atr": 1.60, "max_sl_atr": 3.00,
            "max_spread_atr": 0.22, "be_r": np.nan, "trail_start_r": 2.0, "max_hold_bars": 24,
        },
    },
    "S2_GBPUSD_H4_MR": {
        "symbol": "GBPUSD",
        "tf": "H4",
        "archetype": "h4_mr",
        "cfg": {
            "bb_z_min": 1.95, "vwap_z_min": 1.25, "rsi_os": 33.0, "rsi_ob": 67.0,
            "vr_max": 1.05, "clv_turn": -0.25, "wick_min": 0.15, "sl_atr_mult": 2.0,
            "rr": 1.8, "use_sma_tp": True, "max_spread_atr": 0.20, "max_hold_bars": 0, "cooldown_bars": 3,
        },
    },
    "S3_OIL_H4_MR": {
        "symbol": "OILCash",
        "tf": "H4",
        "archetype": "h4_mr",
        "cfg": {
            "bb_z_min": 1.95, "vwap_z_min": 1.25, "rsi_os": 33.0, "rsi_ob": 67.0,
            "vr_max": 1.05, "clv_turn": -0.25, "wick_min": 0.15, "sl_atr_mult": 2.0,
            "rr": 1.8, "use_sma_tp": True, "max_spread_atr": 0.20, "max_hold_bars": 0, "cooldown_bars": 3,
        },
    },
    "S4_OIL_H4_SWEEP_OF": {
        "symbol": "OILCash",
        "tf": "H4",
        "archetype": "sweep_of",
        "cfg": {
            "swing_lr": 4, "sweep_min_atr": 0.08, "clv_min": 0.25, "delta_z_min": 0.20,
            "vol_z_min": 0.20, "wick_min": 0.28, "align_d1": True, "session_mode": "all",
            "rr": 2.5, "sl_buf_atr": 0.80, "min_sl_atr": 1.60, "max_sl_atr": 3.00,
            "max_spread_atr": 0.22, "be_r": np.nan, "trail_start_r": np.nan, "max_hold_bars": 24,
        },
    },
    "S5_US100_H4_D1PB_L": {
        "symbol": "US100Cash",
        "tf": "H4",
        "archetype": "d1_pullback",
        "cfg": {
            "d1_spread_min": 0.30, "pb_tol_atr": 0.30, "clv_min": 0.25, "body_atr_min": 0.30,
            "delta_z_min": 0.15, "session_mode": "all", "long_only": True,
            "rr": 3.5, "sl_buf_atr": 0.80, "min_sl_atr": 1.60, "max_sl_atr": 3.20,
            "max_spread_atr": 0.22, "be_r": np.nan, "trail_start_r": 2.0, "max_hold_bars": 0, "cooldown_bars": 4,
        },
    },
    "S6_US500_H4_D1PB_L": {
        "symbol": "US500Cash",
        "tf": "H4",
        "archetype": "d1_pullback",
        "cfg": {
            "d1_spread_min": 0.30, "pb_tol_atr": 0.30, "clv_min": 0.25, "body_atr_min": 0.30,
            "delta_z_min": 0.15, "session_mode": "all", "long_only": True,
            "rr": 3.5, "sl_buf_atr": 0.80, "min_sl_atr": 1.60, "max_sl_atr": 3.20,
            "max_spread_atr": 0.22, "be_r": np.nan, "trail_start_r": 2.0, "max_hold_bars": 0, "cooldown_bars": 4,
        },
    },
    "S7_US100_H1_SWEEP_OF": {
        "symbol": "US100Cash",
        "tf": "H1",
        "archetype": "sweep_of",
        "cfg": {
            "swing_lr": 4, "sweep_min_atr": 0.08, "clv_min": 0.25, "delta_z_min": 0.20,
            "vol_z_min": 0.20, "wick_min": 0.28, "align_d1": False, "session_mode": "us_cash",
            "rr": 2.5, "sl_buf_atr": 0.80, "min_sl_atr": 1.60, "max_sl_atr": 3.00,
            "max_spread_atr": 0.22, "be_r": np.nan, "trail_start_r": np.nan, "max_hold_bars": 48,
        },
    },
    "S8_US500_H1_D1PB": {
        "symbol": "US500Cash",
        "tf": "H1",
        "archetype": "d1_pullback",
        "cfg": {
            "d1_spread_min": 0.30, "pb_tol_atr": 0.30, "clv_min": 0.25, "body_atr_min": 0.30,
            "delta_z_min": 0.15, "session_mode": "us_cash", "long_only": False,
            "rr": 3.5, "sl_buf_atr": 0.80, "min_sl_atr": 1.60, "max_sl_atr": 3.20,
            "max_spread_atr": 0.22, "be_r": np.nan, "trail_start_r": 2.0, "max_hold_bars": 0, "cooldown_bars": 8,
        },
    },
    "S9_GBPUSD_H4_SWEEP_OF": {
        "symbol": "GBPUSD",
        "tf": "H4",
        "archetype": "sweep_of",
        "cfg": {
            "swing_lr": 4, "sweep_min_atr": 0.08, "clv_min": 0.25, "delta_z_min": 0.20,
            "vol_z_min": 0.25, "wick_min": 0.30, "align_d1": True, "session_mode": "all",
            "rr": 5.0, "sl_buf_atr": 0.80, "min_sl_atr": 1.60, "max_sl_atr": 3.20,
            "max_spread_atr": 0.22, "be_r": 1.4, "trail_start_r": 2.0, "max_hold_bars": 0,
        },
    },
    "S10_GOLD_H4_D1PB": {
        "symbol": "GOLD",
        "tf": "H4",
        "archetype": "d1_pullback",
        "cfg": {
            "d1_spread_min": 0.50, "pb_tol_atr": 0.20, "clv_min": 0.30, "body_atr_min": 0.40,
            "delta_z_min": 0.30, "session_mode": "all", "rr": 5.0, "sl_buf_atr": 0.80,
            "min_sl_atr": 1.60, "max_sl_atr": 3.00, "max_spread_atr": 0.20,
            "be_r": np.nan, "trail_start_r": 2.5, "max_hold_bars": 0, "cooldown_bars": 4,
        },
    },
}

PORTFOLIO_TRIAL_SPECS: List[Dict[str, Any]] = [
    {
        "id": "P1_5ASSET_CORE_1_0PCT",
        "sleeves": ["S2_GBPUSD_H4_MR", "S3_OIL_H4_MR", "S4_OIL_H4_SWEEP_OF", "S6_US500_H4_D1PB_L", "S7_US100_H1_SWEEP_OF"],
        "risk_pct": 0.0100,
    },
    {
        "id": "P2_6ASSET_GOLD_1_0PCT",
        "sleeves": ["S1_GOLD_H4_SWEEP_OF", "S2_GBPUSD_H4_MR", "S3_OIL_H4_MR", "S4_OIL_H4_SWEEP_OF", "S6_US500_H4_D1PB_L", "S7_US100_H1_SWEEP_OF"],
        "risk_pct": 0.0100,
    },
    {
        "id": "P3_6ASSET_GOLD_1_25PCT",
        "sleeves": ["S1_GOLD_H4_SWEEP_OF", "S2_GBPUSD_H4_MR", "S3_OIL_H4_MR", "S4_OIL_H4_SWEEP_OF", "S6_US500_H4_D1PB_L", "S7_US100_H1_SWEEP_OF"],
        "risk_pct": 0.0125,
    },
    {
        "id": "P4_6ASSET_GOLD_1_5PCT",
        "sleeves": ["S1_GOLD_H4_SWEEP_OF", "S2_GBPUSD_H4_MR", "S3_OIL_H4_MR", "S4_OIL_H4_SWEEP_OF", "S6_US500_H4_D1PB_L", "S7_US100_H1_SWEEP_OF"],
        "risk_pct": 0.0150,
    },
    {
        "id": "P5_8SLEEVE_DIV_1_0PCT",
        "sleeves": ["S1_GOLD_H4_SWEEP_OF", "S2_GBPUSD_H4_MR", "S3_OIL_H4_MR", "S4_OIL_H4_SWEEP_OF", "S5_US100_H4_D1PB_L", "S6_US500_H4_D1PB_L", "S7_US100_H1_SWEEP_OF", "S8_US500_H1_D1PB"],
        "risk_pct": 0.0100,
    },
    {
        "id": "P6_8SLEEVE_DIV_1_25PCT",
        "sleeves": ["S1_GOLD_H4_SWEEP_OF", "S2_GBPUSD_H4_MR", "S3_OIL_H4_MR", "S4_OIL_H4_SWEEP_OF", "S5_US100_H4_D1PB_L", "S6_US500_H4_D1PB_L", "S7_US100_H1_SWEEP_OF", "S8_US500_H1_D1PB"],
        "risk_pct": 0.0125,
    },
]


def _build_sleeve_signals(
    sid: str,
    df: pd.DataFrame,
    math_df: pd.DataFrame,
    of_df: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    meta = SLEEVE_REGISTRY[sid]
    arch = meta["archetype"]
    cfg = dict(meta["cfg"])
    cfg["tag"] = sid
    if cfg_override:
        cfg.update(cfg_override)
    if arch == "sweep_of":
        return generate_h1h4_sweep_of_signals(df, math_df, of_df, cfg)
    if arch == "d1_pullback":
        return generate_d1_structural_pb_signals(df, math_df, of_df, cfg)
    if arch == "h4_mr":
        return generate_h4_mr_of_signals(df, math_df, of_df, cfg)
    raise ValueError(f"Unknown archetype: {arch}")


def _prepare_all_streams(
    specs: Dict[str, SymbolSpec],
    split: str,
    holdout_unlocked: bool,
) -> Dict[str, SleeveStream]:
    cache_dfs: Dict[Tuple[str, str], Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]] = {}
    streams: Dict[str, SleeveStream] = {}

    for sid, meta in SLEEVE_REGISTRY.items():
        sym, tf = meta["symbol"], meta["tf"]
        if (sym, tf) not in cache_dfs:
            df, mask = load_multi_asset_dataset(sym, tf, split=split, holdout_unlocked=holdout_unlocked, include_htf=True)
            math_df = compute_multi_asset_math_layer(df, specs[sym])
            of_df = compute_orderflow_features(df, math_df)
            cache_dfs[(sym, tf)] = (df, math_df, of_df, mask)
        df, math_df, of_df, mask = cache_dfs[(sym, tf)]
        sig = _build_sleeve_signals(sid, df, math_df, of_df)
        streams[sid] = SleeveStream(
            sleeve_id=sid,
            symbol=sym,
            tf=tf,
            spec=specs[sym],
            df=df,
            signals=sig,
            eval_mask=mask,
        )
    return streams


def _prepare_c3_streams(
    specs: Dict[str, SymbolSpec],
    split: str,
    holdout_unlocked: bool,
) -> List[SleeveStream]:
    df_g, mask_g = load_multi_asset_dataset("GOLD", "H1", split=split, holdout_unlocked=holdout_unlocked, include_htf=True)
    m_g = compute_multi_asset_math_layer(df_g, specs["GOLD"])
    sig_g = generate_c3_gold_h1_signals(df_g, m_g)

    df_gbp, mask_gbp = load_multi_asset_dataset("GBPUSD", "H4", split=split, holdout_unlocked=holdout_unlocked, include_htf=True)
    m_gbp = compute_multi_asset_math_layer(df_gbp, specs["GBPUSD"])
    sig_gbp = generate_c3_gbpusd_h4_signals(df_gbp, m_gbp)

    return [
        SleeveStream("C3_GOLD_H1", "GOLD", "H1", specs["GOLD"], df_g, sig_g, mask_g, risk_pct_override=0.020),
        SleeveStream("C3_GBPUSD_H4", "GBPUSD", "H4", specs["GBPUSD"], df_gbp, sig_gbp, mask_gbp, risk_pct_override=0.020),
    ]


# ---------------------------------------------------------------------------
# Prefix-Invariance Self-Check (Zero-Lookahead Verification)
# ---------------------------------------------------------------------------

def run_prefix_invariance_self_check(specs: Optional[Dict[str, SymbolSpec]] = None) -> Dict[str, Any]:
    """Verify every new multi-asset primitive has zero future lookahead on synthetic bars."""
    if specs is None:
        specs = load_symbol_specs()
    rng = np.random.default_rng(2026)
    n = 520
    times = pd.date_range("2024-03-04 00:00:00", periods=n, freq="1h")
    close = 1.1000 * np.exp(np.cumsum(rng.normal(0.0, 0.0015, size=n)))
    open_ = np.roll(close, 1)
    open_[0] = 1.1000
    high = np.maximum(open_, close) + rng.uniform(0.0002, 0.0018, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.0002, 0.0018, size=n)
    df_full = pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(300, 3000, size=n),
            "spread": rng.integers(14, 22, size=n),
        }
    )
    d1_t = pd.date_range("2023-06-01 00:00:00", periods=400, freq="1D")
    d1_c = 1.0500 * np.exp(np.cumsum(rng.normal(0.0002, 0.005, size=400)))
    d1_df = pd.DataFrame(
        {
            "time": d1_t,
            "open": d1_c,
            "high": d1_c + 0.005,
            "low": d1_c - 0.005,
            "close": d1_c,
            "tick_volume": rng.integers(5000, 20000, size=400),
            "spread": [16] * 400,
        }
    )
    df_full = merge_htf_causal(df_full, d1_df, ltf_tf="H1", htf_tf="D1", prefix="d1")
    spec = specs["EURUSD"]
    m_full = compute_multi_asset_math_layer(df_full, spec)
    of_full = compute_orderflow_features(df_full, m_full)

    sig_sw_full = generate_h1h4_sweep_of_signals(df_full, m_full, of_full, {"sweep_min_atr": 0.03, "clv_min": 0.05, "wick_min": 0.1, "session_mode": "all"})
    sig_pb_full = generate_d1_structural_pb_signals(df_full, m_full, of_full, {"d1_spread_min": 0.05, "pb_tol_atr": 0.8, "clv_min": 0.05, "body_atr_min": 0.1, "session_mode": "all"})
    sig_mr_full = generate_h4_mr_of_signals(df_full, m_full, of_full, {"bb_z_min": 1.0, "vwap_z_min": 0.5, "rsi_os": 45.0, "rsi_ob": 55.0, "vr_max": 2.0})
    sig_c3g_full = generate_c3_gold_h1_signals(df_full, m_full)
    sig_c3b_full = generate_c3_gbpusd_h4_signals(df_full, m_full)

    checked_points = (240, 360, 480, 519)
    for k in checked_points:
        df_sub = df_full.iloc[: k + 1].copy().reset_index(drop=True)
        m_sub = compute_multi_asset_math_layer(df_sub, spec)
        of_sub = compute_orderflow_features(df_sub, m_sub)
        for col in ("atr", "spread_atr", "bb_z_20", "rsi_14", "ema20_dist_atr", "d1_ema50_dir"):
            v1, v2 = m_sub.loc[k, col], m_full.loc[k, col]
            if not (np.isnan(v1) and np.isnan(v2)):
                assert abs(float(v1) - float(v2)) < 1e-9, f"Leak in math {col} at k={k}"

        pairs = [
            ("SWEEP_OF", sig_sw_full, generate_h1h4_sweep_of_signals(df_sub, m_sub, of_sub, {"sweep_min_atr": 0.03, "clv_min": 0.05, "wick_min": 0.1, "session_mode": "all"})),
            ("D1_PB", sig_pb_full, generate_d1_structural_pb_signals(df_sub, m_sub, of_sub, {"d1_spread_min": 0.05, "pb_tol_atr": 0.8, "clv_min": 0.05, "body_atr_min": 0.1, "session_mode": "all"})),
            ("H4_MR", sig_mr_full, generate_h4_mr_of_signals(df_sub, m_sub, of_sub, {"bb_z_min": 1.0, "vwap_z_min": 0.5, "rsi_os": 45.0, "rsi_ob": 55.0, "vr_max": 2.0})),
            ("C3_G", sig_c3g_full, generate_c3_gold_h1_signals(df_sub, m_sub)),
            ("C3_B", sig_c3b_full, generate_c3_gbpusd_h4_signals(df_sub, m_sub)),
        ]
        for nm, sf, ss in pairs:
            for col in ("sig_dir", "sl_price", "tp_price", "entry_price"):
                a, b = ss.loc[k, col], sf.loc[k, col]
                if not (pd.isna(a) and pd.isna(b)):
                    assert abs(float(a) - float(b)) < 1e-9, f"Leak in {nm}.{col} at k={k}"

    return {"passed": True, "checked_indices": list(checked_points), "primitives": 5}


# ---------------------------------------------------------------------------
# Stages: Design Check / Design+Val Selection / One-Time Blind 2026 Holdout
# ---------------------------------------------------------------------------

def _score_portfolio(tr: Dict[str, Any], va: Dict[str, Any]) -> float:
    if va["trades"] < 15 or tr["trades"] < 40:
        return -999.0 + va["trades"] * 0.01
    if tr["pf"] < 1.05 or va["pf"] < 1.05:
        return -50.0 + float(va["calmar"])
    return float(va["calmar"]) + 1.5 * (float(va["pf"]) - 1.0) + 0.5 * float(tr["calmar"])


def _compute_corr_matrix(spnl_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    if spnl_df.empty or len(spnl_df) < 5:
        return {}
    corr = spnl_df.corr().fillna(0.0)
    return {
        str(r): {str(c): round(float(corr.loc[r, c]), 3) for c in corr.columns}
        for r in corr.index
    }


def _corr_series(a: pd.Series, b: pd.Series) -> Optional[float]:
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(joined) < 10 or joined["a"].std() == 0 or joined["b"].std() == 0:
        return None
    return round(float(joined["a"].corr(joined["b"])), 3)


def run_design_check(specs: Dict[str, SymbolSpec]) -> None:
    """Quick Design-only (<= 2025-02-28) check on all 10 sleeves + prefix-invariance."""
    pi = run_prefix_invariance_self_check(specs)
    print(f"Prefix-invariance self-check: {pi}")
    streams = _prepare_all_streams(specs, split="train", holdout_unlocked=False)
    rcfg = PortfolioRiskConfig(risk_per_sleeve_pct=0.0125, max_open_risk_pct=0.045)
    print("\n=== DESIGN-ONLY (2019-01-01 .. 2025-02-28) SLEEVE SANITY CHECK (STD_XM, 1.25% risk) ===")
    for sid, strm in streams.items():
        res = run_multi_asset_portfolio([strm], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg, n_trials_dsr=N_COMBINED_DSR)
        print(
            f"{sid:24s} | {strm.symbol:9s} {strm.tf} | PF={res['pf']:5.2f} WR={res['wr_pct']:4.1f}% "
            f"Ret={res['total_ret_pct']:+6.1f}% CAGR={res['cagr_pct']:+5.1f}% DD={res['max_dd_pct']:+5.1f}% "
            f"Cal={res['calmar']:+5.2f} n={res['trades']:3d} ({res['trades_per_day']:.2f}/d) swap=${res['total_swap_usd']:+.1f}"
        )


def run_design_val_selection(specs: Dict[str, SymbolSpec]) -> Dict[str, Any]:
    """Run <= 16 pre-registered trials on Design + Val ONLY (holdout_unlocked=False)."""
    t0 = time.time()
    pi = run_prefix_invariance_self_check(specs)
    print(f"Prefix-invariance self-check: {pi}")

    tr_streams = _prepare_all_streams(specs, split="train", holdout_unlocked=False)
    va_streams = _prepare_all_streams(specs, split="val", holdout_unlocked=False)

    # Align train_mask length onto val dataframe for Design+Val evaluation cleanly
    trials: List[Dict[str, Any]] = []
    print("\n=== PRE-REGISTERED TRIALS 1-10: INDIVIDUAL SLEEVES (Design + Val, STD_XM, 1.25% risk) ===")
    rcfg_s = PortfolioRiskConfig(risk_per_sleeve_pct=0.0125, max_open_risk_pct=0.045)
    for sid in SLEEVE_REGISTRY:
        tr = _strip_series(run_multi_asset_portfolio([tr_streams[sid]], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_s, n_trials_dsr=N_COMBINED_DSR))
        va = _strip_series(run_multi_asset_portfolio([va_streams[sid]], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_s, n_trials_dsr=N_COMBINED_DSR))
        rec = {
            "trial_num": len(trials) + 1,
            "id": sid,
            "kind": "sleeve",
            "symbol": SLEEVE_REGISTRY[sid]["symbol"],
            "tf": SLEEVE_REGISTRY[sid]["tf"],
            "archetype": SLEEVE_REGISTRY[sid]["archetype"],
            "risk_pct": 0.0125,
            "train": tr,
            "val": va,
        }
        trials.append(rec)
        print(
            f"[{rec['trial_num']:2d}] {sid:23s} | TR: PF={tr['pf']:4.2f} Ret={tr['total_ret_pct']:+6.1f}% DD={tr['max_dd_pct']:+5.1f}% n={tr['trades']:3d} | "
            f"VAL: PF={va['pf']:4.2f} Ret={va['total_ret_pct']:+6.1f}% DD={va['max_dd_pct']:+5.1f}% Cal={va['calmar']:+5.2f} n={va['trades']:3d}"
        )

    print("\n=== PRE-REGISTERED TRIALS 11-16: PORTFOLIO ASSEMBLIES (Design + Val, STD_XM, Cap<=4.5%) ===")
    portfolio_trials: List[Dict[str, Any]] = []
    for pspec in PORTFOLIO_TRIAL_SPECS:
        pid = pspec["id"]
        rpct = float(pspec["risk_pct"])
        rcfg_p = PortfolioRiskConfig(risk_per_sleeve_pct=rpct, max_open_risk_pct=0.045)
        tr_list = [tr_streams[s] for s in pspec["sleeves"]]
        va_list = [va_streams[s] for s in pspec["sleeves"]]
        tr_res = run_multi_asset_portfolio(tr_list, cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_p, n_trials_dsr=N_COMBINED_DSR)
        va_res = run_multi_asset_portfolio(va_list, cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_p, n_trials_dsr=N_COMBINED_DSR)
        tr_s, va_s = _strip_series(tr_res), _strip_series(va_res)
        sc = _score_portfolio(tr_s, va_s)
        rec = {
            "trial_num": len(trials) + 1,
            "id": pid,
            "kind": "portfolio",
            "sleeves": pspec["sleeves"],
            "risk_pct": rpct,
            "selection_score": round(sc, 3),
            "train": tr_s,
            "val": va_s,
        }
        trials.append(rec)
        portfolio_trials.append(rec)
        print(
            f"[{rec['trial_num']:2d}] {pid:20s} | TR: PF={tr_s['pf']:4.2f} CAGR={tr_s['cagr_pct']:+5.1f}% DD={tr_s['max_dd_pct']:+5.1f}% Cal={tr_s['calmar']:+5.2f} n={tr_s['trades']:3d} ({tr_s['trades_per_day']:.2f}/d) | "
            f"VAL: PF={va_s['pf']:4.2f} CAGR={va_s['cagr_pct']:+5.1f}% DD={va_s['max_dd_pct']:+5.1f}% Cal={va_s['calmar']:+5.2f} n={va_s['trades']:3d} ({va_s['trades_per_day']:.2f}/d) Score={sc:+.2f}"
        )

    assert len(trials) <= MAX_PRE_REGISTERED_TRIALS, f"Exceeded trial budget: {len(trials)}"

    ranked = sorted(portfolio_trials, key=lambda x: x["selection_score"], reverse=True)
    frozen_id = ranked[0]["id"]
    print(f"\n>>> FROZEN TOP PORTFOLIO FROM DESIGN+VAL ONLY: {frozen_id} (score={ranked[0]['selection_score']:.3f})")

    out_doc = {
        "track": "track3_multi_asset",
        "generated_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "holdout_unlocked": False,
        "total_trials": len(trials),
        "max_trials_budget": MAX_PRE_REGISTERED_TRIALS,
        "n_combined_dsr": N_COMBINED_DSR,
        "prefix_invariance_self_check": pi,
        "blind_vault_splits": {
            "design": f"{DESIGN_START} .. {TRAIN_END}",
            "embargo_1": f"{EMBARGO_1_START} .. {EMBARGO_1_END}",
            "val": f"{VAL_START} .. {VAL_END}",
            "embargo_2": f"{EMBARGO_2_START} .. {EMBARGO_2_END}",
            "holdout": f"{HOLDOUT_START} .. {HOLDOUT_END}",
        },
        "symbol_specs": {k: v.__dict__ for k, v in specs.items()},
        "trials": trials,
        "frozen_portfolio_id": frozen_id,
        "frozen_portfolio_spec": next(p for p in PORTFOLIO_TRIAL_SPECS if p["id"] == frozen_id),
        "selection_elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_JSON_PATH.write_text(json.dumps(out_doc, indent=2, default=str), encoding="utf-8")
    print(f"Saved Design+Val selection artifact (holdout_unlocked=False) to {OUT_JSON_PATH}")
    return out_doc


def run_once_holdout_audit(specs: Dict[str, SymbolSpec]) -> Dict[str, Any]:
    """Unlock Blind 2026 Holdout ONCE for the frozen top portfolio + correlation + plateau + stress."""
    t0 = time.time()
    if not OUT_JSON_PATH.exists():
        doc = run_design_val_selection(specs)
    else:
        doc = json.loads(OUT_JSON_PATH.read_text(encoding="utf-8"))

    frozen_spec = doc["frozen_portfolio_spec"]
    frozen_id = frozen_spec["id"]
    frozen_sleeves: List[str] = frozen_spec["sleeves"]
    frozen_rpct = float(frozen_spec["risk_pct"])
    print(f"\n=== UNLOCKING BLIND 2026 HOLDOUT ONCE FOR FROZEN PORTFOLIO: {frozen_id} ===")

    # Load all splits with holdout_unlocked=True
    split_streams: Dict[str, Dict[str, SleeveStream]] = {}
    c3_streams: Dict[str, List[SleeveStream]] = {}
    for sp in ("train", "val", "holdout", "full"):
        split_streams[sp] = _prepare_all_streams(specs, split=sp, holdout_unlocked=True)
        c3_streams[sp] = _prepare_c3_streams(specs, split=sp, holdout_unlocked=True)

    rcfg_std = PortfolioRiskConfig(risk_per_sleeve_pct=frozen_rpct, max_open_risk_pct=0.045)
    rcfg_unhalted = PortfolioRiskConfig(risk_per_sleeve_pct=frozen_rpct, max_open_risk_pct=0.045, dd_halt=-999.0)
    rcfg_c3 = PortfolioRiskConfig(risk_per_sleeve_pct=0.020, max_open_risk_pct=0.060, dd_tier1=-0.15, dd_tier2=-0.15, dd_halt=-999.0)

    # Evaluate frozen portfolio across LOW_COST, STD_XM, STRESS_1_5X, UNHALTED Full
    port_results: Dict[str, Dict[str, Any]] = {}
    c3_results: Dict[str, Dict[str, Any]] = {}
    ho_port_ret: Optional[pd.Series] = None
    full_port_ret: Optional[pd.Series] = None
    ho_spnl: pd.DataFrame = pd.DataFrame()
    full_spnl: pd.DataFrame = pd.DataFrame()

    combos = [
        ("LOW_COST", MULTI_COST_PROFILES["LOW_COST"], rcfg_std),
        ("STD_XM", MULTI_COST_PROFILES["STD_XM"], rcfg_std),
        ("STRESS_1_5X", MULTI_COST_PROFILES["STRESS_1_5X"], rcfg_std),
        ("UNHALTED_STD_XM", MULTI_COST_PROFILES["STD_XM"], rcfg_unhalted),
    ]
    for label, cost, rc in combos:
        sp_block: Dict[str, Any] = {}
        for sp in ("train", "val", "holdout", "full"):
            s_list = [split_streams[sp][sid] for sid in frozen_sleeves]
            res = run_multi_asset_portfolio(s_list, cost=cost, rcfg=rc, n_trials_dsr=N_COMBINED_DSR)
            if label == "STD_XM" and sp == "holdout":
                ho_port_ret = res["daily_returns"]
                ho_spnl = res["daily_sleeve_pnl"]
            if label == "STD_XM" and sp == "full":
                full_port_ret = res["daily_returns"]
                full_spnl = res["daily_sleeve_pnl"]
            sp_block[sp] = _strip_series(res)
        port_results[label] = sp_block

    # Evaluate C3_DUAL_ASSET reference on identical splits under STD_XM
    c3_ho_ret: Optional[pd.Series] = None
    c3_full_ret: Optional[pd.Series] = None
    c3_val_ret: Optional[pd.Series] = None
    for sp in ("train", "val", "holdout", "full"):
        c3_res = run_multi_asset_portfolio(c3_streams[sp], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_c3, n_trials_dsr=N_COMBINED_DSR)
        c3_results[sp] = _strip_series(c3_res)
        if sp == "val":
            c3_val_ret = c3_res["daily_returns"]
        elif sp == "holdout":
            c3_ho_ret = c3_res["daily_returns"]
        elif sp == "full":
            c3_full_ret = c3_res["daily_returns"]

    # Individual sleeve holdout + full breakdown (STD_XM)
    sleeve_audit: Dict[str, Any] = {}
    for sid in frozen_sleeves:
        sleeve_audit[sid] = {}
        for sp in ("train", "val", "holdout", "full"):
            res = run_multi_asset_portfolio([split_streams[sp][sid]], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_std, n_trials_dsr=N_COMBINED_DSR)
            sleeve_audit[sid][sp] = _strip_series(res)

    # Pairwise daily PnL correlation matrices (Holdout 2026 & Full 2019-2026) + correlation vs C3_DUAL_ASSET
    corr_ho = _compute_corr_matrix(ho_spnl)
    corr_full = _compute_corr_matrix(full_spnl)

    # Also compute portfolio vs C3_DUAL_ASSET daily return correlations
    tr_port_res = run_multi_asset_portfolio([split_streams["train"][sid] for sid in frozen_sleeves], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_std, n_trials_dsr=N_COMBINED_DSR)
    val_port_res = run_multi_asset_portfolio([split_streams["val"][sid] for sid in frozen_sleeves], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_std, n_trials_dsr=N_COMBINED_DSR)
    unh_full_res = run_multi_asset_portfolio([split_streams["full"][sid] for sid in frozen_sleeves], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_unhalted, n_trials_dsr=N_COMBINED_DSR)
    c3_tr_res = run_multi_asset_portfolio(c3_streams["train"], cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rcfg_c3, n_trials_dsr=N_COMBINED_DSR)
    corr_vs_c3 = {
        "train": _corr_series(tr_port_res["daily_returns"], c3_tr_res["daily_returns"]),
        "val": _corr_series(val_port_res["daily_returns"], c3_val_ret) if c3_val_ret is not None else None,
        "holdout_2026": _corr_series(ho_port_ret, c3_ho_ret) if (ho_port_ret is not None and c3_ho_ret is not None) else None,
        "full_2019_2026": _corr_series(full_port_ret, c3_full_ret) if (full_port_ret is not None and c3_full_ret is not None) else None,
        "full_unhalted_2019_2026": _corr_series(unh_full_res["daily_returns"], c3_full_ret) if c3_full_ret is not None else None,
    }

    # Parameter sensitivity plateau (+-20% around frozen risk_pct, rr, sl_buf / sl_atr_mult)
    plateau_defs = [
        ("base", 1.0, 1.0, 1.0),
        ("risk_-20pct", 0.80, 1.0, 1.0),
        ("risk_+20pct", 1.20, 1.0, 1.0),
        ("rr_-20pct", 1.0, 0.80, 1.0),
        ("rr_+20pct", 1.0, 1.20, 1.0),
        ("sl_-20pct", 1.0, 1.0, 0.80),
        ("sl_+20pct", 1.0, 1.0, 1.20),
    ]
    plateau_rows: List[Dict[str, Any]] = []
    # Preload cached (sym, tf) full data once for fast plateau runs
    cache_full: Dict[Tuple[str, str], Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]] = {}
    for sid in frozen_sleeves:
        sym, tf = SLEEVE_REGISTRY[sid]["symbol"], SLEEVE_REGISTRY[sid]["tf"]
        if (sym, tf) not in cache_full:
            df_f, _ = load_multi_asset_dataset(sym, tf, split="full", holdout_unlocked=True, include_htf=True)
            m_f = compute_multi_asset_math_layer(df_f, specs[sym])
            of_f = compute_orderflow_features(df_f, m_f)
            mks = build_split_masks(df_f["time"])
            cache_full[(sym, tf)] = (df_f, m_f, of_f, mks)

    for p_name, r_scale, rr_scale, sl_scale in plateau_defs:
        rc_p = PortfolioRiskConfig(risk_per_sleeve_pct=frozen_rpct * r_scale, max_open_risk_pct=0.045)
        p_entry: Dict[str, Any] = {"param": p_name}
        for sp in ("val", "holdout", "full"):
            s_list = []
            for sid in frozen_sleeves:
                sym, tf = SLEEVE_REGISTRY[sid]["symbol"], SLEEVE_REGISTRY[sid]["tf"]
                df_f, m_f, of_f, mks = cache_full[(sym, tf)]
                base_cfg = SLEEVE_REGISTRY[sid]["cfg"]
                ov: Dict[str, Any] = {"rr": round(float(base_cfg.get("rr", 2.0)) * rr_scale, 2)}
                if "sl_atr_mult" in base_cfg:
                    ov["sl_atr_mult"] = round(float(base_cfg["sl_atr_mult"]) * sl_scale, 3)
                if "min_sl_atr" in base_cfg:
                    ov["min_sl_atr"] = round(float(base_cfg["min_sl_atr"]) * sl_scale, 3)
                if "sl_buf_atr" in base_cfg:
                    ov["sl_buf_atr"] = round(float(base_cfg["sl_buf_atr"]) * sl_scale, 3)
                sig = _build_sleeve_signals(sid, df_f, m_f, of_f, ov)
                s_list.append(SleeveStream(sid, sym, tf, specs[sym], df_f, sig, mks[sp]))
            p_entry[sp] = _strip_series(run_multi_asset_portfolio(s_list, cost=MULTI_COST_PROFILES["STD_XM"], rcfg=rc_p, n_trials_dsr=N_COMBINED_DSR))
        plateau_rows.append(p_entry)

    doc["holdout_unlocked"] = True
    doc["blind_holdout_2026_audit"] = {
        "audited_at_utc": pd.Timestamp.now("UTC").isoformat(),
        "frozen_portfolio_id": frozen_id,
        "frozen_sleeves": frozen_sleeves,
        "frozen_risk_pct": frozen_rpct,
        "portfolio_results": port_results,
        "sleeve_audit_std_xm": sleeve_audit,
        "c3_dual_asset_reference_std_xm": c3_results,
        "pairwise_daily_pnl_corr_holdout": corr_ho,
        "pairwise_daily_pnl_corr_full": corr_full,
        "corr_vs_c3_dual_asset": corr_vs_c3,
        "parameter_plateau_pm20": plateau_rows,
        "audit_elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_JSON_PATH.write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")

    # Concise summary print
    for lbl in ("STD_XM", "LOW_COST", "STRESS_1_5X", "UNHALTED_STD_XM"):
        ho = port_results[lbl]["holdout"]
        fu = port_results[lbl]["full"]
        va = port_results[lbl]["val"]
        tr = port_results[lbl]["train"]
        print(
            f"{lbl:16s} | TR PF={tr['pf']:.2f} DD={tr['max_dd_pct']:+.1f}% Cal={tr['calmar']:.2f} | "
            f"VAL PF={va['pf']:.2f} DD={va['max_dd_pct']:+.1f}% Cal={va['calmar']:.2f} | "
            f"HO26 PF={ho['pf']:.2f} Ret={ho['total_ret_pct']:+.1f}% DD={ho['max_dd_pct']:+.1f}% Cal={ho['calmar']:.2f} tr/d={ho['trades_per_day']:.2f} p={ho['p_boot']:.4f} | "
            f"FULL PF={fu['pf']:.2f} CAGR={fu['cagr_pct']:+.1f}% DD={fu['max_dd_pct']:+.1f}% Cal={fu['calmar']:.2f} DSR48={fu['dsr']:.3f}"
        )
    print(f"Correlation vs C3_DUAL_ASSET: {corr_vs_c3}")
    print(f"Saved complete Blind Holdout 2026 audit to {OUT_JSON_PATH}")
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3 Multi-Asset Sniper v5.1")
    parser.add_argument("--stage", choices=["design_check", "select", "holdout_audit", "all"], default="all")
    args = parser.parse_args()

    specs = load_symbol_specs()
    if args.stage == "design_check":
        run_design_check(specs)
    elif args.stage == "select":
        run_design_val_selection(specs)
    elif args.stage == "holdout_audit":
        run_once_holdout_audit(specs)
    else:
        run_design_val_selection(specs)
        run_once_holdout_audit(specs)


if __name__ == "__main__":
    main()
