"""Clean Per-Asset & Mechanism Ablation Diagnostic on Real XM MT5 Data.

Fixes MQL5 swap_mode=1 (POINTS) and GOLD margin math, enforces STATEFUL Donchian
(no spam re-entry on same trend leg after SL), and isolates EXACTLY which:
1. Instruments (GOLD, EURUSD, USDJPY, GBPUSD, US100Cash) actually have positive post-cost trend edge
2. Timeframes (H1 vs H4)
3. Trade management rules (No-BE vs BE@1.5R, Hard SL 2x vs 3x ATR, Pyramiding ON vs OFF)
4. Broker costs (XM Standard Swap vs Swap-Free)
actually produce real growth vs destroy returns.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "multi_asset"


@dataclass
class SymbolSpec:
    symbol: str
    digits: int
    point: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    swap_mode: int
    swap_long: float
    swap_short: float
    currency_profit: str
    currency_base: str

    def usd_per_price_unit_per_lot(self, price: float) -> float:
        if self.currency_profit == "USD":
            return self.contract_size
        if self.currency_profit == "JPY":
            return self.contract_size / max(1e-6, price)
        return self.contract_size

    def margin_usd(self, lots: float, price: float, leverage: float) -> float:
        # USDJPY: base=USD, profit=JPY -> 1 lot = $100,000 notional
        if self.currency_base == "USD" and self.currency_profit != "USD":
            notional = lots * self.contract_size
        else:
            # GOLD, EURUSD, GBPUSD, US100Cash: profit=USD -> 1 lot = contract_size * price USD
            notional = lots * self.contract_size * price
        return notional / max(1.0, leverage)

    def overnight_swap_usd(self, side: int, lots: float, price: float, is_triple: bool) -> float:
        # MQL5 ENUM_SYMBOL_SWAP_MODE: 0=DISABLED, 1=POINTS, 2=SYMBOL_CURRENCY_BASE, 3=SYMBOL_CURRENCY_MARGIN, 4=SYMBOL_CURRENCY_DEPOSIT, 5=INTEREST_CURRENT
        pts = self.swap_long if side > 0 else self.swap_short
        mult = 3.0 if is_triple else 1.0
        if self.swap_mode == 0:
            return 0.0
        if self.swap_mode == 1:
            return lots * pts * self.point * self.usd_per_price_unit_per_lot(price) * mult
        return lots * pts * self.point * self.usd_per_price_unit_per_lot(price) * mult


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def run_single_asset_stateful(
    sym: str,
    spec: SymbolSpec,
    tf: str,
    entry_n: int,
    exit_n: int,
    start_date: str,
    end_date: str,
    risk_pct: float = 0.02,
    sl_atr_mult: float = 2.0,
    use_be: bool = False,
    be_r: float = 1.5,
    enable_pyr: bool = False,
    include_swaps: bool = True,
    initial_equity: float = 1000.0,
    leverage: float = 1000.0,
) -> Dict[str, Any]:
    df = pd.read_csv(DATA_DIR / f"{sym}_{tf}.csv.gz")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    df["atr"] = compute_atr(df, 14)
    df["hh_e"] = df["high"].rolling(entry_n, min_periods=entry_n).max().shift(1)
    df["ll_e"] = df["low"].rolling(entry_n, min_periods=entry_n).min().shift(1)
    df["hh_x"] = df["high"].rolling(exit_n, min_periods=exit_n).max().shift(1)
    df["ll_x"] = df["low"].rolling(exit_n, min_periods=exit_n).min().shift(1)

    # Stateful Donchian regime computed strictly on closed bars: +1, -1, 0
    c_arr = df["close"].to_numpy(dtype=float)
    hhe = df["hh_e"].to_numpy(dtype=float)
    lle = df["ll_e"].to_numpy(dtype=float)
    hhx = df["hh_x"].to_numpy(dtype=float)
    llx = df["ll_x"].to_numpy(dtype=float)

    state = np.zeros(len(df), dtype=np.int8)
    cur = 0
    for i in range(len(df)):
        if math.isnan(hhe[i]):
            state[i] = 0
            continue
        if cur == 0:
            if c_arr[i] > hhe[i]:
                cur = 1
            elif c_arr[i] < lle[i]:
                cur = -1
        elif cur == 1:
            if c_arr[i] < lle[i]:
                cur = -1
            elif c_arr[i] < llx[i]:
                cur = 0
        elif cur == -1:
            if c_arr[i] > hhe[i]:
                cur = 1
            elif c_arr[i] > hhx[i]:
                cur = 0
        state[i] = cur

    # Shift by 1 -> causal decision known at open[i]
    df["state_prev"] = pd.Series(state).shift(1).fillna(0).astype(int)
    df["state_prev2"] = pd.Series(state).shift(2).fillna(0).astype(int)
    df["atr_prev"] = df["atr"].shift(1)

    sub = df[(df["time"] >= pd.Timestamp(start_date)) & (df["time"] <= pd.Timestamp(end_date))].reset_index(drop=True)
    if sub.empty:
        return {"error": "empty"}

    balance = initial_equity
    peak = initial_equity
    max_dd = 0.0
    tranches: List[Dict[str, Any]] = []
    # Track which state transition we already entered so SL does NOT cause spam re-entry on same leg!
    blocked_side = 0
    trades = []
    daily_eq: Dict[pd.Timestamp, float] = {}
    prev_day = None
    total_swap = 0.0
    starved = 0
    signals = 0

    for row in sub.itertuples(index=False):
        ts = row.time
        cur_day = ts.normalize()
        o, h, l, c = float(row.open), float(row.high), float(row.low), float(row.close)
        sp_px = max(float(row.spread), 1.0) * spec.point
        slip = sp_px * 0.25
        st_now = int(row.state_prev)
        atr = float(row.atr_prev) if not math.isnan(row.atr_prev) else 0.0

        # Reset blocked_side once Donchian regime actually resets to 0 or flips!
        if st_now != blocked_side:
            blocked_side = 0

        # Swap rollover
        if prev_day is not None and cur_day > prev_day and include_swaps and tranches:
            is_triple = (prev_day.weekday() == 2)
            for tr in tranches:
                sw = spec.overnight_swap_usd(tr["side"], tr["lots"], o, is_triple)
                tr["swap"] += sw
                total_swap += sw

        def close_tr(tr: Dict[str, Any], raw_px: float, reason: str) -> None:
            nonlocal balance
            fill = (raw_px - slip) if tr["side"] > 0 else (raw_px + sp_px + slip)
            mult = spec.usd_per_price_unit_per_lot(fill)
            net = tr["side"] * (fill - tr["entry"]) * tr["lots"] * mult + tr["swap"]
            balance += net
            trades.append({"net": net, "r": net / max(1e-6, tr["risk_usd"]), "reason": reason})

        # 1. At OPEN: Exit on Donchian regime exit/flip
        if tranches and st_now != tranches[0]["side"]:
            for tr in list(tranches):
                close_tr(tr, o, "DON_EXIT")
            tranches.clear()

        # 2. At OPEN: Fresh entry ONLY if flat, st_now != 0, and not blocked_side (stopped out on same leg)
        if not tranches and st_now != 0 and st_now != blocked_side and atr > 0 and balance > 50.0:
            signals += 1
            stop_dist = sl_atr_mult * atr
            entry_fill = (o + sp_px + slip) if st_now > 0 else (o - slip)
            mult = spec.usd_per_price_unit_per_lot(entry_fill)
            risk_per_lot = stop_dist * mult
            raw_lots = (balance * risk_pct) / risk_per_lot
            lots = round(math.floor(round(raw_lots / spec.volume_step, 8)) * spec.volume_step, 3)
            if lots < spec.volume_min:
                if spec.volume_min * risk_per_lot <= balance * max(risk_pct * 1.6, 0.035):
                    lots = spec.volume_min
                else:
                    lots = 0.0
            if lots >= spec.volume_min:
                lots = min(spec.volume_max, lots)
                sl = entry_fill - stop_dist if st_now > 0 else entry_fill + stop_dist
                tranches.append({
                    "side": st_now, "lots": lots, "entry": entry_fill,
                    "init_sl": sl, "sl": sl, "atr": atr, "risk_usd": lots * risk_per_lot,
                    "be": False, "swap": 0.0,
                })
            else:
                starved += 1

        # 3. Winner Pyramiding (add T2 after price advances +1.5*ATR and T1 is moved to BE)
        elif tranches and enable_pyr and len(tranches) < 3 and st_now == tranches[0]["side"] and atr > 0:
            last = tranches[-1]
            side = last["side"]
            move = (o - last["entry"]) if side > 0 else (last["entry"] - o)
            if move >= 1.5 * last["atr"]:
                # Lock previous tranche to BE first!
                be_px = last["entry"] + sp_px if side > 0 else last["entry"] - sp_px
                if (side > 0 and be_px > last["sl"]) or (side < 0 and be_px < last["sl"]):
                    last["sl"] = be_px
                    last["be"] = True
                if last["be"]:
                    stop_dist = sl_atr_mult * atr
                    entry_fill = (o + sp_px + slip) if side > 0 else (o - slip)
                    mult = spec.usd_per_price_unit_per_lot(entry_fill)
                    risk_per_lot = stop_dist * mult
                    add_risk = risk_pct * (0.75 if len(tranches) == 1 else 0.5)
                    raw_lots = (balance * add_risk) / risk_per_lot
                    lots = round(math.floor(round(raw_lots / spec.volume_step, 8)) * spec.volume_step, 3)
                    if lots < spec.volume_min and spec.volume_min * risk_per_lot <= balance * 0.03:
                        lots = spec.volume_min
                    if lots >= spec.volume_min:
                        sl = entry_fill - stop_dist if side > 0 else entry_fill + stop_dist
                        tranches.append({
                            "side": side, "lots": min(spec.volume_max, lots), "entry": entry_fill,
                            "init_sl": sl, "sl": sl, "atr": atr, "risk_usd": lots * risk_per_lot,
                            "be": False, "swap": 0.0,
                        })

        # 4. INTRA-BAR Hard SL check (SL-first!)
        if tranches:
            surv = []
            stopped_any = False
            stopped_side = tranches[0]["side"]
            for tr in tranches:
                if tr["side"] > 0:
                    if o <= tr["sl"]:
                        close_tr(tr, o, "SL_GAP")
                        stopped_any = True
                        continue
                    if l <= tr["sl"]:
                        close_tr(tr, tr["sl"], "BE_SL" if tr["be"] else "HARD_SL")
                        stopped_any = True
                        continue
                else:
                    if (o + sp_px) >= tr["sl"]:
                        close_tr(tr, o, "SL_GAP")
                        stopped_any = True
                        continue
                    if (h + sp_px) >= tr["sl"]:
                        close_tr(tr, tr["sl"] - sp_px, "BE_SL" if tr["be"] else "HARD_SL")
                        stopped_any = True
                        continue

                # Optional BE lock at bar close
                if use_be and not tr["be"]:
                    r_dist = abs(tr["entry"] - tr["init_sl"])
                    close_r = ((c - tr["entry"]) if tr["side"] > 0 else (tr["entry"] - (c + sp_px))) / max(1e-9, r_dist)
                    if close_r >= be_r:
                        be_px = tr["entry"] + sp_px if tr["side"] > 0 else tr["entry"] - sp_px
                        if (tr["side"] > 0 and be_px > tr["sl"]) or (tr["side"] < 0 and be_px < tr["sl"]):
                            tr["sl"] = be_px
                            tr["be"] = True
                surv.append(tr)
            tranches = surv
            if stopped_any and not tranches:
                # Prevent spam re-entry until Donchian resets/flips!
                blocked_side = stopped_side

        # Mark-to-market equity
        eq = balance
        mult_c = spec.usd_per_price_unit_per_lot(c)
        for tr in tranches:
            eq += tr["side"] * (c - tr["entry"]) * tr["lots"] * mult_c + tr["swap"]
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
        daily_eq[cur_day] = eq
        prev_day = cur_day

    # Close remaining at end
    if tranches:
        last_c = float(sub["close"].iloc[-1])
        sp_px = spec.point * 10.0
        for tr in list(tranches):
            fill = (last_c - sp_px * 0.25) if tr["side"] > 0 else (last_c + sp_px * 1.25)
            mult = spec.usd_per_price_unit_per_lot(fill)
            net = tr["side"] * (fill - tr["entry"]) * tr["lots"] * mult + tr["swap"]
            balance += net
            trades.append({"net": net, "r": net / max(1e-6, tr["risk_usd"]), "reason": "EOW"})

    eq_s = pd.Series(daily_eq).sort_index()
    rets = eq_s.pct_change().dropna()
    years = max(1e-6, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = (balance / initial_equity) ** (1.0 / years) - 1.0 if balance > 0 else -1.0
    sr = float(rets.mean() / rets.std(ddof=1) * math.sqrt(252)) if len(rets) > 5 and rets.std(ddof=1) > 0 else 0.0
    tdf = pd.DataFrame(trades)
    pf = float(tdf.loc[tdf["net"] > 0, "net"].sum() / max(1e-6, -tdf.loc[tdf["net"] <= 0, "net"].sum())) if len(tdf) else 0.0
    return {
        "final": round(balance, 2),
        "cagr": round(cagr * 100.0, 1),
        "sr": round(sr, 2),
        "dd": round(-max_dd * 100.0, 1),
        "pf": round(pf, 2),
        "tr": len(trades),
        "swap": round(total_swap, 1),
        "starved": starved,
    }


def main() -> None:
    manifest = json.loads((DATA_DIR / "multi_asset_manifest.json").read_text(encoding="utf-8"))
    specs = {
        sym: SymbolSpec(
            symbol=sym, digits=s["digits"], point=s["point"], contract_size=s["contract_size"],
            volume_min=s["volume_min"], volume_max=s["volume_max"], volume_step=s["volume_step"],
            swap_mode=s["swap_mode"], swap_long=s["swap_long"], swap_short=s["swap_short"],
            currency_profit=s["currency_profit"], currency_base=s["currency_base"],
        )
        for sym, s in manifest["symbols"].items()
    }

    print("=== 1. PER-ASSET STANDALONE EDGE (Stateful H1 DON 100/50, Hard SL 2.5xATR, No-BE, XM Swap, $1,000) ===")
    for sym in ["GOLD", "EURUSD", "USDJPY", "GBPUSD", "US100Cash"]:
        r_hist = run_single_asset_stateful(sym, specs[sym], "H1", 100, 50, "2020-01-01", "2024-12-31", sl_atr_mult=2.5, use_be=False)
        r_2025 = run_single_asset_stateful(sym, specs[sym], "H1", 100, 50, "2025-01-01", "2025-12-31", sl_atr_mult=2.5, use_be=False)
        r_2026 = run_single_asset_stateful(sym, specs[sym], "H1", 100, 50, "2026-01-08", "2026-11-23", sl_atr_mult=2.5, use_be=False)
        print(
            f"{sym:10s} | 2020-24: CAGR={r_hist['cagr']:+5.1f}% SR={r_hist['sr']:+5.2f} DD={r_hist['dd']:5.1f}% Tr={r_hist['tr']:3d} "
            f"| 2025: CAGR={r_2025['cagr']:+5.1f}% SR={r_2025['sr']:+5.2f} DD={r_2025['dd']:5.1f}% Tr={r_2025['tr']:2d} "
            f"| 2026: CAGR={r_2026['cagr']:+5.1f}% SR={r_2026['sr']:+5.2f} DD={r_2026['dd']:5.1f}% Tr={r_2026['tr']:2d}"
        )

    print("\n=== 2. PER-ASSET STANDALONE EDGE (Stateful H4 DON 55/20, Hard SL 2.5xATR, No-BE, XM Swap, $1,000) ===")
    for sym in ["GOLD", "EURUSD", "USDJPY", "GBPUSD", "US100Cash"]:
        r_hist = run_single_asset_stateful(sym, specs[sym], "H4", 55, 20, "2020-01-01", "2024-12-31", sl_atr_mult=2.5, use_be=False)
        r_2025 = run_single_asset_stateful(sym, specs[sym], "H4", 55, 20, "2025-01-01", "2025-12-31", sl_atr_mult=2.5, use_be=False)
        r_2026 = run_single_asset_stateful(sym, specs[sym], "H4", 55, 20, "2026-01-08", "2026-11-23", sl_atr_mult=2.5, use_be=False)
        print(
            f"{sym:10s} | 2020-24: CAGR={r_hist['cagr']:+5.1f}% SR={r_hist['sr']:+5.2f} DD={r_hist['dd']:5.1f}% Tr={r_hist['tr']:3d} "
            f"| 2025: CAGR={r_2025['cagr']:+5.1f}% SR={r_2025['sr']:+5.2f} DD={r_2025['dd']:5.1f}% Tr={r_2025['tr']:2d} "
            f"| 2026: CAGR={r_2026['cagr']:+5.1f}% SR={r_2026['sr']:+5.2f} DD={r_2026['dd']:5.1f}% Tr={r_2026['tr']:2d}"
        )

    print("\n=== 3. MECHANISM ABLATION ON GOLD H1 DON 100/50 (2020-2026 Full, $1,000) ===")
    cases = [
        ("No-SL(6xATR), No-BE, No-Pyr, XM", dict(sl_atr_mult=6.0, use_be=False, enable_pyr=False, include_swaps=True)),
        ("HardSL 3.0x,  No-BE, No-Pyr, XM", dict(sl_atr_mult=3.0, use_be=False, enable_pyr=False, include_swaps=True)),
        ("HardSL 2.5x,  No-BE, No-Pyr, XM", dict(sl_atr_mult=2.5, use_be=False, enable_pyr=False, include_swaps=True)),
        ("HardSL 2.0x,  No-BE, No-Pyr, XM", dict(sl_atr_mult=2.0, use_be=False, enable_pyr=False, include_swaps=True)),
        ("HardSL 2.5x,  BE@1.5R, No-Pyr, XM", dict(sl_atr_mult=2.5, use_be=True, be_r=1.5, enable_pyr=False, include_swaps=True)),
        ("HardSL 2.5x,  No-BE, +Pyr(3x), XM", dict(sl_atr_mult=2.5, use_be=False, enable_pyr=True, include_swaps=True)),
        ("HardSL 3.0x,  No-BE, +Pyr(3x), SF", dict(sl_atr_mult=3.0, use_be=False, enable_pyr=True, include_swaps=False)),
    ]
    for label, kw in cases:
        r_h = run_single_asset_stateful("GOLD", specs["GOLD"], "H1", 100, 50, "2020-01-01", "2024-12-31", **kw)
        r_5 = run_single_asset_stateful("GOLD", specs["GOLD"], "H1", 100, 50, "2025-01-01", "2025-12-31", **kw)
        r_6 = run_single_asset_stateful("GOLD", specs["GOLD"], "H1", 100, 50, "2026-01-08", "2026-11-23", **kw)
        print(
            f"{label:34s} | 20-24: {r_h['cagr']:+5.1f}% SR={r_h['sr']:+4.2f} DD={r_h['dd']:5.1f}% "
            f"| 2025: {r_5['cagr']:+5.1f}% SR={r_5['sr']:+4.2f} | 2026: {r_6['cagr']:+5.1f}% SR={r_6['sr']:+4.2f}"
        )


if __name__ == "__main__":
    main()
