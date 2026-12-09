"""Head-to-Head Empirical Comparison: Intraday Zero-Swap Multi-Order Stacking vs C3 Swing (XM Real Data).

Evaluates strictly on the EXACT SAME 4.2-year real XM MT5 window (2022-09-15 .. 2026-11-23)
using real M15 bars (99,900 bars with actual bar-by-bar XM spreads!) and H1/H4/D1 bars,
exact $1,000 initial equity, 1:1000 leverage, vol_step=0.001, Hard SL (SL-first), and realistic slippage.

Tracks BOTH Total Swap Paid AND Total Spread+Slippage Paid so we directly measure:
"How much Swap do you save by closing flat before rollover vs how much extra Spread do you pay by firing intraday orders?"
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
VAULT = ROOT / "data" / "research" / "blind_vault"
MULTI = ROOT / "data" / "multi_asset"
OUT_JSON = MULTI / "intraday_vs_swing_audit.json"

import sys
sys.path.insert(0, str(ROOT / "scripts"))
import research_calmar_gt1 as rc


def load_full_gold_m15() -> pd.DataFrame:
    """Load real MT5 GOLD M15 data (2022-08-31 .. 2026-11-23) from vaults + check coverage."""
    parts = []
    for sub in ["vault_train", "vault_val", "vault_holdout"]:
        p = VAULT / sub / "GOLD_M15_LIVE.csv.gz"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df


def compute_indicators_m15(m15: pd.DataFrame, h1: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    df = m15.copy()
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    df["atr14"] = rc.atr_wilder(df, 14)
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["rsi14"] = rc.rsi_wilder(c, 14)
    df["adx14"] = rc.adx_wilder(df, 14)
    df["hh20"] = h.rolling(20, min_periods=20).max().shift(1)
    df["ll20"] = l.rolling(20, min_periods=20).min().shift(1)
    df["hh40"] = h.rolling(40, min_periods=40).max().shift(1)
    df["ll40"] = l.rolling(40, min_periods=40).min().shift(1)

    # Session date and Asia Opening Range (00:00 .. 07:45 server time) strictly causal!
    df["date"] = df["time"].dt.normalize()
    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute

    # Daily open (first bar of each server day)
    day_open = df.groupby("date")["open"].transform("first").astype(float)
    df["day_open"] = day_open

    # Asia session high/low (hours 0..7), computed ONLY from bars with hour < 8 -> available strictly from 08:00 onward
    asia = df[df["hour"] < 8].groupby("date").agg(asia_hi=("high", "max"), asia_lo=("low", "min")).reset_index()
    df = df.merge(asia, on="date", how="left")

    # Merge strictly closed H1 trend & ADX
    h1c = h1.copy()
    h1c["ema20_h1"] = h1c["close"].ewm(span=20, adjust=False).mean()
    h1c["ema50_h1"] = h1c["close"].ewm(span=50, adjust=False).mean()
    h1c["adx_h1"] = rc.adx_wilder(h1c, 14)
    h1c["h1_dir"] = np.where(h1c["ema20_h1"] > h1c["ema50_h1"], 1, -1)
    h1c["close_time"] = h1c["time"] + pd.Timedelta(hours=1)
    m_h1 = pd.merge_asof(
        df[["time"]].sort_values("time"),
        h1c[["close_time", "h1_dir", "adx_h1"]].sort_values("close_time"),
        left_on="time", right_on="close_time", direction="backward",
    )
    df["h1_dir"] = m_h1["h1_dir"].fillna(0).astype(int).to_numpy()
    df["adx_h1"] = m_h1["adx_h1"].fillna(0.0).to_numpy()

    # Merge strictly closed D1 EMA50 regime
    d1c = d1.copy()
    d1c["ema50_d1"] = d1c["close"].ewm(span=50, adjust=False).mean()
    d1c["d1_dir"] = np.where(d1c["close"] > d1c["ema50_d1"], 1, -1)
    d1c["close_time"] = d1c["time"] + pd.Timedelta(days=1)
    m_d1 = pd.merge_asof(
        df[["time"]].sort_values("time"),
        d1c[["close_time", "d1_dir"]].sort_values("close_time"),
        left_on="time", right_on="close_time", direction="backward",
    )
    df["d1_dir"] = m_d1["d1_dir"].fillna(0).astype(int).to_numpy()

    # Shift all M15 features by 1 so row i uses strictly closed bar i-1 to trade at open[i]!
    for col in ["close", "atr14", "ema20", "ema50", "rsi14", "adx14", "hh20", "ll20", "hh40", "ll40"]:
        df[col + "_p"] = df[col].shift(1)
    return df


def sim_intraday_gold(
    df: pd.DataFrame,
    spec: rc.SymbolSpec,
    mode: str,
    start: str = "2022-09-15",
    end: str = "2026-11-23",
    initial_eq: float = 1000.0,
    leverage: float = 1000.0,
    risk_base: float = 0.015,
    max_stack: int = 3,
    max_open_risk_pct: float = 0.060,
    slip_mult: float = 0.25,
    flat_hour: int = 21,  # Close ALL trades at 21:45 server time -> 0 swap!
) -> Dict[str, Any]:
    sub = df[(df["time"] >= pd.Timestamp(start)) & (df["time"] <= pd.Timestamp(end))].reset_index(drop=True)
    bal = initial_eq
    peak = initial_eq
    max_dd = 0.0
    positions: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    daily_eq: Dict[pd.Timestamp, float] = {}
    total_spread_cost = 0.0
    total_slip_cost = 0.0
    last_entry_bar_idx = -999
    orb_traded_today = False
    cur_date = None

    for i, row in enumerate(sub.itertuples(index=False)):
        ts = row.time
        d = ts.normalize()
        if d != cur_date:
            cur_date = d
            orb_traded_today = False

        o, h, l, c = float(row.open), float(row.high), float(row.low), float(row.close)
        sp_px = max(float(row.spread), 1.0) * spec.point
        slip = sp_px * slip_mult
        hr, mn = int(row.hour), int(row.minute)
        atr = float(row.atr14_p) if not math.isnan(row.atr14_p) else 0.0
        cp = float(row.close_p) if not math.isnan(row.close_p) else 0.0

        def cur_eq_val(px: float) -> float:
            eq = bal
            for p in positions:
                eq += p["side"] * (px - p["entry"]) * p["lots"] * spec.contract_size
            return eq

        def open_net_risk() -> float:
            r = 0.0
            for p in positions:
                adv = (p["entry"] - p["sl"]) if p["side"] > 0 else (p["sl"] - p["entry"])
                if adv > 0:
                    r += adv * p["lots"] * spec.contract_size
            return r

        def close_p(p: Dict[str, Any], raw_px: float, reason: str) -> None:
            nonlocal bal, total_spread_cost, total_slip_cost
            fill = (raw_px - slip) if p["side"] > 0 else (raw_px + sp_px + slip)
            net = p["side"] * (fill - p["entry"]) * p["lots"] * spec.contract_size
            # Track exact round-trip friction (1x full spread + 2x slip)
            total_spread_cost += sp_px * p["lots"] * spec.contract_size
            total_slip_cost += (2.0 * slip) * p["lots"] * spec.contract_size
            bal += net
            trades.append({"net": net, "r": net / max(1e-6, p["risk_usd"]), "reason": reason, "date": str(d.date())})

        # 0. Forced Flat BEFORE Overnight Swap Rollover (21:45+ server time -> ZERO SWAP!)
        if hr > flat_hour or (hr == flat_hour and mn >= 45):
            if positions:
                for p in list(positions):
                    close_p(p, o, "EOD_FLAT")
                positions.clear()
            eq_c = cur_eq_val(c)
            peak = max(peak, eq_c)
            max_dd = max(max_dd, (peak - eq_c) / peak if peak > 0 else 0.0)
            daily_eq[d] = eq_c
            continue

        # 1. Generate Signal & Confidence [0.0 .. 1.0] (strictly causal from closed bar i-1)
        sig = 0
        conf = 0.0
        sl_mult = 2.0
        tp_mult = 0.0  # 0 = trail/EOD

        if atr > 0 and cp > 0 and (hr >= 7 and hr < flat_hour):
            e20, e50 = float(row.ema20_p), float(row.ema50_p)
            rsi = float(row.rsi14_p) if not math.isnan(row.rsi14_p) else 50.0
            adx = float(row.adx14_p) if not math.isnan(row.adx14_p) else 0.0
            h1_d, d1_d = int(row.h1_dir), int(row.d1_dir)
            adx_h1 = float(row.adx_h1)
            day_open = float(row.day_open)

            # Confidence score (0.5 to 1.0) based on MTF trend alignment + ADX + intraday direction
            def calc_conf(direction: int) -> float:
                score = 0.40
                if h1_d == direction:
                    score += 0.25
                if d1_d == direction:
                    score += 0.20
                if adx_h1 >= 22.0:
                    score += 0.15
                return min(1.0, score)

            if mode == "I1_M15_STACK_MOMENTUM":
                # Rapid-fire momentum stacking in trend direction every >= 4 bars (1h) up to max_stack
                if not math.isnan(row.hh20_p):
                    if cp > float(row.hh20_p) and e20 > e50 and h1_d == 1:
                        sig = 1
                        conf = calc_conf(1)
                    elif cp < float(row.ll20_p) and e20 < e50 and h1_d == -1:
                        sig = -1
                        conf = calc_conf(-1)
                sl_mult = 2.0

            elif mode == "I2_LONDON_NY_ORB":
                # Classic Opening Range Breakout: break Asia range after 08:00, trade once/day with H1/D1 conf
                if hr >= 8 and not orb_traded_today and not math.isnan(row.asia_hi):
                    if cp > float(row.asia_hi) and cp > day_open:
                        sig = 1
                        conf = calc_conf(1)
                    elif cp < float(row.asia_lo) and cp < day_open:
                        sig = -1
                        conf = calc_conf(-1)
                sl_mult = 2.0

            elif mode == "I3_M15_PULLBACK_STACK":
                # Stack trades on M15 pullbacks inside strong H1+D1 trend
                if h1_d == 1 and d1_d == 1 and adx_h1 >= 22.0 and cp > e50 and rsi < 45.0 and cp >= e20 - 0.5 * atr:
                    sig = 1
                    conf = calc_conf(1)
                elif h1_d == -1 and d1_d == -1 and adx_h1 >= 22.0 and cp < e50 and rsi > 55.0 and cp <= e20 + 0.5 * atr:
                    sig = -1
                    conf = calc_conf(-1)
                sl_mult = 1.8
                tp_mult = 3.0

            elif mode == "I4_M15_CONF_STACK_TIGHT":
                # High-confidence M15 breakout stacking (only when H1==D1 & spread <= 40 pts & cooldown 2 bars)
                if float(row.spread) <= 40.0 and not math.isnan(row.hh40_p):
                    if cp > float(row.hh40_p) and h1_d == 1 and d1_d == 1 and cp > day_open:
                        sig = 1
                        conf = calc_conf(1)
                    elif cp < float(row.ll40_p) and h1_d == -1 and d1_d == -1 and cp < day_open:
                        sig = -1
                        conf = calc_conf(-1)
                sl_mult = 2.0

            elif mode == "I5_M15_SNIPER_1SHOT":
                # High-confidence intraday sniper (max 1 order at a time, D1+H1 aligned, spread <= 35 pts, TP 3R or EOD)
                if not positions and float(row.spread) <= 35.0 and not math.isnan(row.hh40_p):
                    if cp > float(row.hh40_p) and h1_d == 1 and d1_d == 1 and adx >= 20.0:
                        sig = 1
                        conf = calc_conf(1)
                    elif cp < float(row.ll40_p) and h1_d == -1 and d1_d == -1 and adx >= 20.0:
                        sig = -1
                        conf = calc_conf(-1)
                sl_mult = 2.0

        # 2. Entry / Stacking at OPEN (reverse if opposite signal appears)
        if sig != 0 and bal > 50.0:
            # If opposite direction open, close first
            if positions and positions[0]["side"] != sig:
                for p in list(positions):
                    close_p(p, o, "REV_EXIT")
                positions.clear()

            min_gap = 4 if "STACK" in mode else 1
            can_add = (len(positions) < max_stack) and ((i - last_entry_bar_idx) >= min_gap)
            # For stacking beyond 1st order, require existing order to be in profit or BE-safe
            if len(positions) >= 1:
                last_p = positions[-1]
                in_favor = (o - last_p["entry"]) if sig > 0 else (last_p["entry"] - o)
                if in_favor < 0.5 * last_p["atr"]:
                    can_add = False

            if can_add:
                eq_now = cur_eq_val(o)
                dd_now = (peak - eq_now) / peak if peak > 0 else 0.0
                dd_mult = 0.5 if dd_now >= 0.12 else 1.0
                # Scale risk by confidence [0.6x .. 1.25x]
                conf_mult = 0.5 + 0.75 * conf
                eff_risk_pct = risk_base * conf_mult * dd_mult
                stop_dist = max(sl_mult * atr, sp_px * 3.0)
                entry_fill = (o + sp_px + slip) if sig > 0 else (o - slip)
                rpl = stop_dist * spec.contract_size
                raw_lots = (eq_now * eff_risk_pct) / rpl
                lots = round(math.floor(round(raw_lots / spec.volume_step, 8)) * spec.volume_step, 3)
                if lots < spec.volume_min:
                    if spec.volume_min * rpl <= eq_now * 0.035:
                        lots = spec.volume_min
                    else:
                        lots = 0.0
                if lots >= spec.volume_min:
                    r_usd = lots * rpl
                    if (open_net_risk() + r_usd) <= eq_now * max_open_risk_pct:
                        init_sl = entry_fill - stop_dist if sig > 0 else entry_fill + stop_dist
                        tp = (entry_fill + tp_mult * atr if sig > 0 else entry_fill - tp_mult * atr) if tp_mult > 0 else 0.0
                        positions.append({
                            "side": sig, "lots": min(spec.volume_max, lots), "entry": entry_fill,
                            "init_sl": init_sl, "sl": init_sl, "tp": tp, "atr": atr,
                            "risk_usd": r_usd, "be": False, "best": entry_fill,
                        })
                        last_entry_bar_idx = i
                        if mode == "I2_LONDON_NY_ORB":
                            orb_traded_today = True

        # 3. INTRA-BAR Hard SL First -> TP -> Close BE/Trail
        if positions:
            surv = []
            for p in positions:
                if p["side"] > 0:
                    if o <= p["sl"]:
                        close_p(p, o, "SL_GAP")
                        continue
                    if l <= p["sl"]:
                        close_p(p, p["sl"], "TRAIL_SL" if p["be"] else "HARD_SL")
                        continue
                    if p["tp"] > 0 and h >= p["tp"]:
                        close_p(p, p["tp"], "TP_HIT")
                        continue
                    # Close BE & Trail
                    r_dist = abs(p["entry"] - p["init_sl"])
                    p["best"] = max(p["best"], c)
                    cr = (c - p["entry"]) / max(1e-9, r_dist)
                    if cr >= 1.2:
                        be_sl = p["entry"] + sp_px
                        if be_sl > p["sl"]:
                            p["sl"] = be_sl
                            p["be"] = True
                    if cr >= 2.0 and atr > 0:
                        tr_sl = p["best"] - 1.8 * atr
                        if tr_sl > p["sl"]:
                            p["sl"] = tr_sl
                            p["be"] = True
                else:
                    if (o + sp_px) >= p["sl"]:
                        close_p(p, o, "SL_GAP")
                        continue
                    if (h + sp_px) >= p["sl"]:
                        close_p(p, p["sl"] - sp_px, "TRAIL_SL" if p["be"] else "HARD_SL")
                        continue
                    if p["tp"] > 0 and (l + sp_px) <= p["tp"]:
                        close_p(p, p["tp"] - sp_px, "TP_HIT")
                        continue
                    r_dist = abs(p["entry"] - p["init_sl"])
                    p["best"] = min(p["best"], c + sp_px)
                    cr = (p["entry"] - (c + sp_px)) / max(1e-9, r_dist)
                    if cr >= 1.2:
                        be_sl = p["entry"] - sp_px
                        if be_sl < p["sl"]:
                            p["sl"] = be_sl
                            p["be"] = True
                    if cr >= 2.0 and atr > 0:
                        tr_sl = p["best"] + 1.8 * atr
                        if tr_sl < p["sl"]:
                            p["sl"] = tr_sl
                            p["be"] = True
                surv.append(p)
            positions = surv

        eq_c = cur_eq_val(c)
        peak = max(peak, eq_c)
        max_dd = max(max_dd, (peak - eq_c) / peak if peak > 0 else 0.0)
        daily_eq[d] = eq_c

    # Close remaining
    if positions:
        last_c = float(sub["close"].iloc[-1])
        sp_px = spec.point * 25.0
        for p in list(positions):
            fill = (last_c - sp_px * slip_mult) if p["side"] > 0 else (last_c + sp_px * (1 + slip_mult))
            bal += p["side"] * (fill - p["entry"]) * p["lots"] * spec.contract_size

    eq_s = pd.Series(daily_eq).sort_index()
    rets = eq_s.pct_change().dropna()
    years = max(1e-6, (eq_s.index[-1] - eq_s.index[0]).days / 365.25)
    cagr = (bal / initial_eq) ** (1.0 / years) - 1.0 if bal > 0 else -1.0
    sr = float(rets.mean() / rets.std(ddof=1) * math.sqrt(252)) if len(rets) > 5 and rets.std(ddof=1) > 0 else 0.0
    calmar = cagr / max(1e-6, max_dd)
    tdf = pd.DataFrame(trades)
    pf = float(tdf.loc[tdf["net"] > 0, "net"].sum() / max(1e-6, -tdf.loc[tdf["net"] <= 0, "net"].sum())) if len(tdf) else 0.0
    wr = float((tdf["net"] > 0).mean() * 100.0) if len(tdf) else 0.0
    yearly = {}
    for yr, grp in eq_s.groupby(eq_s.index.year):
        if len(grp) < 5:
            continue
        prev = eq_s[eq_s.index < grp.index[0]]
        base = float(prev.iloc[-1]) if len(prev) else initial_eq
        yearly[int(yr)] = round((float(grp.iloc[-1]) / base - 1.0) * 100.0, 1)

    return {
        "mode": mode,
        "final": round(bal, 2),
        "cagr": round(cagr * 100.0, 1),
        "sr": round(sr, 2),
        "dd": round(-max_dd * 100.0, 1),
        "calmar": round(calmar, 2),
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "trades": len(trades),
        "spread_paid_usd": round(total_spread_cost, 1),
        "slip_paid_usd": round(total_slip_cost, 1),
        "swap_paid_usd": 0.0,
        "yearly": yearly,
    }


def main() -> None:
    manifest = json.loads((MULTI / "multi_asset_manifest.json").read_text(encoding="utf-8"))
    specs = {
        k: rc.SymbolSpec(
            symbol=k, digits=s["digits"], point=s["point"], contract_size=s["contract_size"],
            volume_min=s["volume_min"], volume_max=s["volume_max"], volume_step=s["volume_step"],
            swap_mode=s["swap_mode"], swap_long=s["swap_long"], swap_short=s["swap_short"],
            currency_profit=s["currency_profit"], currency_base=s["currency_base"],
        )
        for k, s in manifest["symbols"].items()
    }

    m15 = load_full_gold_m15()
    h1 = pd.read_csv(MULTI / "GOLD_H1.csv.gz")
    h1["time"] = pd.to_datetime(h1["time"])
    d1 = pd.read_csv(MULTI / "GOLD_D1.csv.gz")
    d1["time"] = pd.to_datetime(d1["time"])

    # Also measure empirical Gold Intraday vs Overnight return decomposition on real XM H1 data (2020-2026)!
    h1_2020 = h1[h1["time"] >= "2020-01-01"].copy()
    h1_2020["date"] = h1_2020["time"].dt.normalize()
    h1_2020["hour"] = h1_2020["time"].dt.hour
    daily_oh = h1_2020.groupby("date").agg(
        d_open=("open", "first"),
        d_close=("close", "last"),
        r21=("close", lambda s: s.iloc[-1]),
    )
    # Approximate intraday (07:00..21:00) vs overnight (21:00..07:00) log return share
    day_7 = h1_2020[h1_2020["hour"] == 7].set_index("date")["open"]
    day_21 = h1_2020[h1_2020["hour"] == 21].set_index("date")["close"]
    joined = pd.DataFrame({"o07": day_7, "c21": day_21}).dropna()
    intraday_log = np.log(joined["c21"] / joined["o07"]).sum()
    overnight_log = np.log(joined["o07"].shift(-1) / joined["c21"]).dropna().sum()
    tot_log = intraday_log + overnight_log
    print("=== EMPIRICAL GOLD RETURN DECOMPOSITION ON REAL XM DATA (2020-2026) ===")
    print(f"  Intraday (07:00-21:00 server): {intraday_log*100:+.1f}% log-ret ({intraday_log/max(1e-9,tot_log)*100:.1f}% of total)")
    print(f"  Overnight (21:00-07:00 server): {overnight_log*100:+.1f}% log-ret ({overnight_log/max(1e-9,tot_log)*100:.1f}% of total)")
    print(f"  M15 median spread = {m15['spread'].median():.1f} pts (${m15['spread'].median()*0.01:.2f}/oz) vs M15 median ATR14 = ${rc.atr_wilder(m15,14).median():.2f}/oz (spread/ATR = {m15['spread'].median()*0.01 / rc.atr_wilder(m15,14).median()*100:.1f}%)")
    print(f"  H1  median spread = {h1_2020['spread'].median():.1f} pts (${h1_2020['spread'].median()*0.01:.2f}/oz) vs H1  median ATR14 = ${rc.atr_wilder(h1_2020,14).median():.2f}/oz (spread/ATR = {h1_2020['spread'].median()*0.01 / rc.atr_wilder(h1_2020,14).median()*100:.1f}%)")

    m15_ind = compute_indicators_m15(m15, h1, d1)

    print("\n=== HEAD-TO-HEAD ON EXACT SAME 4.2-YR XM WINDOW (2022-09-15 .. 2026-11-23, $1,000, 1:1000) ===")
    out = {}
    intraday_modes = [
        ("I1_M15_STACK_MOMENTUM", 3),
        ("I2_LONDON_NY_ORB", 1),
        ("I3_M15_PULLBACK_STACK", 3),
        ("I4_M15_CONF_STACK_TIGHT", 3),
        ("I5_M15_SNIPER_1SHOT", 1),
    ]
    for mode, mstack in intraday_modes:
        r = sim_intraday_gold(m15_ind, specs["GOLD"], mode, max_stack=mstack)
        out[mode] = r
        yr = " ".join(f"{y}:{v:+.0f}%" for y, v in sorted(r["yearly"].items()))
        print(
            f"  {mode:24s} | $1k->${r['final']:7,.0f} | CAGR={r['cagr']:+5.1f}% | DD={r['dd']:5.1f}% | Cal={r['calmar']:4.2f} | "
            f"SR={r['sr']:+5.2f} | WR={r['wr']:4.1f}% | PF={r['pf']:4.2f} | Tr={r['trades']:4d} | "
            f"Spread=${r['spread_paid_usd']:6.0f} Slip=${r['slip_paid_usd']:5.0f} Swap=$0 | {yr}"
        )

    # Compare directly against C3 Swing (XM Swap AND Swap-Free) on the EXACT SAME 2022-09-15..2026-11-23 window!
    dfs_c3 = {
        "GOLD_D1EMA50": rc.load_gold_h1_trend("D1", 50),
        "GBP_MR_RAW": rc.load_h4_mr_on_h1("GBPUSD", None),
    }
    sls_c3 = [
        rc.SleeveCfg("GOLD_D1EMA50", "GOLD", "trend", 0.015, 2.5, be_r=1.5, trail_trigger_r=2.5, trail_atr_mult=2.0, use_regime_filter=True),
        rc.SleeveCfg("GBP_MR_RAW", "GBPUSD", "mr", 0.015, 2.0, be_r=None),
    ]
    sls_gold_only = [sls_c3[0]]

    for label, sls, sw in [
        ("C3_SWING_DUAL_XM_SWAP", sls_c3, True),
        ("C3_SWING_DUAL_SWAPFREE", sls_c3, False),
        ("C3_GOLD_ONLY_XM_SWAP", sls_gold_only, True),
    ]:
        r = rc.simulate(sls, dfs_c3, specs, "2022-09-15", "2026-11-23", include_swaps=sw, dd_half_thresh=0.12)
        out[label] = r
        yr = " ".join(f"{y}:{v:+.0f}%" for y, v in sorted(r["yearly"].items()))
        print(
            f"  {label:24s} | $1k->${r['final']:7,.0f} | CAGR={r['cagr']:+5.1f}% | DD={r['dd_mtm']:5.1f}% | Cal={r['calmar']:4.2f} | "
            f"SR={r['sr']:+5.2f} | WR={r['wr']:4.1f}% | PF={r['pf']:4.2f} | Tr={r['tr']:4d} | p={r['p']:.4f} | {yr}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
