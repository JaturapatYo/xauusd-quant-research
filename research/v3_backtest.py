"""Portfolio backtester for the v3 swing/trend spec (docs/V3_SWING_SPEC_PREREGISTRATION_TH.md).

Mechanics per bar i (bars are whatever the H4 file holds: daily before 2013, H4 after):
  1. Pending order from the previous close fills at open[i] (cost $0.275/oz per side).
     A new emergency stop is set 3 x daily ATR from that fill.
  2. Stop check on the bar's range (worst case; a gap fills at the open).
  3. Swap is charged when the next bar is on a new server date (x3 after Wednesday).
  4. Equity is marked at close[i]; drawdown rules and the signal decide the next order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from core.strategy_v3.signals import compute_signals, daily_from_bars, daily_indicators
from core.strategy_v3.sizing import DrawdownController, RiskConfigV3, apply_dd_mode, needs_rebalance, target_weight

ROOT = Path(__file__).resolve().parent.parent
H4_FILE = ROOT / "data" / "history" / "GOLD_H4.csv"
D1_FILE = ROOT / "data" / "history" / "GOLD_D1.csv"


@dataclass(frozen=True)
class CostModel:
    per_side_per_oz: float = 0.275          # 17.5 pts half-spread + 10 pts slippage
    swap_long_frac: float = -0.8383 / 4164.77   # per night, fraction of notional
    swap_short_frac: float = 0.2064 / 4164.77
    triple_swap_weekday: int = 2             # Wednesday (Python weekday)


@dataclass
class BacktestResult:
    daily_equity: pd.Series
    trades: pd.DataFrame
    stats: dict = field(default_factory=dict)


def load_market() -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = pd.read_csv(H4_FILE, parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    daily = pd.read_csv(D1_FILE, parse_dates=["time"]).sort_values("time")
    daily = daily.set_index(daily["time"].dt.normalize())[["open", "high", "low", "close"]]
    return bars, daily


def prepare(bars: pd.DataFrame, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach S1..S9, sigma and ATR to every bar (causal)."""
    daily = daily if daily is not None else daily_from_bars(bars)
    sig = compute_signals(bars, daily_indicators(daily))
    return bars.join(sig)


def run_backtest(
    data: pd.DataFrame, strategy: str, start: str, end: str,
    cfg: RiskConfigV3 = RiskConfigV3(), costs: CostModel = CostModel(),
    capital: float = 10_000.0, lot_oz: float | None = None,
) -> BacktestResult:
    """Simulate one strategy from a flat start on [start, end]."""
    t = pd.to_datetime(data["time"])
    w = data[(t >= pd.Timestamp(start)) & (t < pd.Timestamp(end) + pd.Timedelta(days=1))]
    o, h, l, c = (w[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sig = w[strategy].to_numpy(float)
    sigma, atr = w["sigma_ann"].to_numpy(float), w["atr"].to_numpy(float)
    dates = pd.to_datetime(w["time"]).dt.normalize().to_numpy()
    weekday = pd.to_datetime(w["time"]).dt.weekday.to_numpy()
    n = len(w)

    cash, u = capital, 0.0
    ddc = DrawdownController(cfg, capital)
    mode_bars: dict[str, int] = {}
    pending: float | None = None
    pending_atr = np.nan
    stop = np.nan
    cooldown_date = None
    trades, eq_by_date = [], {}
    tot_cost = tot_swap = 0.0
    n_stops = 0

    def units_for(weight: float, equity: float, price: float) -> float:
        raw = weight * equity / price
        if lot_oz:
            return float(np.sign(raw) * np.floor(abs(raw) / lot_oz) * lot_oz)
        return raw

    for i in range(n):
        # 1. execute pending order at the open
        if pending is not None and pending != u:
            trade = pending - u
            fee = abs(trade) * costs.per_side_per_oz
            cash -= trade * o[i] + fee
            tot_cost += fee
            trades.append({"time": w["time"].iloc[i], "units": trade, "price": o[i], "cost": fee, "reason": "SIGNAL"})
            u = pending
            stop = (o[i] - np.sign(u) * cfg.stop_atr_mult * pending_atr) if u != 0 else np.nan
        pending = None

        # 2. emergency stop on the bar's range
        if u != 0 and np.isfinite(stop):
            hit = (u > 0 and l[i] <= stop) or (u < 0 and h[i] >= stop)
            if hit:
                fill = min(o[i], stop) if u > 0 else max(o[i], stop)
                fee = abs(u) * costs.per_side_per_oz
                cash += u * fill - fee
                tot_cost += fee
                trades.append({"time": w["time"].iloc[i], "units": -u, "price": fill, "cost": fee, "reason": "STOP"})
                u, stop, n_stops = 0.0, np.nan, n_stops + 1
                cooldown_date = dates[i]

        # 3. swap at the server rollover after this bar
        if u != 0 and i + 1 < n and dates[i + 1] > dates[i]:
            nights = 3 if weekday[i] == costs.triple_swap_weekday else 1
            rate = costs.swap_long_frac if u > 0 else costs.swap_short_frac
            sw = abs(u) * c[i] * rate * nights
            cash += sw
            tot_swap += sw

        # 4. mark to market, drawdown rules, next decision
        equity = cash + u * c[i]
        eq_by_date[dates[i]] = equity
        mode = ddc.update(equity, new_trading_day=(i == 0 or dates[i] != dates[i - 1]))
        mode_bars[mode] = mode_bars.get(mode, 0) + 1
        if i + 1 >= n:
            break
        w_cur = u * c[i] / equity if equity > 0 else 0.0
        w_tgt = target_weight(sig[i], sigma[i], atr[i], c[i], cfg)
        w_tgt = apply_dd_mode(w_tgt, w_cur, mode)
        if cooldown_date is not None and dates[i] <= cooldown_date and u == 0:
            w_tgt = 0.0
        if needs_rebalance(w_tgt, w_cur, cfg):
            pending = units_for(w_tgt, equity, c[i])
            pending_atr = atr[i]

    daily_eq = pd.Series(eq_by_date).sort_index()
    daily_eq.index = pd.to_datetime(daily_eq.index)
    tr = pd.DataFrame(trades)
    res = BacktestResult(daily_eq, tr)
    res.stats = {
        "n_orders": int(len(tr)), "n_stops": n_stops, "halted": ddc.halted,
        "dd_mode_share": {k: round(v / max(1, n), 3) for k, v in sorted(mode_bars.items())},
        "total_cost_pct_of_capital": round(100 * tot_cost / capital, 2),
        "total_swap_pct_of_capital": round(100 * tot_swap / capital, 2),
        "final_equity": round(float(daily_eq.iloc[-1]), 2) if len(daily_eq) else capital,
    }
    return res
