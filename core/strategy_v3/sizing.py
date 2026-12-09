"""Position sizing and portfolio risk rules (spec section 5)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskConfigV3:
    vol_target: float = 0.10          # annualised portfolio volatility target
    leverage_cap: float = 2.5         # max |notional| / equity
    risk_per_trade_cap: float = 0.0175  # max loss at the emergency stop, fraction of equity
    stop_atr_mult: float = 3.0        # emergency server-side stop distance in daily ATRs
    rebalance_band: float = 0.25      # trade only if |target - current| > 25% of |current|
    dd_half: float = -0.10            # drawdown from peak_base -> half size
    dd_freeze: float = -0.15          # drawdown from peak_base -> freeze (reduce/close only)
    freeze_days: int = 20             # trading days frozen; then peak_base resets (spec appendix B)
    dd_halt: float = -0.20            # drawdown from the all-time peak -> flatten and stop for good
    cooldown_days_after_stop: int = 1


def target_weight(signal: float, sigma_ann: float, atr: float, price: float, cfg: RiskConfigV3) -> float:
    """Signed notional/equity: volatility-targeted, then capped by leverage and risk-per-trade."""
    if signal == 0 or not all(math.isfinite(x) and x > 0 for x in (sigma_ann, atr, price)):
        return 0.0
    mag = min(cfg.leverage_cap, cfg.vol_target / sigma_ann) * abs(signal)
    stop_frac = cfg.stop_atr_mult * atr / price
    mag = min(mag, cfg.risk_per_trade_cap / stop_frac)
    return math.copysign(mag, signal)


class DrawdownController:
    """Portfolio drawdown state machine (spec appendix B).

    NORMAL -> HALF at -10% from peak_base -> FREEZE at -15% from peak_base for
    `freeze_days` trading days, after which peak_base is reset to current equity
    (unlock). HALT at -20% from the all-time peak is permanent until a human resets it.
    """

    def __init__(self, cfg: RiskConfigV3, equity: float):
        self.cfg = cfg
        self.peak_all = equity
        self.peak_base = equity
        self.freeze_days_left = 0
        self.halted = False

    def to_state(self) -> dict:
        return {"peak_all": self.peak_all, "peak_base": self.peak_base,
                "freeze_days_left": self.freeze_days_left, "halted": self.halted}

    @classmethod
    def from_state(cls, cfg: RiskConfigV3, state: dict | None, equity: float) -> "DrawdownController":
        ctl = cls(cfg, equity)
        if state:
            ctl.peak_all = float(state.get("peak_all", equity))
            ctl.peak_base = float(state.get("peak_base", equity))
            ctl.freeze_days_left = int(state.get("freeze_days_left", 0))
            ctl.halted = bool(state.get("halted", False))
        return ctl

    def update(self, equity: float, new_trading_day: bool) -> str:
        """Call once per bar after marking equity. Returns NORMAL | HALF | FREEZE | HALT."""
        self.peak_all = max(self.peak_all, equity)
        self.peak_base = max(self.peak_base, equity)
        if self.halted or equity / self.peak_all - 1.0 <= self.cfg.dd_halt:
            self.halted = True
            return "HALT"
        if self.freeze_days_left > 0:
            if new_trading_day:
                self.freeze_days_left -= 1
            if self.freeze_days_left > 0:
                return "FREEZE"
            self.peak_base = equity  # unlock
        dd_base = equity / self.peak_base - 1.0
        if dd_base <= self.cfg.dd_freeze:
            self.freeze_days_left = self.cfg.freeze_days
            return "FREEZE"
        return "HALF" if dd_base <= self.cfg.dd_half else "NORMAL"


def apply_dd_mode(w_target: float, w_current: float, mode: str) -> float:
    """Constrain a target weight by the drawdown mode."""
    if mode == "HALT":
        return 0.0
    if mode == "NORMAL":
        return w_target
    w = w_target * 0.5
    if mode == "FREEZE":
        same_side = w_current != 0 and w != 0 and math.copysign(1, w) == math.copysign(1, w_current)
        if not same_side:
            return 0.0  # no new or reversed positions; reduce/close only
        if abs(w) > abs(w_current):
            return w_current
    return w


def needs_rebalance(w_target: float, w_current: float, cfg: RiskConfigV3) -> bool:
    if w_current == 0.0 or w_target == 0.0:
        return w_current != w_target
    if math.copysign(1, w_target) != math.copysign(1, w_current):
        return True
    return abs(w_target - w_current) > cfg.rebalance_band * abs(w_current)
