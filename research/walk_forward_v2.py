"""v2 strategy research: scale-free features + EV regression + purged walk-forward.

Protocol (fixed BEFORE looking at the hold-out):
1. Development period = first 60% of bars (2022-07 -> 2025-01). Hold-out = last 40%.
2. A small, pre-registered grid of exit rules x EV margins (N_TRIALS configs).
3. Each config is scored ONLY on an expanding, purged walk-forward inside the
   development period (4 test folds). Training rows whose trade would still be open
   at the start of a test fold are purged, plus a 1-day embargo.
4. The config with the best inner score is retrained on the whole development period
   and evaluated ONCE on the hold-out. The Deflated Sharpe Ratio accounts for the
   N_TRIALS configs that were tried.

Model: two LightGBM regressors estimate E[R | x] for a long and a short trade
(MSE loss -> conditional mean = expected value). Trade the side with the larger
predicted EV only if it exceeds the margin; otherwise stay flat.

Usage:
    python -m research.walk_forward_v2
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.quant_math.scale_free_features import FEATURE_COLUMNS_V2, LOOKBACK_BARS, compute_scale_free_features  # noqa: E402
from research.features import CACHE_DIR, load_bars  # noqa: E402
from research.outcomes import trades_from_sides  # noqa: E402
from research.simulator import ExitRules, sequential_book, simulate_trade  # noqa: E402
from research.stats import compounded_equity, deflated_sharpe, trade_summary  # noqa: E402

DEV_FRACTION = 0.60
EMBARGO_BARS = 96
INNER_FOLDS = 4
RESULTS_FILE = CACHE_DIR / "walk_forward_v2.json"

NO_MGMT = dict(be_trigger_r=np.inf, trail_start_r=np.inf, lock_trigger_r=np.inf)
EXIT_GRID = {
    "sl1.0_tp1.5_1d": (1.0, ExitRules(tp_r_base=1.5, max_hold_bars=96, **NO_MGMT)),
    "sl1.0_tp3.0_1d": (1.0, ExitRules(tp_r_base=3.0, max_hold_bars=96, **NO_MGMT)),
    "sl2.0_tp1.5_1d": (2.0, ExitRules(tp_r_base=1.5, max_hold_bars=96, **NO_MGMT)),
    "sl2.0_tp3.0_1d": (2.0, ExitRules(tp_r_base=3.0, max_hold_bars=96, **NO_MGMT)),
    "sl1.5_livemgmt": (1.5, ExitRules(tp_r_base=5.0, be_buffer_r=0.05, max_hold_bars=960)),
    "sl2.5_livemgmt": (2.5, ExitRules(tp_r_base=5.0, be_buffer_r=0.05, max_hold_bars=960)),
}
MARGINS = (0.05, 0.15)
N_TRIALS = len(EXIT_GRID) * len(MARGINS)

LGB_PARAMS = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=400,
    subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
    random_state=42, verbose=-1, n_jobs=4,
)


def build_dataset() -> pd.DataFrame:
    bars = load_bars()
    feats = compute_scale_free_features(bars)
    ds = bars[["time", "open", "high", "low", "close", "spread"]].join(feats)
    ds = ds.iloc[LOOKBACK_BARS:].dropna(subset=FEATURE_COLUMNS_V2 + ["atr"])
    return ds


def _outcomes_for(args) -> tuple[str, pd.DataFrame]:
    name, sl_mult, rules, ds = args
    o, h, l, c, s = (ds[k].to_numpy(float) for k in ("open", "high", "low", "close", "spread"))
    atr = ds["atr"].to_numpy(float)
    rows = []
    for i in range(len(ds)):
        sl = sl_mult * atr[i]
        tp = rules.tp_r_base * sl
        rec = {"bar": ds.index[i], "sl_dist": sl}
        for side, tag in ((1, "long"), (-1, "short")):
            pnl, ex, reason = simulate_trade(side, i, sl, tp, o, h, l, c, s, rules)
            rec[f"{tag}_r"] = pnl / sl if np.isfinite(pnl) else np.nan
            rec[f"{tag}_exit_bar"] = ds.index[ex]
            rec[f"{tag}_reason"] = reason
        rows.append(rec)
    return name, pd.DataFrame(rows).set_index("bar")


def fit_ev_models(x: np.ndarray, y_long: np.ndarray, y_short: np.ndarray):
    import lightgbm as lgb
    m_long = lgb.LGBMRegressor(**LGB_PARAMS).fit(x, y_long)
    m_short = lgb.LGBMRegressor(**LGB_PARAMS).fit(x, y_short)
    return m_long, m_short


def decide_sides(ev_long: np.ndarray, ev_short: np.ndarray, margin: float, index) -> pd.Series:
    best = np.maximum(ev_long, ev_short)
    side = np.where(ev_long >= ev_short, 1, -1)
    return pd.Series(np.where(best > margin, side, 0), index=index)


def purged_train_index(ds: pd.DataFrame, out: pd.DataFrame, train_end_bar: int, test_start_bar: int) -> pd.Index:
    """Rows before train_end whose BOTH trades closed before test_start - embargo."""
    cand = ds.index[ds.index < train_end_bar]
    o = out.loc[cand]
    ok = (o["long_exit_bar"] < test_start_bar - EMBARGO_BARS) & (o["short_exit_bar"] < test_start_bar - EMBARGO_BARS)
    ok &= o["long_r"].notna() & o["short_r"].notna()
    return cand[ok.to_numpy()]


def run_period(ds, out, train_idx, test_idx, margin):
    x_tr = ds.loc[train_idx, FEATURE_COLUMNS_V2].to_numpy(float)
    m_long, m_short = fit_ev_models(x_tr, out.loc[train_idx, "long_r"].to_numpy(), out.loc[train_idx, "short_r"].to_numpy())
    x_te = ds.loc[test_idx, FEATURE_COLUMNS_V2].to_numpy(float)
    sides = decide_sides(m_long.predict(x_te), m_short.predict(x_te), margin, test_idx)
    return sides, (m_long, m_short)


def main() -> dict:
    t0 = time.time()
    ds = build_dataset()
    cut = ds.index[int(len(ds) * DEV_FRACTION)]
    dev_idx = ds.index[ds.index < cut]
    hold_idx = ds.index[ds.index >= cut]
    print(f"Dataset {len(ds):,} bars | dev -> {ds.loc[cut, 'time']} | hold-out {len(hold_idx):,} bars")

    with ProcessPoolExecutor(max_workers=len(EXIT_GRID)) as pool:
        outcomes = dict(pool.map(_outcomes_for, [(n, k, r, ds) for n, (k, r) in EXIT_GRID.items()]))
    print(f"Outcomes simulated in {time.time() - t0:.0f}s")

    # ---------------- Inner purged walk-forward (development period only) ----------------
    edges = np.linspace(int(len(dev_idx) * 0.4), len(dev_idx), INNER_FOLDS + 1).astype(int)
    inner = {}
    for name in EXIT_GRID:
        out = outcomes[name]
        for margin in MARGINS:
            fold_trades = []
            for a, b in zip(edges[:-1], edges[1:]):
                test_idx = dev_idx[a:b]
                train_idx = purged_train_index(ds, out, test_idx[0], test_idx[0])
                sides, _ = run_period(ds, out, train_idx, test_idx, margin)
                fold_trades.append(sequential_book(trades_from_sides(ds, out, sides)))
            tr = pd.concat(fold_trades) if fold_trades else pd.DataFrame()
            s = trade_summary(tr, n_trials=N_TRIALS, label=f"{name} m={margin}")
            inner[f"{name}|{margin}"] = s
            print("inner", json.dumps(s, default=str))

    def score(s):  # require enough trades for the estimate to mean anything
        return s.get("sharpe_ann_daily", -9) if s.get("n", 0) >= 100 and s["sharpe_ann_daily"] == s["sharpe_ann_daily"] else -9

    best_key = max(inner, key=lambda k: score(inner[k]))
    best_name, best_margin = best_key.split("|")[0], float(best_key.split("|")[1])
    sr_values = [v["sharpe_ann_daily"] / np.sqrt(252) for v in inner.values() if v.get("n", 0) >= 100]
    sr_var = float(np.var(sr_values, ddof=1)) if len(sr_values) > 1 else None
    print(f"Selected on development data: {best_key}")

    # ---------------- Single hold-out evaluation ----------------
    out = outcomes[best_name]
    train_idx = purged_train_index(ds, out, hold_idx[0], hold_idx[0])
    sides, (m_long, m_short) = run_period(ds, out, train_idx, hold_idx, best_margin)
    all_tr = trades_from_sides(ds, out, sides)
    book = sequential_book(all_tr)
    hold = trade_summary(book, n_trials=N_TRIALS, label=f"HOLD-OUT {best_key}")
    daily = book.set_index(pd.to_datetime(book["time"]))["r"].resample("D").sum()
    hold["dsr_daily_vs_trials"] = round(deflated_sharpe(daily[daily.index.dayofweek < 5].to_numpy(), N_TRIALS, sr_var), 4)
    hold["equity_1pct"] = compounded_equity(book, 0.01)
    hold["equity_2pct"] = compounded_equity(book, 0.02)
    hold["exit_mix"] = book["exit_reason"].value_counts(normalize=True).round(3).to_dict()
    hold["long_share"] = round(float((book["side"] == 1).mean()), 3) if len(book) else None

    # Baselines on the same hold-out bars with the same exits
    rng = np.random.default_rng(5)
    bars = book.index
    lr, sr_ = out.loc[bars, "long_r"].to_numpy(), out.loc[bars, "short_r"].to_numpy()
    sims = np.where(rng.integers(0, 2, size=(2000, len(bars))).astype(bool), lr, sr_).mean(1)
    hold["baseline_random_dir_mean_r"] = round(float(sims.mean()), 4)
    hold["p_value_vs_random_dir"] = round(float((sims >= book["r"].mean()).mean()), 4)
    hold["baseline_always_long_same_bars_r"] = round(float(np.nanmean(lr)), 4)
    all_long = sequential_book(trades_from_sides(ds, out, pd.Series(1, index=hold_idx)))
    hold["baseline_always_long_book"] = trade_summary(all_long, label="always-long book")

    # Cost sensitivity: +$0.10 slippage per side on the selected config
    k, rules = EXIT_GRID[best_name]
    _, out_slip = _outcomes_for((best_name, k, replace(rules, slippage=0.10), ds))
    book_slip = sequential_book(trades_from_sides(ds, out_slip, sides))
    hold["with_0.10_slippage"] = trade_summary(book_slip, n_trials=N_TRIALS, label="+$0.10 slippage/side")

    # Feature importance (gain) for interpretability
    imp = pd.Series(m_long.booster_.feature_importance("gain") + m_short.booster_.feature_importance("gain"),
                    index=FEATURE_COLUMNS_V2).sort_values(ascending=False)
    res = {
        "protocol": {"dev_end": str(ds.loc[cut, "time"]), "n_trials": N_TRIALS, "inner_folds": INNER_FOLDS,
                     "embargo_bars": EMBARGO_BARS, "selected": best_key,
                     "exit_rules": {k_: (v[0], {kk: (str(vv) if isinstance(vv, float) and not np.isfinite(vv) else vv)
                                                for kk, vv in asdict(v[1]).items()}) for k_, v in EXIT_GRID.items()}},
        "inner_walk_forward": inner,
        "hold_out": hold,
        "feature_importance_gain": (imp / imp.sum()).round(4).to_dict(),
    }
    RESULTS_FILE.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print("HOLD-OUT", json.dumps(hold, default=str, indent=1))
    print(f"Done in {time.time() - t0:.0f}s")
    return res


if __name__ == "__main__":
    main()
