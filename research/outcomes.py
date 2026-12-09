"""Pre-compute the outcome of a LONG and a SHORT trade opened after every bar.

With both outcomes cached, any strategy is just a choice of side per bar, which
makes random-entry baselines and walk-forward experiments cheap and identical in
cost/exit assumptions.

Usage:
    python -m research.outcomes
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.features import CACHE_DIR, load_feature_cache
from research.simulator import ExitRules, live_barriers, simulate_trade

OUTCOME_FILE = CACHE_DIR / "outcomes_live_rules.csv.gz"


def _chunk(args):
    start, stop, rules = args
    feats = load_feature_cache()
    o, h, l, c, s = (feats[k].to_numpy(float) for k in ("open", "high", "low", "close", "spread"))
    rows = []
    for i in range(start, stop):
        row = feats.iloc[i]
        sl_dist, tp_dist = live_barriers(row, rules)
        rec = {"bar": feats.index[i], "sl_dist": sl_dist, "tp_dist": tp_dist}
        for side, tag in ((1, "long"), (-1, "short")):
            pnl, exit_i, reason = simulate_trade(side, i, sl_dist, tp_dist, o, h, l, c, s, rules)
            rec[f"{tag}_r"] = pnl / sl_dist if np.isfinite(pnl) else np.nan
            rec[f"{tag}_exit_bar"] = feats.index[exit_i]
            rec[f"{tag}_reason"] = reason
        rows.append(rec)
    return rows


def build_outcomes(rules: ExitRules = ExitRules(), path=OUTCOME_FILE, n_workers: int | None = None) -> pd.DataFrame:
    feats = load_feature_cache()
    n = len(feats)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 2)
    edges = np.linspace(0, n, n_workers * 4 + 1).astype(int)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for part in pool.map(_chunk, [(a, b, rules) for a, b in zip(edges[:-1], edges[1:])]):
            rows.extend(part)
    out = pd.DataFrame(rows).set_index("bar").sort_index()
    out.to_csv(path, compression="gzip")
    print(f"Simulated {2 * len(out):,} trades in {time.time() - t0:.0f}s -> {path.name}")
    return out


def load_outcomes(path=OUTCOME_FILE) -> pd.DataFrame:
    return pd.read_csv(path, index_col="bar") if path.exists() else build_outcomes(path=path)


def trades_from_sides(feats: pd.DataFrame, outcomes: pd.DataFrame, sides: pd.Series) -> pd.DataFrame:
    """Turn a side-per-bar series (+1/-1/0) into a trade list using cached outcomes."""
    sides = sides.reindex(outcomes.index).fillna(0).astype(int)
    sel = sides[sides != 0]
    long_ = sel == 1
    tr = pd.DataFrame(index=sel.index)
    tr["side"] = sel
    tr["r"] = np.where(long_, outcomes.loc[sel.index, "long_r"], outcomes.loc[sel.index, "short_r"])
    tr["exit_bar"] = np.where(long_, outcomes.loc[sel.index, "long_exit_bar"], outcomes.loc[sel.index, "short_exit_bar"])
    tr["exit_reason"] = np.where(long_, outcomes.loc[sel.index, "long_reason"], outcomes.loc[sel.index, "short_reason"])
    tr["sl_dist"] = outcomes.loc[sel.index, "sl_dist"]
    tr["time"] = feats.loc[sel.index, "time"]
    return tr.dropna(subset=["r"])


if __name__ == "__main__":
    build_outcomes()
