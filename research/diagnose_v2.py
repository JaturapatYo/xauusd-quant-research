"""Separate predictive power from trading costs for the selected v2 config (hold-out only).

- Information coefficient (Spearman) between predicted EV and realised R, per side.
- Realised R by decile of predicted EV, with real spread and with zero spread.
- Average round-trip cost expressed in R.

Usage:
    python -m research.diagnose_v2
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.quant_math.scale_free_features import FEATURE_COLUMNS_V2  # noqa: E402
from research.features import CACHE_DIR  # noqa: E402
from research.walk_forward_v2 import (DEV_FRACTION, EXIT_GRID, _outcomes_for, build_dataset,  # noqa: E402
                                      fit_ev_models, purged_train_index)

OUT_FILE = CACHE_DIR / "diagnose_v2.json"


def main(config: str = "sl2.0_tp1.5_1d") -> dict:
    ds = build_dataset()
    cut = ds.index[int(len(ds) * DEV_FRACTION)]
    hold = ds.index[ds.index >= cut]
    k, rules = EXIT_GRID[config]
    _, out = _outcomes_for((config, k, rules, ds))
    ds0 = ds.assign(spread=0.0)
    _, out0 = _outcomes_for((config, k, rules, ds0))

    tr_idx = purged_train_index(ds, out, hold[0], hold[0])
    x = ds.loc[tr_idx, FEATURE_COLUMNS_V2].to_numpy(float)
    m_long, m_short = fit_ev_models(x, out.loc[tr_idx, "long_r"].to_numpy(), out.loc[tr_idx, "short_r"].to_numpy())
    xh = ds.loc[hold, FEATURE_COLUMNS_V2].to_numpy(float)
    pred = {"long": m_long.predict(xh), "short": m_short.predict(xh)}

    res = {"config": config, "hold_out_bars": int(len(hold))}
    for side in ("long", "short"):
        real = out.loc[hold, f"{side}_r"].to_numpy(float)
        real0 = out0.loc[hold, f"{side}_r"].to_numpy(float)
        ok = np.isfinite(real) & np.isfinite(real0)
        ic, p = st.spearmanr(pred[side][ok], real[ok])
        dec = pd.qcut(pred[side][ok], 10, labels=False, duplicates="drop")
        by_dec = pd.DataFrame({"d": dec, "r": real[ok], "r0": real0[ok]}).groupby("d").mean()
        res[side] = {
            "spearman_ic": round(float(ic), 4), "ic_p_value": round(float(p), 4),
            "mean_r_with_cost": round(float(real[ok].mean()), 4),
            "mean_r_zero_cost": round(float(real0[ok].mean()), 4),
            "top_decile_r_with_cost": round(float(by_dec["r"].iloc[-1]), 4),
            "top_decile_r_zero_cost": round(float(by_dec["r0"].iloc[-1]), 4),
            "bottom_decile_r_with_cost": round(float(by_dec["r"].iloc[0]), 4),
        }
    cost_r = (ds.loc[hold, "spread"] * 0.01 / (k * ds.loc[hold, "atr"])).mean()
    res["avg_spread_cost_r"] = round(float(cost_r), 4)
    # Overlapping labels inflate IC significance: effective N is roughly N / avg holding bars
    hold_bars = (out.loc[hold, "long_exit_bar"] - out.loc[hold].index).mean()
    res["avg_hold_bars"] = round(float(hold_bars), 1)
    res["note"] = "IC p-values assume independent rows; with overlapping trades the effective sample is ~N/avg_hold_bars."
    OUT_FILE.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
