# XAU/USD quantitative finance and market microstructure research

Offline quantitative research codebase studying gold (`XAU/USD`) and selected major FX/index time series. The work focuses on three areas: econometric and statistical estimators built with zero look-ahead bias, feature engineering and validation for financial machine learning, and bar-by-bar simulation incorporating spread, slippage, and overnight swap costs.

Every module tracked in this repository is offline research code or a unit test. Raw broker price feeds and live order execution systems are excluded.

## Out-of-sample experiment summary

All metrics below come from the archived JSON and equity-curve outputs in `data/` and `models/`, reporting both positive outcomes and hypotheses rejected under pre-registered statistical gates.

| Experiment | Out-of-sample scope | Method | Holdout metrics | Gate verdict |
|---|---|---|---|---|
| `S6` (`DONCHIAN_100_50`) | `2023-01-01` to `2026-10-16` (979 days) | Daily trend-following + volatility targeting | Sharpe `1.12`, CAGR `7.41%`, Max DD `-7.46%` (Buy & Hold Max DD `-26.61%`), DSR `0.934`, rolling 12M positive `90.4%` | Missed locked gates (`Sharpe > 1.15`, `DSR >= 0.95`); recorded `passed_all: false` |
| `walk_forward_v2` + `diagnose_v2` | M15 after `2025-01-21` (1,635 trades) | LightGBM Purged Walk-Forward CV (4 folds, 96-bar embargo) | Sharpe `0.07`, PF `1.005`, `p_boot = 0.4567`, Spearman IC Long `0.0111` / Short `0.0287`, mean spread cost `0.0287 R` | Rejected; M15 signal IC is too small to clear spread costs |
| `B21` (Stage 4 Blind Vault) | `2026-01-08` to `2026-11-23` (206 trades) | 39 multi-timeframe scale-free features + Pure-Ridge meta-sizing | Sharpe `0.96`, Max DD `-6.52%`, PF `1.798`, Calmar `1.33` (beat unweighted baseline and `S6`) | `REJECT`; failed `DSR >= 0.95` and `Block-Bootstrap p < 0.05` |
| `fast_gold_m5_m15` | 216 intraday rule variants | M5/M15 rule-based sweep and momentum | `0 / 216` passed Profit Factor and OOS criteria | All rejected; unfiltered high-frequency rules lose to costs |
| `T11_OSLER25_YZ_MICRO` | Blind Holdout 2026 (`USD_RAW_15`, 44 trades) | Yang-Zhang Vol + BVC/VPIN + Osler `$25` liquidity pool | CAGR `26.40%`, Sharpe `1.25`, PF `1.491`, Max DD `-12.90%` (Train Sharpe `1.21`, Val Sharpe `1.12`), `p_boot = 0.0995` | Consistent with train/val, but 44 trades is too small for significance |
| `P1_DUAL_GOLD_H1_GBPUSD_MR` | Two-asset portfolio (483 trades) | Gold H1 trend + GBPUSD H4 mean reversion | CAGR `23.4%`, Sharpe `0.94`, PF `1.43`, Max DD `-37.5%`, `bootstrap p = 0.0088` | Statistically significant positive return, but drawdown needs lower risk sizing |

Raw result summaries live in `data/research/`, `data/multi_asset/`, and `models/validation_certificate.json`.

## Core mathematical and ML modules

The codebase splits estimators, labeling, validation, and simulators into standalone modules so each component can be verified independently.

| Module | Implementation | Reference |
|---|---|---|
| `core/quant_math/fractal_hurst.py` | Small-sample bias-corrected Hurst Exponent (Anis-Lloyd-Peters) and heteroskedasticity-consistent Variance Ratio z-statistic | Lo & MacKinlay (1988) |
| `core/quant_math/mean_reversion_ou.py` | Ornstein-Uhlenbeck parameter estimation on Kalman residuals with half-life calculation | Ornstein-Uhlenbeck process |
| `core/quant_math/volatility_garch.py` | GARCH(1,1) and drift-independent Yang-Zhang OHLC volatility estimator | Yang & Zhang (2000) |
| `core/quant_math/state_kalman.py`, `fractional_diff.py`, `scale_free_features.py`, `intermarket.py` | 2D Kinematic Kalman Filter, Fractional Differentiation (`0 < d < 1`) for memory-preserving stationarity, price-level-invariant features, and cross-asset correlations | Lopez de Prado (2018) Ch. 5 |
| `core/ml_engine/blind_feature_engine.py`, `triple_barrier.py`, `drift_detector.py` | 39 scale-free prefix-invariant features (`0.000e+00` truncation diff), Triple-Barrier and Meta-labeling, and Population Stability Index (PSI) drift checks | Lopez de Prado (2018) Ch. 3 |
| `core/strategy_v5/t11_microstructure.py`, `research/sniper_v5_2/` | Bar-based microstructure proxies: Bulk Volume Classification (BVC), Volume-Clock VPIN, round-number liquidity clustering, ORB+RVOL, and Intraday Momentum | Easley, Lopez de Prado & O'Hara (2012); Osler (2003, 2005); Zarattini et al. (2024); Gao et al. (2018) |
| `research/stats.py`, `research/walk_forward_v2.py`, `research/diagnose_v2.py` | Deflated Sharpe Ratio (DSR) for multiple-testing correction, Block Bootstrap, Purged Walk-Forward CV with embargo, and pre- vs. post-spread Spearman Rank IC | Bailey & Lopez de Prado (2014) |

## Anti-look-ahead and simulation rules

1. Every feature and signal at bar `t` uses only completed bars up to `t` and is tested for prefix invariance by truncating the tail of the series and confirming identical values at the final bar.
2. Multi-timeframe joins (`H1`, `H4`, `D1`) align strictly backward via `pd.merge_asof` on bar close time (`open_time + tf_delta`), and swing pivots confirm only at bar `p + R`.
3. Simulators (`research/simulator.py`, `research/sniper_v5/backtest_engine.py`) enter no earlier than the `t + 1` open. When a single bar touches both Stop-Loss and Take-Profit, Stop-Loss is enforced first; gap-through opens fill at the actual open price; spread, slippage, and triple Wednesday swaps are deducted.
4. Train, validation, and blind holdout splits are chronological with an embargo window to prevent overlap leakage, and both passing and failed experiments are kept in the record.

## Repository structure

```text
.
├── core/
│   ├── quant_math/                # Hurst, VR, O-U, GARCH, Yang-Zhang, Kalman, FracDiff
│   ├── ml_engine/                 # Scale-free feature engine, Triple-Barrier, PSI drift
│   ├── strategy_v3/               # Daily trend rules and volatility-targeted sizing
│   └── strategy_v5/
│       └── t11_microstructure.py  # Yang-Zhang + BVC/VPIN + Osler $25 microstructure module
├── research/
│   ├── sniper_v5/                 # Bar-by-bar simulator and ablation harness
│   ├── sniper_v5_1/               # Volatility, price structure, and multi-asset experiments
│   ├── sniper_v5_2/               # Academic microstructure studies (Osler/VPIN, ORB/IMOM)
│   ├── walk_forward_v2.py         # LightGBM Purged Walk-Forward CV with embargo
│   ├── diagnose_v2.py             # Spearman IC vs. spread-cost decomposition
│   └── *.py                       # DSR, bootstrap, v3 backtester, math verification
├── scripts/                       # Multi-asset portfolio comparison and stress-test scripts
├── data/                          # Experiment JSON summaries and equity CSVs (no raw OHLCV)
├── models/                        # Locked config JSONs and validation certificate (no .pkl binaries)
├── tests/unit/                    # 39 unit tests for math accuracy and zero look-ahead
├── requirements.txt               # Core scientific and ML packages
└── LICENSE                        # MIT License
```

## Setup and unit tests

Tested on Python 3.12 (requires Python 3.10+).

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Run the 39 unit tests (uses synthetic series to verify estimator math and zero look-ahead; no broker API or raw OHLCV files required):

```bash
python -m unittest discover -s tests/unit -v
```

Running full historical backtest scripts in `research/` or `scripts/` requires supplying your own OHLCV CSV/CSV.GZ files in `data/`, as raw broker data is not committed to this repository.

## Scope and license

All code and results in this repository are for educational and quantitative finance research purposes only. Nothing here is investment advice or a guarantee of future performance.

Released under the [MIT License](LICENSE).
