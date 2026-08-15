"""
Model 01 -- Linear Regression Baseline
=======================================
Features : lag_01 .. lag_24  +  hour  +  day_of_week   (26 total)
Target   : current_price  (each item fitted independently)
Split    : chronological 80/20 -- no shuffling, no random_state on split

Run:
    py models/01_linear.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _shared import (
    N_LAGS,
    TARGET_COL,
    compute_metrics,
    prepare_all_items,
    save_plot,
    update_metrics_json,
)
from sklearn.linear_model import LinearRegression

MODEL_KEY = "linear_regression"

# ── Limitation analysis block (ASCII-safe for all terminals) ──────────────────
_LIMITATION_BLOCK = """\

======================================================================
  LIMITATION ANALYSIS: Linear Regression
======================================================================

  1. LINEARITY ASSUMPTION
     Linear Regression fits a hyperplane:
       price_t = b0 + b1*lag_01 + b2*lag_02 + ... + b24*lag_24 + ...
     Real Lost Ark prices are driven by non-linear dynamics:
     panic selling cascades, demand spikes on content patches,
     and player-psychology feedback loops that a straight-line
     model structurally cannot represent.

  2. NO FEATURE INTERACTIONS
     Each lag is weighted independently.  The model cannot learn
     compound signals such as "if prices fell for 3 consecutive
     hours AND volume spiked, a rebound is likely" without
     explicit manual polynomial feature expansion.

  3. FIXED COEFFICIENTS / NON-STATIONARITY
     OLS estimates a single weight vector over the training window.
     When a game patch re-prices materials (common in Lost Ark),
     the learned intercept becomes stale with no self-correction
     mechanism.  The model will keep predicting pre-patch levels
     until forcefully retrained.

  4. OUTLIER SENSITIVITY
     Squared loss amplifies the influence of price-manipulation
     events (flash dumps, gouging) disproportionately, biasing
     the fit away from typical trading behaviour.

  5. HOMOSCEDASTICITY ASSUMPTION
     OLS assumes constant prediction variance across all price
     levels.  In practice, high-value items (각인서) have larger
     absolute variance than low-value items (꼬치구이), violating
     this assumption and inflating RMSE for expensive items.

  Practical role: use as a minimum-bar baseline.  Any successor
  model that cannot outperform Linear Regression on this data
  likely has a feature engineering or data quality problem.

======================================================================
"""


# ── Main ──────────────────────────────────────────────────────────────────────
def run() -> None:
    print()
    print("=" * 68)
    print("  MODEL 01: Linear Regression")
    print(f"  Target: {TARGET_COL}  |  Lags: 24  |  Split: 80/20 chronological")
    print("=" * 68)

    datasets = prepare_all_items()

    if not datasets:
        print(
            "\n  [ERROR] No items have enough rows to train (need > 24 per item).\n"
            "  Keep collect.py running hourly and retry once data accumulates.\n"
            "  Current data summary printed above.\n"
        )
        print(_LIMITATION_BLOCK)
        return

    item_metrics: dict[str, dict] = {}

    for ds in datasets:
        model = LinearRegression()
        model.fit(ds.X_train, ds.y_train)

        y_pred  = model.predict(ds.X_test)
        metrics = compute_metrics(ds.y_test, y_pred)
        item_metrics[ds.item_name] = {
            **metrics,
            "train_rows": int(len(ds.X_train)),
            "test_rows":  int(len(ds.X_test)),
            "n_lags":     N_LAGS,
            "target_col": TARGET_COL,
        }

        print(f"\n  [{ds.item_name}]")
        print(f"    RMSE : {metrics['rmse']:.4f}")
        print(f"    MAE  : {metrics['mae']:.4f}")
        print(f"    R2   : {metrics['r2']:.4f}")

        # Coefficient insight: which lag carries the most weight?
        lag_cols = [c for c in ds.X_train.columns if c.startswith("lag_")]
        coefs    = dict(zip(ds.X_train.columns, model.coef_))
        top_lag  = max(lag_cols, key=lambda c: abs(coefs[c]))
        print(f"    Dominant lag  : {top_lag}  (coef={coefs[top_lag]:+.4f})")
        print(f"    Intercept     : {model.intercept_:.4f}")

        save_plot(ds.item_name, MODEL_KEY, ds.y_test, y_pred, metrics)

    update_metrics_json(MODEL_KEY, item_metrics)
    print(_LIMITATION_BLOCK)


if __name__ == "__main__":
    run()
