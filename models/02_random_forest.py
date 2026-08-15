"""
Model 02 -- Random Forest Regressor
=====================================
Features    : lag_01 .. lag_24  +  hour  +  day_of_week   (26 total)
Target      : current_price  (each item fitted independently)
Split       : chronological 80/20 -- no shuffling, no random_state on split
Hyperparams : n_estimators=100, max_depth=5

Run:
    py models/02_random_forest.py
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
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

MODEL_KEY = "random_forest"

# ── Limitation analysis block (ASCII-safe for all terminals) ──────────────────
_LIMITATION_BLOCK = """\

======================================================================
  LIMITATION ANALYSIS: Random Forest Regressor
======================================================================

  1. TEMPORAL ORDERING BLINDNESS
     Each decision tree splits on individual lag values in isolation.
     lag_01 through lag_24 are treated as an unordered set of
     independent features -- the model has no explicit concept of
     "sequence" or "direction of change."  LSTM and Transformer
     architectures explicitly model the continuous progression of
     time that Random Forest ignores.

     Example: a 6-hour downtrend and a 6-hour uptrend ending at the
     same price produce identical lag vectors.  The forest predicts
     the same next-hour price for both -- which is wrong.

  2. NO EXTRAPOLATION BEYOND TRAINING RANGE
     Tree splits return the mean of training leaves; they cannot
     predict prices outside the range seen during training.
     After a major game patch resets material prices to a new level,
     the forest is structurally unable to output that value until
     retrained.  This makes post-patch performance silently poor.

  3. TRAINING DISTRIBUTION DRIFT
     A forest trained on pre-patch data will degrade on post-patch
     data with no internal signal.  Unlike parametric models (where
     coefficient drift is inspectable), there is no straightforward
     diagnostic -- only degrading RMSE in production monitoring.

  4. HYPERPARAMETER SENSITIVITY
     max_depth=5 caps tree expressiveness.  On a rich feature space,
     shallow trees may underfit complex patterns; on a sparse early-
     collection dataset, deeper trees would overfit.  The current
     depth is a safe default but should be validated via a sliding-
     window time-series cross-validation once >= 500 rows are
     available per item.

  5. COMPUTATIONAL COST AT SCALE
     With 100 trees, 26 features, and hourly retraining, memory and
     latency may become constraints if the item catalogue or lag
     window grows significantly.  Consider LightGBM or XGBoost as
     gradient-boosted alternatives with better scalability.

  Practical role: captures non-linear lag interactions that Linear
  Regression misses, at the cost of temporal sequence awareness.
  Pair with a sliding-window CV scheme once sufficient data exists
  for robust, leakage-free evaluation.

======================================================================
"""


# ── Main ──────────────────────────────────────────────────────────────────────
def run() -> None:
    print()
    print("=" * 68)
    print("  MODEL 02: Random Forest  (n_estimators=100, max_depth=5)")
    print(f"  Target: {TARGET_COL}  |  Lags: 24  |  Split: 80/20 chronological")
    print("=" * 68)

    datasets = prepare_all_items()

    if not datasets:
        print(
            "\n  [ERROR] No items have enough rows to train (need > 24 per item).\n"
            "  Keep collect.py running hourly and retry once data accumulates.\n"
        )
        print(_LIMITATION_BLOCK)
        return

    item_metrics: dict[str, dict] = {}

    for ds in datasets:
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=42,   # reproducibility of tree construction only
            n_jobs=-1,
        )
        model.fit(ds.X_train, ds.y_train)

        y_pred  = model.predict(ds.X_test)
        metrics = compute_metrics(ds.y_test, y_pred)
        item_metrics[ds.item_name] = {
            **metrics,
            "train_rows":   int(len(ds.X_train)),
            "test_rows":    int(len(ds.X_test)),
            "n_lags":       N_LAGS,
            "target_col":   TARGET_COL,
            "n_estimators": 100,
            "max_depth":    5,
        }

        print(f"\n  [{ds.item_name}]")
        print(f"    RMSE : {metrics['rmse']:.4f}")
        print(f"    MAE  : {metrics['mae']:.4f}")
        print(f"    R2   : {metrics['r2']:.4f}")

        # Feature importance ranked by contribution to error reduction
        importance = (
            pd.Series(model.feature_importances_, index=ds.X_train.columns)
            .sort_values(ascending=False)
        )
        top5 = importance.head(5)
        print("    Top-5 features by importance:")
        for feat, imp in top5.items():
            bar = "#" * int(imp * 40)
            print(f"      {feat:<14}  {imp:.4f}  {bar}")

        save_plot(ds.item_name, MODEL_KEY, ds.y_test, y_pred, metrics)

    update_metrics_json(MODEL_KEY, item_metrics)
    print(_LIMITATION_BLOCK)


if __name__ == "__main__":
    run()
