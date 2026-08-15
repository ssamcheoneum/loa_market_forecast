"""
Model 04 -- LightGBM Regressor
================================
Features    : lag_01 .. lag_24  +  hour  +  day_of_week   (26 total)
Target      : current_price  (each item fitted independently)
Split       : chronological 80/20 -- no shuffling, no random_state on split
Hyperparams : n_estimators=100, max_depth=5, learning_rate=0.05, verbose=-1

Run:
    py models/04_lightgbm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _shared import (
    N_LAGS,
    PRICES_CSV,
    TARGET_COL,
    compute_metrics,
    prepare_all_items,
    save_plot,
    update_metrics_json,
)
import pandas as pd
import lightgbm as lgb

MODEL_KEY = "lightgbm"

# ── Limitation analysis block (ASCII-safe for all terminals) ──────────────────
_LIMITATION_BLOCK = """\

======================================================================
  LIMITATION ANALYSIS: LightGBM Regressor
======================================================================

  a) TEMPORAL ORDERING BLINDNESS
     LightGBM, like all gradient-boosted tree ensembles, treats each
     lag column as an independent, unordered tabular feature.  A
     monotonic 6-hour price downtrend and a random scatter of the
     same values produce identical histogram-split decisions because
     the model has no concept of directionality or sequence.  The
     ordering relationship lag_24 -> lag_23 -> ... -> lag_01 is
     invisible unless explicitly encoded as engineered features
     (e.g., rolling slope, first-difference, rate-of-change).
     Architectures that model sequences natively -- LSTMs, Temporal
     Fusion Transformers -- do not share this blind spot.

  b) EXTRAPOLATION LIMITS
     Gradient-boosted trees partition the feature space into leaf
     nodes and output the mean (or weighted mean) of training targets
     within each leaf.  Predictions are therefore hard-bounded by the
     minimum and maximum target values seen during training.  After a
     Lost Ark game patch resets material prices above or below the
     historical training range, LightGBM will silently clip every
     prediction to the known bounds and cannot recover until fully
     retrained on post-patch data.  This failure mode is invisible
     in RMSE until post-patch ground-truth arrives.

  c) SUSCEPTIBILITY TO DATA SCARCITY
     LightGBM was engineered for large tabular datasets.  With fewer
     than ~100 training samples per item -- the expected state for
     the first days of hourly collection -- the boosting rounds
     memorise individual price observations rather than learning
     reusable market patterns.  Key mitigations once >= 200 rows are
     available: tune min_child_samples (default 20) and num_leaves
     via sliding-window time-series cross-validation, and add
     early_stopping_rounds against a held-out validation split to
     halt training before the model overfits residuals.

  Practical role: LightGBM typically outperforms vanilla Random
  Forest (Model 02) on tabular data through gradient-boosted
  residual correction and histogram-based splits that reduce
  memory usage and training time.  It shares the same structural
  limitations on temporal ordering and extrapolation.  Complement
  with Model 03 (LSTM) or a Temporal Fusion Transformer to cover
  the sequential regime that tree-based models cannot capture.

======================================================================
"""


# ── Main ──────────────────────────────────────────────────────────────────────
def run() -> None:
    print()
    print("=" * 68)
    print("  MODEL 04: LightGBM Regressor")
    print(
        "  n_estimators=100  max_depth=5  "
        "learning_rate=0.05  random_state=42"
    )
    print(f"  Target: {TARGET_COL}  |  Lags: 24  |  Split: 80/20 chronological")
    print(f"  Data: {PRICES_CSV}")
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
        model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            random_state=42,
            verbose=-1,          # suppress LightGBM training log spam
        )
        model.fit(ds.X_train, ds.y_train)

        y_pred  = model.predict(ds.X_test)
        metrics = compute_metrics(ds.y_test, y_pred)
        item_metrics[ds.item_name] = {
            **metrics,
            "train_rows":    int(len(ds.X_train)),
            "test_rows":     int(len(ds.X_test)),
            "n_lags":        N_LAGS,
            "target_col":    TARGET_COL,
            "n_estimators":  100,
            "max_depth":     5,
            "learning_rate": 0.05,
        }

        print(f"\n  [{ds.item_name}]")
        print(f"    RMSE : {metrics['rmse']:.4f}")
        print(f"    MAE  : {metrics['mae']:.4f}")
        print(f"    R2   : {metrics['r2']:.4f}")

        # ── Feature importance: split count + total gain ──────────────────────
        # split  = number of times a feature is used to split a node across all
        #          trees.  Measures how often the model relies on each feature.
        # gain   = total information gain accumulated from all splits on that
        #          feature.  More meaningful than split count: a feature used
        #          rarely but decisively scores high on gain.
        # Rank by gain (primary) so the top-5 reflects actual predictive value.
        booster   = model.booster_
        feat_names = ds.X_train.columns.tolist()

        split_arr = booster.feature_importance(importance_type="split")
        gain_arr  = booster.feature_importance(importance_type="gain")

        importance_df = (
            pd.DataFrame(
                {"feature": feat_names, "split": split_arr, "gain": gain_arr}
            )
            .sort_values("gain", ascending=False)
            .reset_index(drop=True)
        )

        top5       = importance_df.head(5)
        max_gain   = gain_arr.max() if gain_arr.max() > 0 else 1.0
        max_split  = split_arr.max() if split_arr.max() > 0 else 1.0

        print("    Top-5 features (ranked by gain):")
        print(f"      {'feature':<14}  {'split':>6}  {'gain':>14}  bar (gain)")
        print(f"      {'-'*14}  {'-'*6}  {'-'*14}  {'-'*20}")
        for _, row in top5.iterrows():
            bar = "#" * int(row["gain"] / max_gain * 20)
            print(
                f"      {row['feature']:<14}  "
                f"{int(row['split']):>6}  "
                f"{row['gain']:>14.2f}  "
                f"{bar}"
            )

        save_plot(ds.item_name, MODEL_KEY, ds.y_test, y_pred, metrics)

    update_metrics_json(MODEL_KEY, item_metrics)
    print(_LIMITATION_BLOCK)


if __name__ == "__main__":
    run()
