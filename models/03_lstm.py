"""
Model 03 -- LSTM (Long Short-Term Memory) Regressor
====================================================
Architecture  : 1-layer LSTM (hidden=32, batch_first=True) + FC(32->1)
Sequence      : lag_24 (oldest) -> ... -> lag_01 (newest), shape (B, 24, 1)
Target        : current_price  (each item trained independently)
Split         : inherited from _shared.py -- chronological 80/20, no shuffle

Interface notes
---------------
_shared.prepare_all_items() returns list[ItemDataset] (NamedTuples).
X_train / X_test are pd.DataFrames; y_train / y_test are pd.Series.
update_metrics_json(model_key, {item_name: metrics_dict}) -- 2 args.
save_plot(item_name, model_key, y_test, y_pred, metrics)  -- 5 args.

Run:
    py models/03_lstm.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _shared import (
    N_LAGS,
    PRICES_CSV,           # imported per spec; used to surface the data-source path
    TARGET_COL,
    compute_metrics,
    prepare_all_items,
    save_plot,
    update_metrics_json,
)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Hyperparameters ───────────────────────────────────────────────────────────
EPOCHS      = 50
BATCH_SIZE  = 16
LR          = 0.005
HIDDEN_SIZE = 32
N_LAYERS    = 1
# Sequence length. Derived from _shared.N_LAGS rather than duplicated, so the
# two can never drift apart when N_LAGS is overridden via the environment.
N_LAG_STEPS = N_LAGS

MODEL_KEY = "lstm"
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Seed every RNG that touches training: weight initialisation and any
# stochastic op inside torch. Without this the reported metrics drift on every
# run — 02_random_forest.py pins random_state=42 for the same reason, and the
# numbers quoted in README.md would otherwise not match a fresh run.
SEED = 42


def _seed_everything(seed: int = SEED) -> None:
    """Make a run reproducible on CPU and, when present, CUDA."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Model ─────────────────────────────────────────────────────────────────────
class LSTMRegressor(nn.Module):
    """
    Single-layer LSTM with a fully connected output head.

    Input  : (batch, time_steps=24, input_size=1)
             Each time step carries one price value; the 24 steps run
             from the oldest lag (lag_24, 24 h ago) to the most recent
             (lag_01, 1 h ago), so the LSTM reads the sequence in
             chronological order.
    Output : (batch,)  -- one scalar price prediction per sample
    """

    def __init__(
        self,
        input_size:  int = 1,
        hidden_size: int = HIDDEN_SIZE,
        num_layers:  int = N_LAYERS,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,     # tensor order: (batch, seq, feature)
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Both hidden state h0 and cell state c0 start at zero each forward pass
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size,
                         device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size,
                         device=x.device)

        lstm_out, _ = self.lstm(x, (h0, c0))  # (batch, seq=24, hidden=32)
        last_step   = lstm_out[:, -1, :]       # final hidden state: (batch, 32)
        out         = self.fc(last_step)       # (batch, 1)
        return out.squeeze(-1)                 # (batch,)


# ── Data helpers ──────────────────────────────────────────────────────────────
def _extract_lag_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Pull only the lag_* columns from the feature DataFrame and sort them
    oldest-to-newest so the LSTM receives the sequence in temporal order:

        index 0  = lag_24  (price 24 h ago)
        index 1  = lag_23
        ...
        index 23 = lag_01  (price  1 h ago)

    Returns float32 array of shape (samples, 24).
    """
    lag_cols = sorted(
        [c for c in df.columns if c.startswith("lag_")],
        key=lambda c: int(c.split("_")[1]),
        reverse=True,    # descending lag index => oldest first
    )
    return df[lag_cols].values.astype(np.float32)


class _Standardizer(NamedTuple):
    """Mean/std computed on the TRAIN split only, applied to both splits."""
    mean: float
    std:  float

    def encode(self, arr: np.ndarray) -> np.ndarray:
        return ((arr - self.mean) / self.std).astype(np.float32)

    def decode(self, arr: np.ndarray) -> np.ndarray:
        return (arr * self.std + self.mean).astype(np.float32)


def _fit_standardizer(X_train: np.ndarray) -> _Standardizer:
    """
    Fit a z-score scaler on the training lag matrix.

    Without this, raw gold prices (up to ~180,000 for engraving books) are fed
    straight into the LSTM's tanh/sigmoid gates.  The gates saturate, gradients
    vanish, and the network collapses to a near-constant output — which is why
    the unscaled version scored R^2 in the -1000 range.  Prices and the target
    share one scale (the target IS a price), so a single scaler covers both.

    Statistics come from the train split only: fitting on the full series would
    leak test-window information back into training.
    """
    mean = float(X_train.mean())
    std  = float(X_train.std())
    if std < 1e-8:          # perfectly flat window — avoid divide-by-zero
        std = 1.0
    return _Standardizer(mean, std)


def _make_loader(X_2d: np.ndarray, y_1d: np.ndarray) -> DataLoader:
    """
    Reshape (samples, 24) -> (samples, 24, 1) via np.expand_dims,
    wrap in TensorDataset, and return a DataLoader.

    CRITICAL: shuffle=False preserves the chronological alignment of
    samples that the train/test split relies on.
    """
    X_3d    = np.expand_dims(X_2d, axis=-1)          # (samples, 24, 1)
    X_t     = torch.tensor(X_3d,  dtype=torch.float32)
    y_t     = torch.tensor(y_1d,  dtype=torch.float32)
    dataset = TensorDataset(X_t, y_t)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)


# ── Training loop ─────────────────────────────────────────────────────────────
def _train(model: LSTMRegressor, loader: DataLoader) -> list[float]:
    """
    Standard PyTorch training loop.
    Loss: MSELoss   Optimizer: Adam   Epochs: 50
    Returns per-epoch mean MSE for optional diagnostics.
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()

    history: list[float] = []

    for epoch in range(1, EPOCHS + 1):
        running_loss = 0.0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(X_batch)

        mean_loss = running_loss / len(loader.dataset)
        history.append(mean_loss)

        if epoch == 1 or epoch % 10 == 0:
            print(f"    Epoch {epoch:3d}/{EPOCHS}  train_MSE={mean_loss:.4f}")

    return history


# ── Inference ─────────────────────────────────────────────────────────────────
def _predict(model: LSTMRegressor, loader: DataLoader) -> np.ndarray:
    """Run the model in eval mode and return predictions as a 1-D numpy array."""
    model.eval()
    parts: list[np.ndarray] = []

    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(DEVICE)
            parts.append(model(X_batch).cpu().numpy())

    return np.concatenate(parts)


# ── Limitation analysis ───────────────────────────────────────────────────────
_LIMITATION_BLOCK = """\

======================================================================
  LIMITATION ANALYSIS: LSTM Regressor
======================================================================

  1. VANISHING GRADIENT / LIMITED EFFECTIVE MEMORY
     Although LSTM gates reduce the vanishing gradient problem vs.
     vanilla RNNs, a 1-layer / 32-unit network on 24 hourly lags
     has limited capacity to retain useful context beyond a few steps.
     Deeper or wider LSTMs extend this range at the cost of parameters
     and data requirements.

  2. STATELESS BETWEEN INFERENCE CALLS
     Hidden and cell states are re-initialised to zero at the start
     of every forward pass.  The model carries no memory of price
     history outside the 24-lag input window.  True online inference
     would require persistent state management across calls.

  3. DATA HUNGER AND OVERFITTING RISK
     LSTMs learn sequential patterns through backpropagation through
     time.  With fewer than ~200 training samples per item (the
     expected state for the first 1-2 days of collection), the
     network is likely to memorise the training set.  Regularisation
     techniques (dropout, weight decay, early stopping against a
     held-out validation split) are essential at this scale.

  4. SENSITIVITY TO HYPERPARAMETERS
     Performance depends strongly on hidden_size, num_layers, lr,
     and epochs.  The current defaults (hidden=32, lr=0.005, 50
     epochs) are reasonable starting points but require a sliding-
     window time-series cross-validation for rigorous selection --
     standard k-fold CV would leak future data into the training set.

  5. NO UNCERTAINTY QUANTIFICATION
     The model outputs a single point estimate.  For trading or
     resource-allocation decisions, prediction intervals are needed.
     MC Dropout or conformal prediction wrappers can extend this
     model to produce calibrated confidence bounds.

  Practical role: captures continuous temporal dependencies that
  tree-based models structurally ignore (see 02_random_forest.py,
  limitation 1).  Requires substantially more data and regularisation
  than the baselines.  Recommended successors: Temporal Fusion
  Transformer (TFT) or N-BEATS for production-grade time-series
  forecasting on game market data.

======================================================================
"""


# ── Entry point ───────────────────────────────────────────────────────────────
def run() -> None:
    print()
    print("=" * 68)
    print("  MODEL 03: LSTM Regressor")
    print(
        f"  hidden={HIDDEN_SIZE}  layers={N_LAYERS}  "
        f"epochs={EPOCHS}  batch={BATCH_SIZE}  lr={LR}  device={DEVICE}"
    )
    print(f"  Target: {TARGET_COL}  |  Lags: {N_LAG_STEPS}  |  Split: 80/20 chronological")
    print(f"  Data: {PRICES_CSV}")
    print("=" * 68)

    # prepare_all_items() loads PRICES_CSV internally and returns list[ItemDataset].
    # Items with <= 24 rows are already skipped there; an empty list signals
    # that no items have enough data yet.
    data_bundles = prepare_all_items()

    if not data_bundles:
        print(
            "\n  [ERROR] No items have enough rows to train (need > 24 per item).\n"
            "  Keep collect.py running hourly and retry once data accumulates.\n"
        )
        print(_LIMITATION_BLOCK)
        return

    all_metrics: dict[str, dict] = {}

    for ds in data_bundles:
        item_name = ds.item_name

        # Defensive shortfall guard: catches any edge case where an ItemDataset
        # with an empty X_train slips through (e.g., extreme chronological split
        # on a borderline-size dataset).
        if len(ds.X_train) == 0:
            print(
                f"[SKIP] '{item_name}': "
                "Insufficient dataset to configure 24 lag features."
            )
            continue

        print(f"\n  [{item_name}]")
        print(f"    train={len(ds.X_train)}  test={len(ds.X_test)}")

        # ── 1. Extract lag-only matrix: (samples, 24) float32 ─────────────────
        #    X_train / X_test are pd.DataFrames; .values converts to numpy.
        X_train_np = _extract_lag_matrix(ds.X_train)   # (n_train, 24)
        X_test_np  = _extract_lag_matrix(ds.X_test)    # (n_test,  24)
        y_train_np = ds.y_train.values.astype(np.float32)
        y_test_np  = ds.y_test.values.astype(np.float32)

        # ── 1b. Standardize — fitted on train only, no test leakage ───────────
        #    Neural nets need scaled inputs; trees and OLS do not, which is why
        #    only this model carries a scaler.  Predictions are inverted back to
        #    gold in step 5 so metrics stay comparable across all four models.
        scaler = _fit_standardizer(X_train_np)
        X_train_np = scaler.encode(X_train_np)
        X_test_np  = scaler.encode(X_test_np)
        y_train_np = scaler.encode(y_train_np)
        y_test_np  = scaler.encode(y_test_np)

        # ── 2. DataLoaders — shuffle=False preserves chronological order ───────
        train_loader = _make_loader(X_train_np, y_train_np)
        test_loader  = _make_loader(X_test_np,  y_test_np)

        # ── 3. Instantiate a fresh model for each item ─────────────────────────
        #    Re-seed per item so each item's result is independent of how many
        #    items were trained before it — otherwise adding or removing an item
        #    would silently change every subsequent item's numbers.
        _seed_everything()
        model = LSTMRegressor(
            input_size=1,
            hidden_size=HIDDEN_SIZE,
            num_layers=N_LAYERS,
        ).to(DEVICE)

        # ── 4. Train ───────────────────────────────────────────────────────────
        _train(model, train_loader)

        # ── 5. Inference on test split ─────────────────────────────────────────
        #    Predictions come back in z-score space — invert to gold before
        #    scoring, so RMSE/MAE are in the same units as the other models.
        y_pred = scaler.decode(_predict(model, test_loader))   # (n_test,)

        # ── 6. Metrics ─────────────────────────────────────────────────────────
        #    compute_metrics expects (pd.Series, np.ndarray); ds.y_test is Series.
        metrics = compute_metrics(ds.y_test, y_pred)
        all_metrics[item_name] = {
            **metrics,
            "train_rows":  int(len(ds.X_train)),
            "test_rows":   int(len(ds.X_test)),
            "n_lags":      N_LAG_STEPS,
            "target_col":  TARGET_COL,
            "epochs":      EPOCHS,
            "hidden_size": HIDDEN_SIZE,
            "n_layers":    N_LAYERS,
        }

        print(f"    RMSE : {metrics['rmse']:.4f}")
        print(f"    MAE  : {metrics['mae']:.4f}")
        print(f"    R2   : {metrics['r2']:.4f}")

        # ── 7. Plot actual vs. predicted ───────────────────────────────────────
        #    save_plot(item_name, model_key, y_test, y_pred, metrics)
        #    ds.y_test is a pd.Series indexed by timestamp — the plotter uses
        #    the index for x-axis labels automatically.
        save_plot(item_name, MODEL_KEY, ds.y_test, y_pred, metrics)

    # Persist all item results under the "lstm" key in results/metrics.json.
    # update_metrics_json merges without overwriting other model keys.
    if all_metrics:
        update_metrics_json(MODEL_KEY, all_metrics)

    print(_LIMITATION_BLOCK)


if __name__ == "__main__":
    run()
