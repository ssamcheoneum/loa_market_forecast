"""
Shared pipeline utilities for all model scripts.

Imported by 01_linear.py, 02_random_forest.py, 03_lstm.py and 04_lightgbm.py.
Never run directly.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")        # non-interactive backend — safe for scheduled runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load .env so pipeline settings (N_LAGS) can live alongside the API token.
# Optional dependency at model time — the models never need the API key itself.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

# ── stdout encoding: print Korean names without crashing on CP949 consoles ───
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ── Plot font: item names are Korean, so DejaVu Sans renders them as tofu ────
def _configure_korean_font() -> None:
    """
    Prepend the first available Korean-capable font to the sans-serif stack.

    Falls back silently to the matplotlib default when none is installed —
    plots still render, only the Hangul item names degrade to boxes.
    """
    from matplotlib import font_manager

    candidates = [
        "Malgun Gothic",     # Windows
        "AppleGothic",       # macOS
        "NanumGothic",       # common Linux install
        "Noto Sans CJK KR",  # Linux (fonts-noto-cjk)
        "NanumBarunGothic",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}

    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams["font.sans-serif"]
            break

    # Hangul fonts often lack U+2212 MINUS SIGN; use ASCII hyphen on axes.
    plt.rcParams["axes.unicode_minus"] = False


_configure_korean_font()

# ── Paths (anchored to project root = one level above models/) ───────────────
BASE_DIR     = Path(__file__).resolve().parent.parent
PRICES_CSV   = BASE_DIR / "data" / "raw" / "prices.csv"
RESULTS_DIR  = BASE_DIR / "results"
PLOTS_DIR    = RESULTS_DIR / "plots"
METRICS_FILE = RESULTS_DIR / "metrics.json"

# ── Pipeline constants ────────────────────────────────────────────────────────
# Hours of price history used as lag features (lag_01 .. lag_<N_LAGS>).
#
# Each item needs MORE than N_LAGS rows in prices.csv to be trainable, so this
# is read from the environment instead of being hard-coded: the sample dataset
# shipped with this repo only holds 13-18 rows per item, while a full 24-hour
# lag window needs 25+. Raise it once collect.py has accumulated more history.
#
#   set in .env  ->  N_LAGS=24
#   or per run   ->  N_LAGS=24 py models/04_lightgbm.py
_DEFAULT_N_LAGS = 6


def _read_n_lags(default: int = _DEFAULT_N_LAGS) -> int:
    """Read N_LAGS from the environment, falling back to the default."""
    raw = os.environ.get("N_LAGS", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        print(f"  [WARN] N_LAGS={raw!r} is not an integer - using {default}.")
        return default
    if value < 1:
        print(f"  [WARN] N_LAGS={value} must be >= 1 - using {default}.")
        return default
    return value


N_LAGS      = _read_n_lags()
TRAIN_RATIO = 0.80         # chronological 80 / 20 split
TARGET_COL  = "current_price"

# Must match the item_name values stored in prices.csv exactly.
TARGET_ITEMS: list[str] = [
    "명인의 쫄깃한 꼬치구이",
    "운명의 파괴석 결정",
    "유물 원한 각인서",
]


# ── Dataset container ─────────────────────────────────────────────────────────
class ItemDataset(NamedTuple):
    item_name: str
    X_train:   pd.DataFrame
    X_test:    pd.DataFrame
    y_train:   pd.Series
    y_test:    pd.Series


# ── Data loading ──────────────────────────────────────────────────────────────
def load_prices() -> pd.DataFrame:
    """Read prices.csv and return a timestamp-sorted DataFrame."""
    if not PRICES_CSV.exists():
        raise FileNotFoundError(
            f"prices.csv not found at {PRICES_CSV}\n"
            "Run collect.py first to gather market data."
        )
    df = pd.read_csv(PRICES_CSV, parse_dates=["timestamp"])
    df = df.sort_values(["item_name", "timestamp"]).reset_index(drop=True)
    return df


# ── Feature engineering ───────────────────────────────────────────────────────
def build_features(
    raw_df: pd.DataFrame,
    item_name: str,
    target_col: str = TARGET_COL,
    n_lags: int = N_LAGS,
) -> pd.DataFrame:
    """
    Filter raw_df to one item and produce a feature matrix:

        lag_01 .. lag_<n_lags>   Rolling t-k values of target_col.
                                 lag_01 = price one hour ago (t-1),
                                 lag_24 = price 24 hours ago (t-24).
        hour                     Hour of day (0-23).  Captures intra-day
                                 trading patterns (peak hours, off-hours).
        day_of_week              Monday=0 .. Sunday=6.  Captures weekly
                                 seasonality (patch day, weekend activity).

    The target column is placed first.  The DataFrame is indexed by timestamp.
    The first n_lags rows (warm-up period) are dropped because they contain NaN
    in at least one lag column.

    Raises ValueError if the item has <= n_lags rows available.
    """
    item_df = (
        raw_df[raw_df["item_name"] == item_name]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    n = len(item_df)
    if n <= n_lags:
        raise ValueError(
            f"'{item_name}': {n} row(s) available, need > {n_lags} "
            f"to build {n_lags} lag features.  "
            f"Keep collect.py running hourly — need ~{n_lags - n + 2} more rows."
        )

    df = pd.DataFrame(index=item_df.index)
    df["timestamp"] = item_df["timestamp"].values
    df[target_col]  = item_df[target_col].values

    for lag in range(1, n_lags + 1):
        df[f"lag_{lag:02d}"] = item_df[target_col].shift(lag).values

    df["hour"]        = item_df["timestamp"].dt.hour.values
    df["day_of_week"] = item_df["timestamp"].dt.dayofweek.values

    df = df.dropna().set_index("timestamp")
    return df


# ── Chronological train / test split ─────────────────────────────────────────
def chronological_split(
    feat_df: pd.DataFrame,
    target_col: str = TARGET_COL,
    train_ratio: float = TRAIN_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split feat_df strictly by row order (oldest -> newest).
    No shuffling, no random state — prevents temporal data leakage.
    Guarantees at least 1 row in the test set even on tiny datasets.
    """
    feature_cols = [c for c in feat_df.columns if c != target_col]
    X = feat_df[feature_cols]
    y = feat_df[target_col]

    split = int(len(feat_df) * train_ratio)
    split = max(1, min(split, len(feat_df) - 1))   # clamp: [1, n-1]

    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


# ── Dataset builder ───────────────────────────────────────────────────────────
def prepare_all_items(
    target_col: str = TARGET_COL,
    n_lags: int = N_LAGS,
) -> list[ItemDataset]:
    """
    Load prices.csv, engineer features, and split for every TARGET_ITEM.
    Items with insufficient data are skipped with an actionable warning.
    """
    raw = load_prices()
    datasets: list[ItemDataset] = []

    for name in TARGET_ITEMS:
        try:
            feat_df = build_features(raw, name, target_col, n_lags)
            X_tr, X_te, y_tr, y_te = chronological_split(feat_df, target_col)
            print(
                f"  [{name}]  "
                f"total={len(feat_df)}  train={len(X_tr)}  test={len(X_te)}"
            )
            datasets.append(ItemDataset(name, X_tr, X_te, y_tr, y_te))
        except ValueError as exc:
            print(f"  [SKIP] {exc}")

    return datasets


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Return RMSE, MAE, and R-squared for a prediction vector."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def update_metrics_json(model_key: str, item_results: dict[str, dict]) -> None:
    """
    Merge item_results into results/metrics.json under model_key.
    Existing entries for other model keys are preserved.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    blob: dict = {}
    if METRICS_FILE.exists():
        blob = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    blob[model_key] = item_results
    METRICS_FILE.write_text(
        json.dumps(blob, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  Metrics  -> {METRICS_FILE.relative_to(BASE_DIR)}")


# ── Plotting ──────────────────────────────────────────────────────────────────
def _safe_stem(text: str) -> str:
    """Strip OS-invalid filename characters; keep Korean glyphs."""
    return re.sub(r'[\[\]\/\\:*?"<>|\s]+', "_", text).strip("_")


def save_plot(
    item_name: str,
    model_key: str,
    y_test: pd.Series,
    y_pred: np.ndarray,
    metrics: dict[str, float],
) -> None:
    """Save an actual-vs-predicted time-series plot to results/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    xs = range(len(y_test))

    ax.plot(xs, y_test.values, label="Actual",    color="#4C72B0", linewidth=1.8)
    ax.plot(xs, y_pred,        label="Predicted", color="#DD8452",
            linewidth=1.5, linestyle="--")

    if isinstance(y_test.index, pd.DatetimeIndex) and len(y_test) > 0:
        step = max(1, len(y_test) // 8)
        ax.set_xticks(list(range(0, len(y_test), step)))
        ax.set_xticklabels(
            [t.strftime("%m-%d %H:%M") for t in y_test.index[::step]],
            rotation=30, ha="right",
        )

    ax.set_title(
        f"{model_key.replace('_', ' ').title()}  |  {item_name}\n"
        f"RMSE={metrics['rmse']:.2f}   MAE={metrics['mae']:.2f}"
        f"   R²={metrics['r2']:.4f}",
        fontsize=11,
    )
    ax.set_xlabel("Test window (chronological)")
    ax.set_ylabel("Price (gold)")
    ax.legend(loc="upper left")
    fig.tight_layout()

    path = PLOTS_DIR / f"{model_key}_{_safe_stem(item_name)}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot     -> {path.relative_to(BASE_DIR)}")
