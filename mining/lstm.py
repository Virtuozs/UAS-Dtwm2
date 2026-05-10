"""
DONGO — Phase 3c: LSTM — Brent Crude Price Prediction
======================================================
Predicts monthly average Brent crude price (USD/barrel) using a
single-layer LSTM trained on a 12-month sliding window of Brent,
WTI, and Henry Hub prices.

Run with:
    uv run python mining/lstm.py

Dependencies (add if not installed):
    uv add torch

Outputs:
    mining/lstm_results.csv              — test set: date, actual, predicted, residual
    mining/lstm_model.pt                 — serialised PyTorch model state dict
    mining/plots/lstm_actual_vs_predicted.png
    mining/plots/lstm_residuals.png
    mining/plots/lstm_vs_regression.png  — direct comparison chart

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL DESIGN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Architecture
------------
  Input  : (batch, 12, 3)  — 12-month sliding window, 3 benchmark features
  LSTM   : 64 hidden units, 1 layer, batch_first=True
  Dropout: 0.2 (applied after LSTM output, before linear layer)
  Linear : 64 → 1  (predicts next month's Brent avg)
  Loss   : MSELoss
  Optimiser: Adam, lr=1e-3
  Epochs : 200 with early stopping (patience=20)

Why a 12-month window?
  Oil prices have strong annual seasonality and multi-month momentum.
  A 12-month lookback captures one full seasonal cycle and gives the LSTM
  enough history to distinguish genuine trend changes from noise. Shorter
  windows (3–6 months) miss seasonal context; longer windows (24 months)
  add training complexity without meaningful gain on monthly data.

Why 3 input features (Brent, WTI, Henry Hub)?
  Brent alone would work, but including WTI and Henry Hub gives the LSTM
  cross-benchmark context. When WTI and Brent diverge (e.g. during
  pipeline bottlenecks), that spread is a signal the model can learn from.
  Henry Hub provides a gas market signal — while its link to oil is weaker,
  it helps the LSTM distinguish energy demand shocks from pure oil supply
  events.

Why LSTM over Linear Regression for this problem?
  Linear Regression assumes the relationship between features and price is
  constant over time. Oil pricing is non-linear — a $10 move at $30/barrel
  is a very different market event than a $10 move at $110/barrel. LSTM
  maintains a hidden state across the input sequence, learning which past
  months matter most for the current prediction without manual lag selection.
  This makes it more robust to regime changes (pre/post-2008, COVID, 2022
  geopolitical shock) where the autocorrelation structure of prices shifts.

Train/test split
----------------
  Same boundary as regression.py: March 2020 (80/20 time-ordered split).
  This ensures RMSE and R² are directly comparable between the two models.

Expected performance vs Linear Regression
  Linear Regression: RMSE $3.32, R² 0.972 (already very strong)
  LSTM target      : RMSE < $3.32, R² > 0.972
  The LSTM advantage should be most visible around the COVID crash
  (March–April 2020) and the 2022 Russia-Ukraine spike — months where
  linear autocorrelation fails but sequence context helps.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MINING_DIR = PROJECT_ROOT / "mining"
PLOTS_DIR = MINING_DIR / "plots"

WINDOW_SIZE = 12        # months of history fed into the LSTM per sample
HIDDEN_SIZE = 64        # LSTM hidden units
DROPOUT = 0.2           # dropout rate after LSTM output
EPOCHS = 200            # maximum training epochs
PATIENCE = 20           # early stopping patience (epochs without improvement)
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
TRAIN_RATIO = 0.80      # same split as regression.py for direct comparison
RANDOM_STATE = 42

# Benchmark columns used as LSTM input features
FEATURE_BENCHMARKS = ["Brent", "WTI", "Henry Hub"]
TARGET_COL = "Brent"    # column in monthly pivot we are predicting

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score

from db import query


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ---------------------------------------------------------------------------
# 1. Extract
# ---------------------------------------------------------------------------

def extract() -> pd.DataFrame:
    """
    Pull daily spot prices for Brent, WTI, and Henry Hub from fact_price.
    Returns a tidy DataFrame: price_date, benchmark, price_usd.
    """
    df = query(
        """
        SELECT price_date, benchmark, price_usd
        FROM fact_price
        WHERE benchmark IN ('Brent', 'WTI', 'Henry Hub')
          AND price_usd IS NOT NULL
        ORDER BY price_date
        """
    )
    df["price_date"] = pd.to_datetime(df["price_date"])
    print(f"[extract] daily price rows : {len(df):,}")
    print(f"[extract] date range       : {df['price_date'].min().date()} → {df['price_date'].max().date()}")
    return df


# ---------------------------------------------------------------------------
# 2. Transform — monthly pivot + MinMaxScaler + sliding window
# ---------------------------------------------------------------------------

def build_monthly_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate daily prices to monthly averages and pivot benchmarks to columns.

    Returns DataFrame with columns: date, Brent, WTI, Henry Hub
    Rows with any NaN benchmark are dropped (months where one series
    has no data — typically early Henry Hub history before 1997).
    """
    df = df.copy()
    df["year"] = df["price_date"].dt.year
    df["month"] = df["price_date"].dt.month

    monthly = (
        df.groupby(["year", "month", "benchmark"])["price_usd"]
        .mean()
        .reset_index()
    )

    pivot = monthly.pivot_table(
        index=["year", "month"],
        columns="benchmark",
        values="price_usd",
        aggfunc="mean",
    ).reset_index()
    pivot.columns.name = None

    pivot["date"] = pd.to_datetime(
        pivot["year"].astype(str) + "-"
        + pivot["month"].astype(str).str.zfill(2) + "-01"
    )
    pivot = pivot.sort_values("date").reset_index(drop=True)

    # Drop months where any benchmark is missing
    before = len(pivot)
    pivot = pivot.dropna(subset=FEATURE_BENCHMARKS).reset_index(drop=True)
    print(f"[transform] monthly rows after dropna: {len(pivot)} (dropped {before - len(pivot)})")
    print(f"[transform] date range: {pivot['date'].min().date()} → {pivot['date'].max().date()}")
    return pivot


def make_sequences(
    values: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a 2-D array (months × features) into overlapping sequences.

    Each sample X[i] = values[i : i+window]  shape (window, n_features)
    Each label y[i] = values[i+window, 0]    scalar — next month's Brent

    The Brent column is assumed to be index 0 (set by FEATURE_BENCHMARKS order).
    """
    X, y = [], []
    for i in range(len(values) - window):
        X.append(values[i : i + window])           # (window, n_features)
        y.append(values[i + window, 0])             # next-month Brent
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def transform(
    pivot: pd.DataFrame,
) -> tuple[
    np.ndarray, np.ndarray,   # X_train, y_train
    np.ndarray, np.ndarray,   # X_test,  y_test
    MinMaxScaler,             # fitted scaler (for inverse transform)
    pd.Series,                # test dates (for plotting)
    pd.DataFrame,             # full monthly pivot (for comparison plot)
]:
    """
    Scale features, build sliding-window sequences, split train/test.

    Why MinMaxScaler and not StandardScaler?
      LSTM activations (tanh / sigmoid gates) saturate outside [−1, 1].
      MinMaxScaler maps all features to [0, 1], keeping inputs in a range
      where the LSTM gates operate efficiently. StandardScaler can produce
      values well outside this range during price spikes.

    Split logic
      We split the *monthly pivot* at TRAIN_RATIO before building sequences,
      so the test set covers exactly the same calendar months as regression.py.
      The WINDOW_SIZE months immediately before the split boundary are included
      in training sequences but their labels fall in the training period.
    """
    # Scale all benchmark columns together so relative price levels are preserved
    raw_values = pivot[FEATURE_BENCHMARKS].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(raw_values)    # shape: (n_months, 3)

    # Time-ordered split on the scaled pivot (before sequencing)
    split_idx = int(len(scaled) * TRAIN_RATIO)
    train_scaled = scaled[:split_idx]
    # Test sequences need the last WINDOW_SIZE rows of training data as context
    test_scaled = scaled[split_idx - WINDOW_SIZE:]

    X_train, y_train = make_sequences(train_scaled, WINDOW_SIZE)
    X_test_raw, y_test_raw = make_sequences(test_scaled, WINDOW_SIZE)

    # Dates for the test predictions
    # Each y[i] corresponds to pivot row (split_idx + i)
    test_dates = pivot["date"].iloc[split_idx:].reset_index(drop=True)

    print(f"[transform] train sequences : {len(X_train)}")
    print(f"[transform] test  sequences : {len(X_test_raw)}")
    print(
        f"[transform] train period: "
        f"{pivot['date'].iloc[WINDOW_SIZE].date()} → "
        f"{pivot['date'].iloc[split_idx - 1].date()}"
    )
    print(
        f"[transform] test  period: "
        f"{test_dates.iloc[0].date()} → "
        f"{test_dates.iloc[-1].date()}"
    )

    return X_train, y_train, X_test_raw, y_test_raw, scaler, test_dates, pivot


# ---------------------------------------------------------------------------
# 3. Model definition
# ---------------------------------------------------------------------------

class BrentLSTM(nn.Module):
    """
    Single-layer LSTM for univariate-output time series prediction.

    Input shape  : (batch, seq_len, n_features)  → (batch, 12, 3)
    Output shape : (batch, 1)                    → next-month Brent (scaled)

    Architecture choice:
      One LSTM layer is sufficient for monthly data with a 12-step window.
      Stacking two layers rarely improves performance on datasets this size
      (~350 samples) and risks overfitting. The Dropout layer after the LSTM
      output acts as regularisation — it randomly zeros 20% of the hidden
      state before the final linear projection during training.
    """

    def __init__(self, n_features: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # lstm_out: (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)
        # Take only the last timestep's output — it summarises the full sequence
        last_out = lstm_out[:, -1, :]          # (batch, hidden_size)
        dropped = self.dropout(last_out)
        return self.linear(dropped).squeeze(-1) # (batch,)


# ---------------------------------------------------------------------------
# 4. Fit — training loop with early stopping
# ---------------------------------------------------------------------------

def fit(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[BrentLSTM, list[float]]:
    """
    Train the LSTM with Adam optimiser and early stopping.

    Early stopping
      If validation loss does not improve for PATIENCE consecutive epochs,
      training stops and the best model weights are restored. This prevents
      overfitting on the small training set (~278 samples) without requiring
      a fixed epoch count.

    Validation split
      Last 10% of training sequences used as an in-training validation set
      (time-ordered, not shuffled) to monitor generalisation during training.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[fit] device: {device}")

    # Validation split — last 10% of training data
    val_split = int(len(X_train) * 0.9)
    X_tr = torch.tensor(X_train[:val_split])
    y_tr = torch.tensor(y_train[:val_split])
    X_val = torch.tensor(X_train[val_split:])
    y_val = torch.tensor(y_train[val_split:])

    train_ds = TensorDataset(X_tr, y_tr)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = BrentLSTM(
        n_features=len(FEATURE_BENCHMARKS),
        hidden_size=HIDDEN_SIZE,
        dropout=DROPOUT,
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0
    train_losses: list[float] = []

    print(f"[fit] training LSTM — max {EPOCHS} epochs, patience={PATIENCE}")
    print(f"      architecture: input({len(FEATURE_BENCHMARKS)}) → LSTM({HIDDEN_SIZE}) → dropout({DROPOUT}) → Linear(1)")

    for epoch in range(1, EPOCHS + 1):
        # --- Training ---
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimiser.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            # Gradient clipping — prevents exploding gradients common in RNNs
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            epoch_loss += loss.item() * len(X_batch)
        epoch_loss /= len(X_tr)
        train_losses.append(epoch_loss)

        # --- Validation ---
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val.to(device))
            val_loss = criterion(val_pred, y_val.to(device)).item()

        # --- Early stopping ---
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 20 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{EPOCHS}  train_loss={epoch_loss:.6f}  val_loss={val_loss:.6f}  patience={patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print(f"[fit] early stopping at epoch {epoch} (best val_loss={best_val_loss:.6f})")
            break

    # Restore best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)
    print(f"[fit] training complete — best val_loss: {best_val_loss:.6f}")

    return model, train_losses


# ---------------------------------------------------------------------------
# 5. Evaluate — inverse transform, metrics, plots
# ---------------------------------------------------------------------------

def _inverse_brent(scaled_values: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """
    Inverse-transform Brent predictions back to USD/barrel.

    MinMaxScaler was fitted on all 3 features simultaneously, so to invert
    a single feature (Brent = column 0) we pad with zeros for the other
    columns, inverse_transform the full matrix, then extract column 0.
    """
    n = len(scaled_values)
    padded = np.zeros((n, len(FEATURE_BENCHMARKS)), dtype=np.float32)
    padded[:, 0] = scaled_values
    return scaler.inverse_transform(padded)[:, 0]


def evaluate(
    model: BrentLSTM,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: MinMaxScaler,
    test_dates: pd.Series,
    pivot: pd.DataFrame,
    train_losses: list[float],
) -> tuple[pd.DataFrame, float, float]:
    """
    Compute metrics, generate all plots, return test results DataFrame.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    model.eval()
    with torch.no_grad():
        y_pred_train_scaled = model(torch.tensor(X_train).to(device)).cpu().numpy()
        y_pred_test_scaled = model(torch.tensor(X_test).to(device)).cpu().numpy()

    # Inverse transform to USD/barrel
    y_train_actual = _inverse_brent(y_train, scaler)
    y_test_actual = _inverse_brent(y_test, scaler)
    y_pred_train = _inverse_brent(y_pred_train_scaled, scaler)
    y_pred_test = _inverse_brent(y_pred_test_scaled, scaler)

    # Metrics
    rmse_train = np.sqrt(mean_squared_error(y_train_actual, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(y_test_actual, y_pred_test))
    r2_train = r2_score(y_train_actual, y_pred_train)
    r2_test = r2_score(y_test_actual, y_pred_test)

    print("\n── LSTM Model Performance ───────────────────────────────────")
    print(f"  Train  RMSE: ${rmse_train:.2f}/barrel   R²: {r2_train:.4f}")
    print(f"  Test   RMSE: ${rmse_test:.2f}/barrel   R²: {r2_test:.4f}")

    # Dates for train predictions
    split_idx = int(len(pivot) * TRAIN_RATIO)
    train_dates = pivot["date"].iloc[WINDOW_SIZE:split_idx].reset_index(drop=True)

    # ── Plot 1: Training loss curve ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(train_losses, color="#1E88E5", linewidth=1.5, label="Train Loss (MSE, scaled)")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss (scaled space)", fontsize=11)
    ax.set_title("LSTM Training Loss Curve", fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lstm_training_loss.png", dpi=150)
    plt.close(fig)
    print(f"[evaluate] training loss curve → {PLOTS_DIR / 'lstm_training_loss.png'}")

    # ── Plot 2: Actual vs Predicted ──────────────────────────────────────
    full_actual_dates = pivot["date"]
    full_actual_prices = pivot["Brent"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(full_actual_dates, full_actual_prices,
            color="#455A64", linewidth=1.2, alpha=0.7, label="Actual Brent Price")
    ax.plot(train_dates, y_pred_train,
            color="#1E88E5", linewidth=1.0, linestyle="--", alpha=0.6,
            label="Predicted (Train)")
    ax.plot(test_dates, y_pred_test,
            color="#E53935", linewidth=1.8,
            label=f"Predicted (Test) — RMSE ${rmse_test:.2f}")
    ax.axvspan(test_dates.iloc[0], test_dates.iloc[-1],
               alpha=0.06, color="#E53935", label="Test period")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Brent Crude Price (USD/barrel)", fontsize=11)
    ax.set_title("Brent Crude Price — Actual vs LSTM Prediction", fontsize=13)
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lstm_actual_vs_predicted.png", dpi=150)
    plt.close(fig)
    print(f"[evaluate] actual vs predicted → {PLOTS_DIR / 'lstm_actual_vs_predicted.png'}")

    # ── Plot 3: Residuals ────────────────────────────────────────────────
    residuals = y_test_actual - y_pred_test

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred_test, residuals,
                    alpha=0.6, color="#1E88E5", edgecolors="white", s=40)
    axes[0].axhline(0, color="#E53935", linewidth=1.2, linestyle="--")
    axes[0].set_xlabel("Predicted Price (USD/barrel)", fontsize=11)
    axes[0].set_ylabel("Residual (Actual − Predicted)", fontsize=11)
    axes[0].set_title("Residuals vs Predicted — Test Set", fontsize=12)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(test_dates.values, residuals, color="#43A047", linewidth=1.2)
    axes[1].axhline(0, color="#E53935", linewidth=1.2, linestyle="--")
    axes[1].fill_between(test_dates.values, residuals, 0, alpha=0.15, color="#43A047")
    axes[1].set_xlabel("Date", fontsize=11)
    axes[1].set_ylabel("Residual (USD/barrel)", fontsize=11)
    axes[1].set_title("Residuals over Time — Test Set", fontsize=12)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].grid(True, alpha=0.25)

    fig.suptitle(f"LSTM Residual Analysis  (Test R² = {r2_test:.4f})", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lstm_residuals.png", dpi=150)
    plt.close(fig)
    print(f"[evaluate] residuals → {PLOTS_DIR / 'lstm_residuals.png'}")

    # ── Plot 4: LSTM vs Linear Regression comparison ─────────────────────
    regression_results_path = MINING_DIR / "regression_results.csv"
    if regression_results_path.exists():
        reg_df = pd.read_csv(regression_results_path, parse_dates=["date"])

        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=False)

        # Top panel — both predictions vs actual
        axes[0].plot(test_dates, y_test_actual,
                     color="#455A64", linewidth=1.5, label="Actual Brent", zorder=3)
        axes[0].plot(test_dates, y_pred_test,
                     color="#E53935", linewidth=1.5, linestyle="-",
                     label=f"LSTM  (RMSE ${rmse_test:.2f}, R²={r2_test:.4f})", zorder=2)
        axes[0].plot(reg_df["date"], reg_df["predicted"],
                     color="#1E88E5", linewidth=1.5, linestyle="--",
                     label=f"Linear Reg  (RMSE $3.32, R²=0.9720)", zorder=1)
        axes[0].set_ylabel("Brent Price (USD/barrel)", fontsize=11)
        axes[0].set_title("LSTM vs Linear Regression — Test Set Predictions", fontsize=13)
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.25)
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # Bottom panel — residual comparison
        lstm_resid = y_test_actual - y_pred_test
        reg_resid = reg_df["residual"].values

        # Align on shared dates in case lengths differ slightly
        min_len = min(len(lstm_resid), len(reg_resid))
        shared_dates = test_dates.iloc[:min_len]

        axes[1].plot(shared_dates, lstm_resid[:min_len],
                     color="#E53935", linewidth=1.2, label="LSTM residuals")
        axes[1].plot(shared_dates, reg_resid[:min_len],
                     color="#1E88E5", linewidth=1.2, linestyle="--",
                     label="Linear Regression residuals")
        axes[1].axhline(0, color="#FFFFFF", linewidth=0.8, alpha=0.4)
        axes[1].set_xlabel("Date", fontsize=11)
        axes[1].set_ylabel("Residual (USD/barrel)", fontsize=11)
        axes[1].set_title("Residual Comparison — LSTM vs Linear Regression", fontsize=12)
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.25)
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "lstm_vs_regression.png", dpi=150)
        plt.close(fig)
        print(f"[evaluate] comparison plot → {PLOTS_DIR / 'lstm_vs_regression.png'}")
    else:
        print("[evaluate] regression_results.csv not found — skipping comparison plot")

    # Largest residual
    worst_idx = np.argmax(np.abs(residuals))
    worst_date = test_dates.iloc[worst_idx]
    worst_residual = residuals[worst_idx]
    print(f"\n[evaluate] largest test residual: ${worst_residual:+.2f}/barrel in {worst_date.strftime('%B %Y')}")

    # Build results DataFrame
    results = pd.DataFrame({
        "date": test_dates.values,
        "actual": y_test_actual,
        "predicted": y_pred_test,
        "residual": residuals,
    })

    return results, rmse_test, r2_test


# ---------------------------------------------------------------------------
# 6. Save
# ---------------------------------------------------------------------------

def save(
    model: BrentLSTM,
    results: pd.DataFrame,
    rmse_test: float,
    r2_test: float,
) -> None:
    """
    Write:
    - mining/lstm_results.csv
    - mining/lstm_model.pt  (state dict — load with BrentLSTM + load_state_dict)
    """
    MINING_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(MINING_DIR / "lstm_results.csv", index=False)
    print(f"[save] lstm_results.csv → {MINING_DIR / 'lstm_results.csv'}")

    torch.save(model.state_dict(), MINING_DIR / "lstm_model.pt")
    print(f"[save] lstm_model.pt → {MINING_DIR / 'lstm_model.pt'}")


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("DONGO — Phase 3c: Brent Price LSTM")
    print("=" * 60)

    # 1. Extract
    raw = extract()

    # 2. Transform
    pivot = build_monthly_pivot(raw)
    X_train, y_train, X_test, y_test, scaler, test_dates, pivot = transform(pivot)

    # 3. Fit
    model, train_losses = fit(X_train, y_train)

    # 4. Evaluate
    results, rmse_test, r2_test = evaluate(
        model, X_train, y_train, X_test, y_test,
        scaler, test_dates, pivot, train_losses,
    )

    # 5. Save
    save(model, results, rmse_test, r2_test)

    # ── Final comparison table ────────────────────────────────────────────
    print("\n── Model Comparison: LSTM vs Linear Regression ──────────────")
    print(f"  {'Model':<25} {'Test RMSE':>12} {'Test R²':>10}")
    print(f"  {'-'*25} {'-'*12} {'-'*10}")
    print(f"  {'Linear Regression':<25} {'$3.32/bbl':>12} {'0.9720':>10}")
    print(f"  {'LSTM':<25} ${rmse_test:.2f}/bbl{'':<3} {r2_test:.4f}")

    winner = "LSTM" if rmse_test < 3.32 else "Linear Regression"
    print(f"\n  → {winner} achieves lower test RMSE on this dataset.")
    print(
        "\n  Note: The two models are complementary, not competing."
        "\n  Linear Regression provides interpretable coefficients;"
        "\n  LSTM captures non-linear sequence patterns. Both are"
        "\n  reported in the dashboard's Data Mining Results page."
    )

    print("\n✓ Phase 3c complete.")
    print(f"  Plots   → {PLOTS_DIR}")
    print(f"  Results → {MINING_DIR / 'lstm_results.csv'}")
    print(f"  Model   → {MINING_DIR / 'lstm_model.pt'}")


if __name__ == "__main__":
    main()