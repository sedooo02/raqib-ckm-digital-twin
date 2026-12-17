"""
Train Prognosis Forecaster -- Seq2Seq Vital Sign Prediction
==============================================================
Encoder-Decoder GRU for forecasting future vital sign trajectories.

Input:  12h vital sign history (12 timesteps x 7 vitals)
Output: 4-12h predicted future vitals

Also generates risk evolution curves by running forecasted vitals
through a NEWS2 scoring function.

Uses MC-Dropout for uncertainty estimation.

Designed for Google Colab GPU. Upload:
  - mimic_timeseries_v3_with_glucose.csv
  - This script

Usage on Colab:
  1. Upload data to /content/
  2. Runtime > Change runtime type > GPU
  3. !python train_prognosis_forecaster.py

Input:  mimic_timeseries_v3_with_glucose.csv
Output: prognosis_results/
          - forecaster_model.pt
          - prognosis_results.json
"""

import pandas as pd
import numpy as np
import os
import json
import time
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# --- Configuration ---
if os.path.exists('/content'):
    BASE_DIR = '/content'
    print("Running on Google Colab")
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Running locally: {BASE_DIR}")

INPUT_FILE = os.path.join(BASE_DIR, 'mimic_timeseries_v3_with_glucose.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'prognosis_results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configuration
INPUT_WINDOW = 12      # 12h history input
PRED_STEPS = 6         # Predict 6 steps ahead
VITAL_COLS = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']
N_VITALS = len(VITAL_COLS)
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 12
LEARNING_RATE = 0.001
MC_DROPOUT_ITERATIONS = 30  # For uncertainty estimation

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


# =============================================================================
# NEWS2 SCORING (for risk evolution curves)
# =============================================================================

def compute_news2_vector(vitals_array):
    """
    Compute NEWS2 score for an array of vital readings.
    vitals_array: shape (T, 7) -> [HR, SBP, DBP, SpO2, RR, Temp, Glucose]
    Returns: array of NEWS2 scores shape (T,)
    """
    scores = np.zeros(len(vitals_array))

    for t in range(len(vitals_array)):
        hr, sbp, dbp, spo2, rr, temp, glucose = vitals_array[t]
        score = 0

        # Heart Rate
        if hr <= 40 or hr >= 131: score += 3
        elif 111 <= hr <= 130: score += 2
        elif 41 <= hr <= 50 or 91 <= hr <= 110: score += 1

        # Respiratory Rate
        if rr <= 8 or rr >= 25: score += 3
        elif 21 <= rr <= 24: score += 2
        elif 9 <= rr <= 11: score += 1

        # Systolic BP
        if sbp <= 90 or sbp >= 220: score += 3
        elif 91 <= sbp <= 100: score += 2
        elif 101 <= sbp <= 110: score += 1

        # SpO2
        if spo2 <= 91: score += 3
        elif 92 <= spo2 <= 93: score += 2
        elif 94 <= spo2 <= 95: score += 1

        # Temperature
        if temp <= 35.0: score += 3
        elif temp >= 39.1: score += 2
        elif 35.1 <= temp <= 36.0 or 38.1 <= temp <= 39.0: score += 1

        scores[t] = score

    return scores


# =============================================================================
# DATASET
# =============================================================================

class ForecastDataset(Dataset):
    """Dataset for vital sign forecasting."""
    def __init__(self, X, Y):
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def create_forecast_windows(df):
    """Create (input_window, target_window) pairs per patient."""
    print("\nCreating forecast windows...")
    stay_ids = df['stay_id'].unique()
    X_all, Y_all = [], []
    window_sids = []

    for sid in stay_ids:
        patient = df[df['stay_id'] == sid].sort_values('seq_num')
        vitals = patient[VITAL_COLS].values

        if len(vitals) < INPUT_WINDOW + PRED_STEPS:
            continue

        for start in range(len(vitals) - INPUT_WINDOW - PRED_STEPS + 1):
            x = vitals[start:start + INPUT_WINDOW]                           # (12, 7)
            y = vitals[start + INPUT_WINDOW:start + INPUT_WINDOW + PRED_STEPS]  # (6, 7)

            X_all.append(x)
            Y_all.append(y)
            window_sids.append(sid)

    X_all = np.array(X_all)
    Y_all = np.array(Y_all)
    window_sids = np.array(window_sids)

    print(f"  Total windows: {len(X_all)}")
    print(f"  X shape: {X_all.shape} (input)")
    print(f"  Y shape: {Y_all.shape} (target)")

    return X_all, Y_all, window_sids


def normalize_data(X_train, Y_train, X_test, Y_test):
    """Normalize using training set statistics."""
    X_flat = X_train.reshape(-1, N_VITALS)
    means = X_flat.mean(axis=0)
    stds = X_flat.std(axis=0)
    stds[stds == 0] = 1

    X_train_n = (X_train - means) / stds
    X_test_n = (X_test - means) / stds
    Y_train_n = (Y_train - means) / stds
    Y_test_n = (Y_test - means) / stds

    return X_train_n, Y_train_n, X_test_n, Y_test_n, means, stds


# =============================================================================
# MODELS
# =============================================================================

class Seq2SeqForecaster(nn.Module):
    """Encoder-Decoder GRU for vital sign forecasting."""
    def __init__(self, n_features=7, hidden=64, pred_steps=6):
        super().__init__()
        self.pred_steps = pred_steps
        self.n_features = n_features

        # Encoder
        self.encoder = nn.GRU(n_features, hidden, batch_first=True, num_layers=2, dropout=0.2)

        # Decoder
        self.decoder = nn.GRU(n_features, hidden, batch_first=True, num_layers=2, dropout=0.2)

        # Output projection
        self.output = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_features)
        )

    def forward(self, x, teacher_forcing_ratio=0.0, target=None):
        """
        x: (B, T_in, F) encoder input
        target: (B, T_out, F) for teacher forcing during training
        """
        batch_size = x.size(0)

        # Encode
        _, hidden = self.encoder(x)

        # Decode autoregressively
        predictions = []
        decoder_input = x[:, -1:, :]  # Last input timestep

        for t in range(self.pred_steps):
            out, hidden = self.decoder(decoder_input, hidden)
            pred = self.output(out)
            predictions.append(pred)

            # Teacher forcing
            if target is not None and np.random.random() < teacher_forcing_ratio:
                decoder_input = target[:, t:t + 1, :]
            else:
                decoder_input = pred

        return torch.cat(predictions, dim=1)  # (B, pred_steps, n_features)


class SimpleGRUForecaster(nn.Module):
    """Simple GRU that directly predicts flattened output."""
    def __init__(self, n_features=7, hidden=64, pred_steps=6):
        super().__init__()
        self.pred_steps = pred_steps
        self.n_features = n_features

        self.gru = nn.GRU(n_features, hidden, batch_first=True, num_layers=2, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, pred_steps * n_features)
        )

    def forward(self, x, **kwargs):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out.view(-1, self.pred_steps, self.n_features)


# =============================================================================
# TRAINING
# =============================================================================

def train_forecaster(model, train_loader, val_loader, model_name):
    """Train forecasting model with MSE loss."""
    print(f"\n  Training {model_name}...")
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    start_time = time.time()

    for epoch in range(MAX_EPOCHS):
        model.train()
        train_loss = 0

        # Teacher forcing decay
        tf_ratio = max(0.0, 0.5 * (1 - epoch / MAX_EPOCHS))

        for X_batch, Y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            Y_batch = Y_batch.to(DEVICE)

            optimizer.zero_grad()
            predictions = model(X_batch, teacher_forcing_ratio=tf_ratio, target=Y_batch)
            loss = criterion(predictions, Y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        scheduler.step()

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, Y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                Y_batch = Y_batch.to(DEVICE)
                predictions = model(X_batch)
                val_loss += criterion(predictions, Y_batch).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or patience_counter == PATIENCE:
            elapsed = time.time() - start_time
            print(f"    Epoch {epoch + 1}: train={train_loss:.6f}, val={val_loss:.6f}, tf={tf_ratio:.2f} ({elapsed:.0f}s)")

        if patience_counter >= PATIENCE:
            print(f"    Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    print(f"    Training time: {time.time() - start_time:.1f}s")
    return model


def evaluate_forecaster(model, test_loader, means, stds):
    """Evaluate forecasting model with MAE and RMSE in original units."""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, Y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            preds = model(X_batch).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(Y_batch.numpy())

    preds = np.concatenate(all_preds)     # (N, pred_steps, 7) -- normalized
    targets = np.concatenate(all_targets)  # (N, pred_steps, 7) -- normalized

    # Denormalize
    preds_orig = preds * stds + means
    targets_orig = targets * stds + means

    # Per-vital metrics
    metrics = {}
    print(f"\n  Forecasting Performance (original units):")
    print(f"  {'Vital':15s} | {'MAE':>8s} | {'RMSE':>8s}")
    print(f"  {'-' * 15}-+-{'-' * 8}-+-{'-' * 8}")

    for v_idx, vital in enumerate(VITAL_COLS):
        mae = np.mean(np.abs(preds_orig[:, :, v_idx] - targets_orig[:, :, v_idx]))
        rmse = np.sqrt(np.mean((preds_orig[:, :, v_idx] - targets_orig[:, :, v_idx]) ** 2))
        metrics[vital] = {'mae': float(mae), 'rmse': float(rmse)}
        print(f"  {vital:15s} | {mae:8.2f} | {rmse:8.2f}")

    return metrics, preds_orig, targets_orig


def mc_dropout_uncertainty(model, X_sample, means, stds, n_iterations=30):
    """
    Monte Carlo Dropout for uncertainty estimation.
    Run inference multiple times with dropout enabled.
    """
    model.train()  # Enable dropout
    predictions = []

    X_tensor = torch.FloatTensor(X_sample).to(DEVICE)

    with torch.no_grad():
        for _ in range(n_iterations):
            pred = model(X_tensor).cpu().numpy()
            # Denormalize
            pred_orig = pred * stds + means
            predictions.append(pred_orig)

    predictions = np.array(predictions)  # (n_iter, batch, steps, vitals)
    mean_pred = predictions.mean(axis=0)
    std_pred = predictions.std(axis=0)

    model.eval()
    return mean_pred, std_pred


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("PHASE 6: TRAIN PROGNOSIS FORECASTER")
    print("=" * 60)

    # Load data
    print("\nLoading time-series data...")
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found!")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"  Shape: {df.shape}")
    print(f"  Patients: {df['stay_id'].nunique()}")

    # Create forecast windows
    X, Y, window_sids = create_forecast_windows(df)

    # Patient-level split
    print("\nSplitting by patient (80/20)...")
    np.random.seed(42)
    unique_sids = np.unique(window_sids)
    perm = np.random.permutation(len(unique_sids))
    split_idx = int(0.8 * len(unique_sids))
    train_ids = set(unique_sids[perm[:split_idx]])
    train_mask = np.isin(window_sids, list(train_ids))

    X_train, Y_train = X[train_mask], Y[train_mask]
    X_test, Y_test = X[~train_mask], Y[~train_mask]
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # Normalize
    X_train_n, Y_train_n, X_test_n, Y_test_n, means, stds = normalize_data(
        X_train, Y_train, X_test, Y_test
    )
    np.save(os.path.join(OUTPUT_DIR, 'forecast_means.npy'), means)
    np.save(os.path.join(OUTPUT_DIR, 'forecast_stds.npy'), stds)

    # Dataloaders
    train_dataset = ForecastDataset(X_train_n, Y_train_n)
    test_dataset = ForecastDataset(X_test_n, Y_test_n)

    val_size = int(0.1 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # Train both models and compare
    models_to_train = {
        'Seq2Seq_GRU': Seq2SeqForecaster(N_VITALS, 64, PRED_STEPS),
        'Simple_GRU':  SimpleGRUForecaster(N_VITALS, 64, PRED_STEPS),
    }

    all_results = {}

    for name, model in models_to_train.items():
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{'=' * 50}")
        print(f"  {name} ({n_params:,} parameters)")
        print(f"{'=' * 50}")

        trained_model = train_forecaster(model, train_loader, val_loader, name)
        metrics, preds, targets = evaluate_forecaster(trained_model, test_loader, means, stds)
        all_results[name] = metrics

        # Save model
        model_path = os.path.join(OUTPUT_DIR, f'forecaster_{name.lower()}_model.pt')
        torch.save(trained_model.state_dict(), model_path)

    # Select best model by average MAE
    best_name = min(all_results, key=lambda k: np.mean([v['mae'] for v in all_results[k].values()]))
    print(f"\n  Best model: {best_name}")

    # MC-Dropout uncertainty for sample patients
    print("\n  Computing uncertainty estimates (MC-Dropout)...")
    try:
        # Load best model for MC-Dropout
        best_model = models_to_train[best_name]
        best_model.load_state_dict(
            torch.load(os.path.join(OUTPUT_DIR, f'forecaster_{best_name.lower()}_model.pt'),
                        map_location=DEVICE, weights_only=True)
        )

        sample_X = X_test_n[:10]
        mean_pred, std_pred = mc_dropout_uncertainty(
            best_model, sample_X, means, stds, MC_DROPOUT_ITERATIONS
        )

        print(f"  Uncertainty estimates for 10 sample patients:")
        for v_idx, vital in enumerate(VITAL_COLS):
            avg_std = std_pred[:, :, v_idx].mean()
            print(f"    {vital:15s}: avg uncertainty (std) = {avg_std:.2f}")

        # NEWS2-based risk evolution
        print(f"\n  Risk Evolution Curves (NEWS2-based):")
        for p in range(min(3, len(sample_X))):
            # Current vitals (denormalized)
            current_vitals = X_test[:10][p] * 1  # copy
            future_vitals = mean_pred[p]  # (6, 7)

            # Compute NEWS2 trajectory
            current_news2 = compute_news2_vector(current_vitals)
            future_news2 = compute_news2_vector(future_vitals)

            print(f"\n    Patient {p}: NEWS2 history {current_news2[-3:].tolist()} -> forecast {future_news2.tolist()}")
            if future_news2[-1] > current_news2[-1] + 1:
                print(f"      WARNING: Projected deterioration (NEWS2: {current_news2[-1]:.0f} -> {future_news2[-1]:.0f})")
            elif future_news2[-1] < current_news2[-1] - 1:
                print(f"      POSITIVE: Projected improvement (NEWS2: {current_news2[-1]:.0f} -> {future_news2[-1]:.0f})")
            else:
                print(f"      STABLE: No significant change projected")

    except Exception as e:
        print(f"  MC-Dropout uncertainty estimation failed: {e}")

    # Save results
    results_path = os.path.join(OUTPUT_DIR, 'prognosis_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print("PHASE 6 COMPLETE - PROGNOSIS FORECASTING DONE")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
