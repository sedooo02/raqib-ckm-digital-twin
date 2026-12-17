"""
Train Time-Series Diagnosis v2 -- Real-Time Condition Classifier
==================================================================
Multi-head attention-based GRU classifier that predicts clinical
conditions per vital sign from time-series data.

For each of 7 vital signs, classifies future readings into
clinical condition categories (e.g., Normal, Tachycardia, Bradycardia).

Models: AttentionGRU, LSTM, GRU, 1D-CNN (compared)

Designed for Google Colab GPU. Upload:
  - mimic_timeseries_v3_with_glucose.csv
  - This script

Usage on Colab:
  1. Upload mimic_timeseries_v3_with_glucose.csv to /content/
  2. Runtime > Change runtime type > GPU
  3. !python train_diagnosis_realtime_v2.py

Input:  mimic_timeseries_v3_with_glucose.csv
Output: diagnosis_realtime_v2/
          - realtime_best_model.pt
          - realtime_results.json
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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

# --- Configuration ---
if os.path.exists('/content'):
    BASE_DIR = '/content'
    print("Running on Google Colab")
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Running locally: {BASE_DIR}")

INPUT_FILE = os.path.join(BASE_DIR, 'mimic_timeseries_v3_with_glucose.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'diagnosis_realtime_v2')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Model configuration
INPUT_WINDOW = 12      # 12 hours of history
PRED_HORIZON = 4       # Predict 4 hours ahead
VITAL_COLS = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']
N_VITALS = len(VITAL_COLS)
BATCH_SIZE = 256
MAX_EPOCHS = 80
PATIENCE = 10
LEARNING_RATE = 0.001

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


# =============================================================================
# CLINICAL CONDITION DEFINITIONS
# =============================================================================

CONDITION_CLASSES = {
    'heart_rate': [
        (0, 60, 'Abnormal'),       # Bradycardia
        (60, 100, 'Normal'),
        (100, 999, 'Abnormal'),    # Tachycardia
    ],
    'sbp': [
        (0, 90, 'Abnormal'),       # Hypotension
        (90, 140, 'Normal'),
        (140, 999, 'Abnormal'),    # Hypertension
    ],
    'dbp': [
        (0, 60, 'Abnormal'),       # Low DBP
        (60, 90, 'Normal'),
        (90, 999, 'Abnormal'),     # High DBP
    ],
    'spo2': [
        (0, 94, 'Abnormal'),       # Hypoxia
        (94, 100.01, 'Normal'),
    ],
    'resp_rate': [
        (0, 12, 'Abnormal'),       # Bradypnea
        (12, 20, 'Normal'),
        (20, 999, 'Abnormal'),     # Tachypnea
    ],
    'temp_c': [
        (0, 36.0, 'Abnormal'),     # Hypothermia
        (36.0, 37.5, 'Normal'),
        (37.5, 999, 'Abnormal'),   # Fever
    ],
    'glucose': [
        (0, 70, 'Abnormal'),       # Hypoglycemia
        (70, 180, 'Normal'),
        (180, 999, 'Abnormal'),    # Hyperglycemia
    ],
}

# Number of classes per vital (all binary now)
N_CLASSES = {vital: len(set(c[2] for c in classes))
             for vital, classes in CONDITION_CLASSES.items()}

# Build class name lists
CLASS_NAMES = {}
for vital, classes in CONDITION_CLASSES.items():
    seen = []
    for _, _, name in classes:
        if name not in seen:
            seen.append(name)
    CLASS_NAMES[vital] = seen


def value_to_class_idx(value, vital_name):
    """Convert a vital sign value to class index (0=Abnormal, 1=Normal or vice versa)."""
    for lo, hi, name in CONDITION_CLASSES[vital_name]:
        if lo <= value < hi:
            return CLASS_NAMES[vital_name].index(name)
    return len(CLASS_NAMES[vital_name]) - 1


# =============================================================================
# DATASET
# =============================================================================

class VitalConditionDataset(Dataset):
    """PyTorch dataset for vital sign condition classification."""
    def __init__(self, X, Y_labels):
        self.X = torch.FloatTensor(X)
        self.Y = torch.LongTensor(Y_labels)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def create_sliding_windows(df):
    """Create sliding window samples with classification labels per vital."""
    print("\nCreating sliding windows...")
    stay_ids = df['stay_id'].unique()
    X_all, Y_all = [], []
    window_sids = []

    for sid in stay_ids:
        patient = df[df['stay_id'] == sid].sort_values('seq_num')
        vitals = patient[VITAL_COLS].values

        if len(vitals) < INPUT_WINDOW + PRED_HORIZON:
            continue

        for start in range(len(vitals) - INPUT_WINDOW - PRED_HORIZON + 1):
            x = vitals[start:start + INPUT_WINDOW]  # (12, 7)

            # Label: condition class for each vital at end of prediction horizon
            y = np.zeros(N_VITALS, dtype=np.int64)
            future_idx = start + INPUT_WINDOW + PRED_HORIZON - 1
            for v_idx, vital_name in enumerate(VITAL_COLS):
                future_val = vitals[future_idx, v_idx]
                y[v_idx] = value_to_class_idx(future_val, vital_name)

            X_all.append(x)
            Y_all.append(y)
            window_sids.append(sid)

    X_all = np.array(X_all)
    Y_all = np.array(Y_all)
    window_sids = np.array(window_sids)

    print(f"  Total windows: {len(X_all)}")
    print(f"  X shape: {X_all.shape}")
    print(f"  Y shape: {Y_all.shape}")

    # Print class distributions
    for v_idx, vital in enumerate(VITAL_COLS):
        print(f"\n  {vital} class distribution:")
        for c_idx, c_name in enumerate(CLASS_NAMES[vital]):
            count = (Y_all[:, v_idx] == c_idx).sum()
            print(f"    {c_name}: {count} ({count / len(Y_all) * 100:.1f}%)")

    return X_all, Y_all, window_sids


def normalize_inputs(X_train, X_test):
    """Normalize input features using training set statistics."""
    X_flat = X_train.reshape(-1, N_VITALS)
    means = X_flat.mean(axis=0)
    stds = X_flat.std(axis=0)
    stds[stds == 0] = 1
    return (X_train - means) / stds, (X_test - means) / stds, means, stds


# =============================================================================
# MODELS
# =============================================================================

class MultiHeadClassifier(nn.Module):
    """Base class with 7 per-vital classification heads."""
    def __init__(self, shared_dim):
        super().__init__()
        self.shared_fc = nn.Sequential(
            nn.Linear(shared_dim, 128), nn.ReLU(), nn.Dropout(0.2)
        )
        self.heads = nn.ModuleDict()
        for vital in VITAL_COLS:
            n_cls = N_CLASSES[vital]
            self.heads[vital] = nn.Linear(128, n_cls)

    def classify(self, shared_features):
        """Apply classification heads to shared features."""
        h = self.shared_fc(shared_features)
        outputs = {}
        for vital in VITAL_COLS:
            outputs[vital] = self.heads[vital](h)
        return outputs


class AttentionGRUClassifier(MultiHeadClassifier):
    """GRU with temporal attention for interpretable diagnosis."""
    def __init__(self, n_features=7, hidden=64):
        super().__init__(shared_dim=hidden)
        self.gru = nn.GRU(n_features, hidden, batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(0.2)
        self.attention = nn.Sequential(
            nn.Linear(hidden, 32), nn.Tanh(), nn.Linear(32, 1)
        )

    def forward(self, x, return_attention=False):
        gru_out, _ = self.gru(x)  # (B, T, H)
        gru_out = self.dropout(gru_out)
        attn_weights = F.softmax(self.attention(gru_out), dim=1)  # (B, T, 1)
        context = (gru_out * attn_weights).sum(dim=1)  # (B, H)
        outputs = self.classify(context)
        if return_attention:
            return outputs, attn_weights.squeeze(-1)
        return outputs


class GRUClassifier(MultiHeadClassifier):
    """GRU encoder + 7 classification heads."""
    def __init__(self, n_features=7, hidden=64):
        super().__init__(shared_dim=hidden)
        self.gru1 = nn.GRU(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, return_attention=False):
        out, _ = self.gru1(x)
        out = self.dropout(out[:, -1, :])
        return self.classify(out)


class LSTMClassifier(MultiHeadClassifier):
    """LSTM encoder + 7 classification heads."""
    def __init__(self, n_features=7, hidden=64):
        super().__init__(shared_dim=hidden)
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, return_attention=False):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.classify(out)


# =============================================================================
# TRAINING
# =============================================================================

def train_model(model, train_loader, val_loader, model_name):
    """Train multi-head model with combined loss."""
    print(f"\n  Training {model_name}...")
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    # Loss per vital (unweighted for simplicity)
    criteria = {}
    for vital in VITAL_COLS:
        criteria[vital] = nn.CrossEntropyLoss().to(DEVICE)

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    start_time = time.time()

    for epoch in range(MAX_EPOCHS):
        model.train()
        train_loss = 0
        for X_batch, Y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            Y_batch = Y_batch.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(X_batch)

            total_loss = 0
            for v_idx, vital in enumerate(VITAL_COLS):
                total_loss += criteria[vital](outputs[vital], Y_batch[:, v_idx])

            total_loss /= N_VITALS
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += total_loss.item()

        train_loss /= len(train_loader)
        scheduler.step()

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, Y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                Y_batch = Y_batch.to(DEVICE)
                outputs = model(X_batch)
                total_loss = 0
                for v_idx, vital in enumerate(VITAL_COLS):
                    total_loss += criteria[vital](outputs[vital], Y_batch[:, v_idx])
                val_loss += (total_loss / N_VITALS).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or patience_counter == PATIENCE:
            elapsed = time.time() - start_time
            print(f"    Epoch {epoch + 1}: train={train_loss:.4f}, val={val_loss:.4f} ({elapsed:.0f}s)")

        if patience_counter >= PATIENCE:
            print(f"    Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    print(f"    Training time: {time.time() - start_time:.1f}s")
    return model


def evaluate_model(model, test_loader, model_name):
    """Evaluate multi-head model."""
    print(f"\n  Evaluating {model_name}...")
    model.eval()
    all_preds = {v: [] for v in VITAL_COLS}
    all_targets = {v: [] for v in VITAL_COLS}

    with torch.no_grad():
        for X_batch, Y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch)
            for v_idx, vital in enumerate(VITAL_COLS):
                preds = outputs[vital].argmax(dim=-1).cpu().numpy()
                all_preds[vital].append(preds)
                all_targets[vital].append(Y_batch[:, v_idx].numpy())

    metrics = {}
    for vital in VITAL_COLS:
        preds = np.concatenate(all_preds[vital])
        targets = np.concatenate(all_targets[vital])
        acc = accuracy_score(targets, preds)
        f1 = f1_score(targets, preds, average='macro', zero_division=0)
        metrics[vital] = {'accuracy': float(acc), 'f1_macro': float(f1)}
        print(f"    {vital:15s}: Acc={acc:.3f}, F1={f1:.3f}")

    avg_acc = np.mean([m['accuracy'] for m in metrics.values()])
    avg_f1 = np.mean([m['f1_macro'] for m in metrics.values()])
    metrics['average'] = {'accuracy': float(avg_acc), 'f1_macro': float(avg_f1)}
    print(f"    {'AVERAGE':15s}: Acc={avg_acc:.3f}, F1={avg_f1:.3f}")

    return metrics


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("PHASE 4: TRAIN REALTIME DIAGNOSIS v2")
    print("=" * 60)

    # Load data
    print("\nLoading time-series data...")
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found!")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"  Shape: {df.shape}")
    print(f"  Patients: {df['stay_id'].nunique()}")

    # Create sliding windows
    X, Y, window_sids = create_sliding_windows(df)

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
    X_train_n, X_test_n, means, stds = normalize_inputs(X_train, X_test)
    np.save(os.path.join(OUTPUT_DIR, 'realtime_means.npy'), means)
    np.save(os.path.join(OUTPUT_DIR, 'realtime_stds.npy'), stds)

    # Dataloaders
    train_dataset = VitalConditionDataset(X_train_n, Y_train)
    test_dataset = VitalConditionDataset(X_test_n, Y_test)

    val_size = int(0.1 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # Train models
    models_to_train = {
        'AttentionGRU': AttentionGRUClassifier(N_VITALS, 64),
        'GRU': GRUClassifier(N_VITALS, 64),
        'LSTM': LSTMClassifier(N_VITALS, 64),
    }

    all_results = {}
    for name, model in models_to_train.items():
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{'=' * 50}")
        print(f"  {name} ({n_params:,} parameters)")
        print(f"{'=' * 50}")

        trained_model = train_model(model, train_loader, val_loader, name)
        metrics = evaluate_model(trained_model, test_loader, name)
        all_results[name] = metrics

        model_path = os.path.join(OUTPUT_DIR, f'realtime_{name.lower()}_model.pt')
        torch.save(trained_model.state_dict(), model_path)

    # Summary
    print(f"\n{'=' * 60}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'=' * 60}")
    for name, metrics in all_results.items():
        avg = metrics.get('average', {})
        print(f"  {name:15s}: Avg Acc={avg.get('accuracy', 0):.3f}, Avg F1={avg.get('f1_macro', 0):.3f}")

    best_model = max(all_results, key=lambda k: all_results[k].get('average', {}).get('f1_macro', 0))
    print(f"\n  Best: {best_model}")

    # Save results
    with open(os.path.join(OUTPUT_DIR, 'realtime_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print("PHASE 4 COMPLETE - REALTIME DIAGNOSIS TRAINING DONE")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
