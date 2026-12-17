"""
Train Risk Trajectory v2 -- Multi-Modal Fusion (Vitals + Static)
================================================================
Predicts patient composite risk level (Low/Medium/High) from:
  - TEMPORAL: 48h vital sign sequences (HR, SBP, DBP, SpO2, RR, Temp, Glucose)
  - STATIC:   Patient context (labs, demographics, medications, disease flags)

Architecture: GRU-Context (GRU encodes vitals → concat with static → predict risk)
Evaluation:   Early prediction at hours 12, 24, 36, 48

Input:
  - mimic_timeseries_v3_with_glucose.csv  (temporal vitals)
  - mimic_digital_twin_cleaned.csv        (static features + composite risk label)

Output:
  - risk_results_v2/  (models, metrics, comparison)

Usage (GPU recommended):
  python train_risk_trajectory_v2.py
"""

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

# --- Configuration ---
if os.path.exists('/content'):
    BASE_DIR = '/content'
    print("Running on Google Colab")
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Running locally: {BASE_DIR}")

TS_FILE = os.path.join(BASE_DIR, 'mimic_timeseries_v3_with_glucose.csv')
STATIC_FILE = os.path.join(BASE_DIR, 'mimic_digital_twin_cleaned.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'risk_results_v2')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

SEED = 42
BATCH_SIZE = 256
EPOCHS = 80
PATIENCE = 10
LR = 0.001

# Columns to exclude from static features
EXCLUDE_STATIC = [
    'subject_id', 'hadm_id', 'stay_id',
    'risk_level', 'risk_label', 'final_news2_score',
    'composite_risk_score', 'composite_risk_label',
    'admittime', 'admission_type', 'admission_location', 'discharge_location',
    'diagnosed_diseases',
]

# Vital sign columns in time-series data
VITAL_COLS = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']

# Prediction horizons: how many hours of vitals to use
HORIZONS = [12, 24, 36, 48]


# =============================================================================
# DATASET
# =============================================================================

class MultiModalDataset(Dataset):
    """Dataset combining temporal vitals and static patient features."""

    def __init__(self, vital_sequences, static_features, labels):
        self.vitals = torch.FloatTensor(vital_sequences)
        self.static = torch.FloatTensor(static_features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.vitals[idx], self.static[idx], self.labels[idx]


# =============================================================================
# MODEL: GRU-Context (Multi-Modal Fusion)
# =============================================================================

class GRUContext(nn.Module):
    """
    GRU encoder for vital signs + static feature fusion.

    Architecture:
      Vitals (48×7) → GRU → hidden state (64)
      Static (~50)  → FC  → embedding (32)
      [GRU_hidden ; Static_embed] → FC → 3-class risk
    """

    def __init__(self, n_vitals, n_static, hidden_size=64, static_embed=32,
                 n_classes=3, dropout=0.3, bidirectional=False):
        super().__init__()

        self.bidirectional = bidirectional
        direction_mult = 2 if bidirectional else 1

        # Temporal encoder
        self.gru = nn.GRU(
            input_size=n_vitals,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional
        )

        # Static encoder
        self.static_encoder = nn.Sequential(
            nn.Linear(n_static, static_embed * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(static_embed * 2, static_embed),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Fusion classifier
        fusion_size = hidden_size * direction_mult + static_embed
        self.classifier = nn.Sequential(
            nn.Linear(fusion_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )

    def forward(self, vitals, static):
        # Temporal encoding
        gru_out, _ = self.gru(vitals)  # (batch, seq_len, hidden*dir)
        temporal_repr = gru_out[:, -1, :]  # Last timestep

        # Static encoding
        static_repr = self.static_encoder(static)

        # Fusion
        combined = torch.cat([temporal_repr, static_repr], dim=1)
        logits = self.classifier(combined)
        return logits


# =============================================================================
# DATA PREPARATION
# =============================================================================

def prepare_data():
    """Load and merge temporal + static data."""
    print("\n--- Loading Data ---")

    # Load time-series
    print(f"  Loading {TS_FILE}...")
    ts = pd.read_csv(TS_FILE)
    print(f"    Shape: {ts.shape}, Patients: {ts['subject_id'].nunique()}")

    # Load static features
    print(f"  Loading {STATIC_FILE}...")
    static_df = pd.read_csv(STATIC_FILE)
    print(f"    Shape: {static_df.shape}")

    # Determine target column
    if 'composite_risk_label' in static_df.columns:
        target_col = 'composite_risk_label'
        print(f"  Using composite risk label")
    else:
        target_col = 'risk_label'
        print(f"  composite_risk_label not found, building from NEWS2...")
        # Build composite risk from NEWS2 + labs (simplified version)
        news2 = static_df['final_news2_score'].clip(0, 20)
        news2_norm = (news2 / 20) * 100 * 0.4

        # Lab component (simplified)
        lab_score = pd.Series(0.0, index=static_df.index)
        if 'lab_creatinine' in static_df.columns:
            lab_score += np.clip((static_df['lab_creatinine'] - 1.2) / 3.0, 0, 1) * 10
        if 'lab_hba1c' in static_df.columns:
            lab_score += np.clip((static_df['lab_hba1c'] - 5.7) / 6.0, 0, 1) * 10
        if 'lab_hemoglobin' in static_df.columns:
            lab_score += np.clip((12 - static_df['lab_hemoglobin']) / 6.0, 0, 1) * 10
        lab_norm = lab_score * 0.3

        # Comorbidity component
        comor_score = pd.Series(0.0, index=static_df.index)
        for col in ['has_diabetes', 'has_hypertension', 'has_ckd']:
            if col in static_df.columns:
                comor_score += static_df[col] * 15
        comor_norm = np.clip(comor_score / 45 * 100, 0, 100) * 0.2

        # Treatment component
        treat_score = pd.Series(0.0, index=static_df.index)
        for col in ['on_dialysis', 'on_insulin', 'on_anticoagulant']:
            if col in static_df.columns:
                treat_score += static_df[col] * 15
        treat_norm = np.clip(treat_score / 45 * 100, 0, 100) * 0.1

        composite = news2_norm + lab_norm + comor_norm + treat_norm
        critical_thr = composite.quantile(0.75)
        static_df['composite_risk_label'] = np.where(
            composite >= critical_thr, 'Critical', 'Stable'
        )
        target_col = 'composite_risk_label'

    # Encode labels
    le = LabelEncoder()
    labels_per_patient = static_df[['subject_id', target_col]].copy()
    labels_per_patient['label_encoded'] = le.fit_transform(labels_per_patient[target_col])
    print(f"  Classes: {list(le.classes_)}")
    print(f"  Distribution:")
    for cls in le.classes_:
        count = (labels_per_patient[target_col] == cls).sum()
        print(f"    {cls}: {count} ({count/len(labels_per_patient)*100:.1f}%)")

    # Get static features (exclude IDs, targets, text)
    all_targets = [c for c in static_df.columns if c.startswith('target_')]
    static_feature_cols = [
        c for c in static_df.columns
        if c not in EXCLUDE_STATIC
        and c not in all_targets
        and pd.api.types.is_numeric_dtype(static_df[c])
    ]
    print(f"  Static features: {len(static_feature_cols)}")

    # Impute + scale static features
    static_imputer = SimpleImputer(strategy='median')
    static_scaler = StandardScaler()
    static_values = static_imputer.fit_transform(static_df[static_feature_cols])
    static_values = static_scaler.fit_transform(static_values)

    # Build per-patient static feature dict
    patient_static = {}
    for i, sid in enumerate(static_df['subject_id'].values):
        patient_static[sid] = static_values[i]

    # Build per-patient vital sequences (48 × 7)
    print("\n--- Building Vital Sequences ---")
    vital_scaler = StandardScaler()

    # Get unique patients in consistent order
    patients = ts['subject_id'].unique()
    n_patients = len(patients)
    n_hours = 48
    n_vitals = len(VITAL_COLS)

    # Fill vital array
    vital_array = np.zeros((n_patients, n_hours, n_vitals))
    patient_labels = np.zeros(n_patients, dtype=int)
    patient_ids = np.zeros(n_patients, dtype=int)
    static_array = np.zeros((n_patients, len(static_feature_cols)))

    label_dict = dict(zip(labels_per_patient['subject_id'], labels_per_patient['label_encoded']))

    for idx, pid in enumerate(patients):
        p_data = ts[ts['subject_id'] == pid].sort_values('seq_num')
        for j, vcol in enumerate(VITAL_COLS):
            vals = p_data[vcol].values[:n_hours]
            vital_array[idx, :len(vals), j] = vals

        patient_labels[idx] = label_dict.get(pid, 0)
        patient_ids[idx] = pid

        if pid in patient_static:
            static_array[idx] = patient_static[pid]

    # Scale vitals
    vital_reshaped = vital_array.reshape(-1, n_vitals)
    vital_reshaped = vital_scaler.fit_transform(vital_reshaped)
    vital_array = vital_reshaped.reshape(n_patients, n_hours, n_vitals)

    # Handle NaN
    vital_array = np.nan_to_num(vital_array, 0)
    static_array = np.nan_to_num(static_array, 0)

    print(f"  Vital array: {vital_array.shape}")
    print(f"  Static array: {static_array.shape}")
    print(f"  Labels: {patient_labels.shape}")

    return {
        'vitals': vital_array,
        'static': static_array,
        'labels': patient_labels,
        'patient_ids': patient_ids,
        'n_vitals': n_vitals,
        'n_static': len(static_feature_cols),
        'n_classes': len(le.classes_),
        'classes': list(le.classes_),
        'le': le,
        'static_feature_cols': static_feature_cols,
    }


def train_and_evaluate(data, horizon, model_type='GRU'):
    """Train and evaluate model for a specific prediction horizon."""
    print(f"\n{'=' * 50}")
    print(f"  {model_type} @ {horizon}h (using first {horizon}h of vitals + static)")
    print(f"{'=' * 50}")

    vitals = data['vitals'][:, :horizon, :]  # First N hours only
    static = data['static']
    labels = data['labels']
    patient_ids = data['patient_ids']

    # Patient-level split (80/20)
    np.random.seed(SEED)
    n = len(labels)
    indices = np.random.permutation(n)
    split = int(0.8 * n)
    train_idx, test_idx = indices[:split], indices[split:]

    # Further split train into train/val (90/10 of train)
    val_split = int(0.9 * len(train_idx))
    val_idx = train_idx[val_split:]
    train_idx = train_idx[:val_split]

    train_ds = MultiModalDataset(vitals[train_idx], static[train_idx], labels[train_idx])
    val_ds = MultiModalDataset(vitals[val_idx], static[val_idx], labels[val_idx])
    test_ds = MultiModalDataset(vitals[test_idx], static[test_idx], labels[test_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # Class weights
    class_counts = np.bincount(labels[train_idx], minlength=data['n_classes'])
    weights = len(train_idx) / (data['n_classes'] * class_counts + 1e-8)
    weights = torch.FloatTensor(weights).to(DEVICE)
    print(f"  Class weights: {[f'{w:.2f}' for w in weights.cpu().numpy()]}")

    # Model
    bidirectional = (model_type == 'BiLSTM')
    model = GRUContext(
        n_vitals=data['n_vitals'],
        n_static=data['n_static'],
        hidden_size=64,
        static_embed=32,
        n_classes=data['n_classes'],
        dropout=0.3,
        bidirectional=bidirectional
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # Training
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0
        for v_batch, s_batch, y_batch in train_loader:
            v_batch = v_batch.to(DEVICE)
            s_batch = s_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            logits = model(v_batch, s_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for v_batch, s_batch, y_batch in val_loader:
                v_batch = v_batch.to(DEVICE)
                s_batch = s_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)
                logits = model(v_batch, s_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        scheduler.step(val_loss)

        if epoch % 5 == 0:
            print(f"    Epoch {epoch}: train={train_loss:.4f}, val={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, f'trajectory_{model_type}_{horizon}h.pt'))
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"    Early stopping at epoch {epoch}")
                break

    # Load best model
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, f'trajectory_{model_type}_{horizon}h.pt'),
                                      weights_only=True))

    # Evaluate
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for v_batch, s_batch, y_batch in test_loader:
            v_batch = v_batch.to(DEVICE)
            s_batch = s_batch.to(DEVICE)
            logits = model(v_batch, s_batch)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(y_batch.numpy())

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    acc = accuracy_score(all_true, all_preds)
    f1_macro = f1_score(all_true, all_preds, average='macro')
    f1_weighted = f1_score(all_true, all_preds, average='weighted')

    print(f"\n  Results @ {horizon}h:")
    print(f"    Accuracy:    {acc:.4f}")
    print(f"    Macro F1:    {f1_macro:.4f}")
    print(f"    Weighted F1: {f1_weighted:.4f}")

    print(f"\n    Classification Report:")
    print(classification_report(all_true, all_preds, target_names=data['classes']))

    cm = confusion_matrix(all_true, all_preds)
    print(f"    Confusion Matrix:")
    header = ''.join([f'{c:>14s}' for c in [f'Pred {c[:8]}' for c in data['classes']]])
    print(f"{'':>20s}{header}")
    for i, row in enumerate(cm):
        row_str = ''.join([f'{v:>14d}' for v in row])
        print(f"    {data['classes'][i]:>16s}{row_str}")

    return {
        'model_type': model_type,
        'horizon': horizon,
        'accuracy': float(acc),
        'macro_f1': float(f1_macro),
        'weighted_f1': float(f1_weighted),
        'best_val_loss': float(best_val_loss),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("PHASE 2: RISK TRAJECTORY v2 (MULTI-MODAL FUSION)")
    print("=" * 60)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)

    # Prepare data
    data = prepare_data()

    # Train at each horizon with GRU and BiLSTM
    all_results = []

    for horizon in HORIZONS:
        for model_type in ['GRU', 'BiLSTM']:
            result = train_and_evaluate(data, horizon, model_type)
            all_results.append(result)

    # Summary
    print(f"\n{'=' * 60}")
    print("RISK TRAJECTORY COMPLETE - MULTI-MODAL FUSION RESULTS")
    print(f"{'=' * 60}")

    print(f"\n  {'Model':<10s} {'Hours':<8s} {'Accuracy':<12s} {'Macro F1':<12s} {'Weighted F1':<12s}")
    print(f"  {'-'*54}")
    for r in all_results:
        print(f"  {r['model_type']:<10s} {r['horizon']:<8d} {r['accuracy']:<12.4f} {r['macro_f1']:<12.4f} {r['weighted_f1']:<12.4f}")

    # Expected pattern: accuracy increases with more hours
    print(f"\n  Key insight: Accuracy should increase with more hours of monitoring")
    print(f"  → Shows the model can predict risk EARLY from partial vital data\n")

    # Save results
    results_path = os.path.join(OUTPUT_DIR, 'trajectory_fusion_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Find best
    best = max(all_results, key=lambda x: x['accuracy'])
    print(f"  Best overall: {best['model_type']} @ {best['horizon']}h → {best['accuracy']:.4f} accuracy")
    print(f"\n  Results saved to: {results_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
