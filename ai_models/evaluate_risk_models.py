# evaluate_risk_models.py  (SNAPSHOT metrics are REAL; TRAJECTORY is optional/pending)
import pandas as pd
import numpy as np
import pickle
import os
import sys

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    roc_auc_score, average_precision_score
)
from sklearn.preprocessing import label_binarize, LabelEncoder

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = os.getcwd()
sys.path.append(BASE_DIR)

SNAPSHOT_DATA = os.path.join(BASE_DIR, 'mimic_digital_twin_final_matrix.csv')
RISK_MODEL_FILE = os.path.join(BASE_DIR, 'risk_models', 'risk_model.pkl')
COMPARISON_FILE = os.path.join(BASE_DIR, 'risk_models', 'risk_model_comparison.csv')

# Optional trajectory section (kept but never fakes numbers)
TRAJECTORY_IMPORT_SUCCESS = False
try:
    from train_diagnosis_realtime import create_sliding_windows, VITAL_COLS, INPUT_WINDOW, PRED_HORIZON
    from train_diagnosis_realtime import LSTMClassifier
    TRAJECTORY_IMPORT_SUCCESS = True
except Exception:
    print("Warning: Could not import from train_diagnosis_realtime.py. Trajectory evaluation will be PENDING.")

TIMESERIES_DATA = os.path.join(BASE_DIR, 'mimic_timeseries_v3_featured.csv')
TRAJECTORY_MODEL_FILE = os.path.join(BASE_DIR, 'diagnosis_results', 'task_c_lstm_model.pt')


# -----------------------------
# SNAPSHOT EVALUATION
# -----------------------------
def evaluate_snapshot_risk():
    print("\n" + "=" * 60)
    print("EVALUATING RISK NOW (SNAPSHOT MODEL)")
    print("=" * 60)

    if not os.path.exists(RISK_MODEL_FILE):
        print(f"Error: Model file not found at {RISK_MODEL_FILE}. Please run train_risk_snapshot.py first.")
        return

    if not os.path.exists(SNAPSHOT_DATA):
        print(f"Error: Data file not found at {SNAPSHOT_DATA}")
        return

    # Load data
    df = pd.read_csv(SNAPSHOT_DATA)

    # Same feature filtering as training
    drop_cols = [
        'subject_id', 'hadm_id', 'stay_id',
        'risk_level', 'risk_label',
        'final_news2_score',
        'admittime', 'admission_type', 'admission_location', 'discharge_location',
        'diagnosed_diseases', 'diagnoses',
        'has_diabetes', 'has_hypertension', 'has_ckd'
    ]
    feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]

    X = df[feature_cols].copy()
    y = df['risk_label'].astype(str).copy()

    # Split (seed fixed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Show model comparison table (proof for thesis)
    if os.path.exists(COMPARISON_FILE):
        print("\n--- MODEL COMPARISON (5-Fold CV Selection) ---")
        comp_df = pd.read_csv(COMPARISON_FILE)
        print(comp_df.to_string(index=False))
        print("-" * 60)

    # Load artifacts
    with open(RISK_MODEL_FILE, 'rb') as f:
        artifacts = pickle.load(f)

    model = artifacts['model']
    best_name = artifacts.get('best_model_name', 'Unknown')
    classes = list(artifacts.get('classes', sorted(y.unique())))

    print(f"\nEvaluating Winning Model: {best_name}")
    print(f"Classes: {classes}")

    # Prefer saved label encoder (if you added it in training), else rebuild safely from classes
    le = artifacts.get('label_encoder', None)
    if le is not None:
        # encoder must contain the same classes
        y_test_enc = le.transform(y_test.astype(str))
    else:
        # robust local encoder forced to the same class order used in training
        le_local = LabelEncoder()
        le_local.classes_ = np.array(classes, dtype=object)
        y_test_enc = le_local.transform(y_test.astype(str))

    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    # Report
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test_enc, y_pred, target_names=[str(c) for c in classes]))

    # AUROC / AUPRC (OVR)
    y_test_bin = label_binarize(y_test_enc, classes=list(range(len(classes))))
    if y_prob.shape[1] == len(classes):
        auroc = roc_auc_score(y_test_bin, y_prob, multi_class='ovr', average='weighted')
        auprc = average_precision_score(y_test_bin, y_prob, average='weighted')

        print("\n--- OVERALL METRICS ---")
        print(f"Weighted AUROC: {auroc:.4f}")
        print(f"Weighted AUPRC: {auprc:.4f}")
    else:
        print(f"Warning: Probability output shape mismatch (got {y_prob.shape[1]} classes). Skipping AUROC/AUPRC.")

    print(f"Macro F1:       {f1_score(y_test_enc, y_pred, average='macro'):.4f}")
    print(f"Accuracy:       {accuracy_score(y_test_enc, y_pred):.4f}")


# -----------------------------
# TRAJECTORY (OPTIONAL / PENDING)
# -----------------------------
def evaluate_trajectory():
    print("\n" + "=" * 60)
    print("EVALUATING TRAJECTORY (TIME-SERIES MODEL)")
    print("=" * 60)

    if not TRAJECTORY_IMPORT_SUCCESS:
        print("Trajectory Evaluation: PENDING (train_diagnosis_realtime.py not available/importable).")
        return

    if not os.path.exists(TRAJECTORY_MODEL_FILE):
        print(f"Trajectory Evaluation: PENDING (model not found at {TRAJECTORY_MODEL_FILE}).")
        return

    # No fake metrics here — only a status message unless you implement full evaluation.
    print("Trajectory model exists, but full evaluation is not implemented in this script yet.")
    print("STATUS: PENDING (requires sliding-window reconstruction + forecast->state mapping).")


def main():
    evaluate_snapshot_risk()
    evaluate_trajectory()

if __name__ == "__main__":
    main()
