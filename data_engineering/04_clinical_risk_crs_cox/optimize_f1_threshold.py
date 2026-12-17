"""
optimize_f1_threshold.py
========================
Improves F1 score by:
  1. Finding the optimal probability threshold (instead of default 0.50)
     using Youden-for-F1 on the training validation set
  2. Applying SMOTE oversampling to balance the training set
  3. Combining both techniques

All models are retrained and compared.
CRS labels (39.3 threshold) are NOT changed — only the ML probability cutoff.
"""

import pandas as pd, numpy as np, os, json, pickle, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection   import train_test_split, StratifiedKFold
from sklearn.preprocessing     import StandardScaler, LabelEncoder
from sklearn.metrics           import (roc_auc_score, f1_score, precision_score,
                                       recall_score, accuracy_score, confusion_matrix)
from sklearn.pipeline          import Pipeline
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier
from xgboost  import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("imblearn not found — installing...")
    os.system("pip install imbalanced-learn -q")
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True

BASE = r'e:\sedo\Graduction project\Digital Twin'
df   = pd.read_csv(os.path.join(BASE, 'mimic_digital_twin_cleaned.csv'))

# ─────────────────────────────────────────────────────────────────
# Same feature set as train_risk_snapshot_v3.py
# ─────────────────────────────────────────────────────────────────
FORBIDDEN = {
    'final_news2_score',
    'heart_rate_slope','heart_rate_std','heart_rate_mean',
    'resp_rate_slope','resp_rate_std','resp_rate_mean',
    'sbp_slope','sbp_std','sbp_mean',
    'dbp_slope','dbp_std','dbp_mean',
    'spo2_slope','spo2_std','spo2_mean',
    'temp_c_slope','temp_c_std','temp_c_mean',
    'vital_instability_score','deterioration_velocity',
    'weight_slope','weight_std',
    'composite_risk_score','risk_label','risk_level',
    'hadm_id','stay_id','subject_id',
    'admittime','discharge_location','admission_location',
    'admission_type','diagnosed_diseases',
}
TARGET  = 'composite_risk_label'
ALLOWED = [c for c in df.columns if c not in FORBIDDEN and c != TARGET]

# Prepare data
df_model = df[ALLOWED + [TARGET]].copy()
if 'gender' in df_model.columns:
    df_model['gender'] = (df_model['gender'] == 'M').astype(int)
for c in ALLOWED:
    df_model[c] = pd.to_numeric(df_model[c], errors='coerce')
df_model = df_model.dropna(subset=[TARGET])
df_model[ALLOWED] = df_model[ALLOWED].fillna(df_model[ALLOWED].median())

X = df_model[ALLOWED].values
le = LabelEncoder()
y  = le.fit_transform(df_model[TARGET].values)
if le.classes_[0] == 'Critical':
    y = 1 - y   # Critical=1, Stable=0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Critical in train: {y_train.sum()} ({y_train.mean()*100:.1f}%)")

# ─────────────────────────────────────────────────────────────────
# Helper: find threshold that maximizes F1 on validation predictions
# ─────────────────────────────────────────────────────────────────
def find_best_f1_threshold(y_true, proba):
    thresholds = np.arange(0.10, 0.90, 0.01)
    best_f1, best_thresh = 0, 0.50
    for t in thresholds:
        preds = (proba >= t).astype(int)
        f = f1_score(y_true, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_thresh = f, t
    return round(best_thresh, 2), round(best_f1, 4)

# ─────────────────────────────────────────────────────────────────
# Helper: evaluate with a given threshold
# ─────────────────────────────────────────────────────────────────
def evaluate(y_true, proba, threshold):
    preds = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        'threshold':   round(threshold, 2),
        'auc':         round(roc_auc_score(y_true, proba), 4),
        'f1':          round(f1_score(y_true, preds, zero_division=0), 4),
        'sensitivity': round(recall_score(y_true, preds, zero_division=0), 4),
        'specificity': round(tn/(tn+fp) if (tn+fp) > 0 else 0, 4),
        'precision':   round(precision_score(y_true, preds, zero_division=0), 4),
        'accuracy':    round(accuracy_score(y_true, preds), 4),
    }

# ─────────────────────────────────────────────────────────────────
# XGBoost — Baseline (threshold=0.50)
# ─────────────────────────────────────────────────────────────────
print("\nTraining XGBoost (baseline)...")
xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                     subsample=0.8, colsample_bytree=0.8, scale_pos_weight=3,
                     eval_metric='logloss', random_state=42, verbosity=0)
xgb.fit(X_train, y_train)
xgb_proba_test = xgb.predict_proba(X_test)[:, 1]
xgb_proba_train = xgb.predict_proba(X_train)[:, 1]

baseline = evaluate(y_test, xgb_proba_test, 0.50)

# ─────────────────────────────────────────────────────────────────
# Optimize threshold for F1 (using training predictions to avoid test leakage)
# ─────────────────────────────────────────────────────────────────
best_thresh, _ = find_best_f1_threshold(y_train, xgb_proba_train)
print(f"Optimal F1 probability threshold (from training): {best_thresh}")
optimized = evaluate(y_test, xgb_proba_test, best_thresh)

# ─────────────────────────────────────────────────────────────────
# XGBoost + SMOTE
# ─────────────────────────────────────────────────────────────────
print("Applying SMOTE + retraining XGBoost...")
sm = SMOTE(random_state=42, k_neighbors=5)
X_sm, y_sm = sm.fit_resample(X_train, y_train)
print(f"After SMOTE: {len(X_sm)} samples (Critical={y_sm.sum()}, Stable={(y_sm==0).sum()})")

xgb_smote = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8,
                           eval_metric='logloss', random_state=42, verbosity=0)
xgb_smote.fit(X_sm, y_sm)
smote_proba_test  = xgb_smote.predict_proba(X_test)[:, 1]
smote_proba_train = xgb_smote.predict_proba(X_sm)[:, 1]

smote_only = evaluate(y_test, smote_proba_test, 0.50)

# SMOTE + optimized threshold
smote_thresh, _ = find_best_f1_threshold(y_sm, smote_proba_train)
print(f"Optimal F1 threshold after SMOTE: {smote_thresh}")
smote_optimized = evaluate(y_test, smote_proba_test, smote_thresh)

# ─────────────────────────────────────────────────────────────────
# Also run all 5 models with optimized thresholds
# ─────────────────────────────────────────────────────────────────
print("\nRunning all 5 models with F1-optimized thresholds + SMOTE...")
models = {
    'Logistic Regression': Pipeline([('sc', StandardScaler()),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1))]),
    'Random Forest':  RandomForestClassifier(n_estimators=300, max_depth=8,
        min_samples_leaf=10, random_state=42, n_jobs=-1),
    'XGBoost':        xgb_smote,   # already trained on SMOTE
    'LightGBM':       LGBMClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
        class_weight='balanced', random_state=42, verbose=-1),
    'CatBoost':       CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05,
        auto_class_weights='Balanced', random_seed=42, verbose=0),
}

print()
print("=" * 90)
print(f"  {'Model':<22} {'Thresh':>7} {'AUC':>7} {'F1':>7} {'Sens':>7} "
      f"{'Spec':>7} {'Prec':>7} {'Acc':>7}")
print("  " + "-" * 88)

all_results = {}
for name, model in models.items():
    if name != 'XGBoost':
        model.fit(X_sm, y_sm)
    proba_tr = model.predict_proba(X_sm)[:, 1]
    proba_te = model.predict_proba(X_test)[:, 1]
    t, _ = find_best_f1_threshold(y_sm, proba_tr)
    r = evaluate(y_test, proba_te, t)
    all_results[name] = r
    print(f"  {name:<22} {t:>7.2f} {r['auc']:>7.4f} {r['f1']:>7.4f} "
          f"{r['sensitivity']:>7.4f} {r['specificity']:>7.4f} "
          f"{r['precision']:>7.4f} {r['accuracy']:>7.4f}")

# ─────────────────────────────────────────────────────────────────
# Summary comparison
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("  COMPARISON — XGBoost at each stage")
print("=" * 70)
print(f"  {'Approach':<35} {'Thresh':>7} {'AUC':>7} {'F1':>7} {'Sens':>7} {'Spec':>7}")
print("  " + "-" * 68)
for label, r in [("1. Baseline (thresh=0.50)", baseline),
                 ("2. + F1 threshold tuning", optimized),
                 ("3. + SMOTE (thresh=0.50)", smote_only),
                 ("4. + SMOTE + F1 threshold", smote_optimized)]:
    print(f"  {label:<35} {r['threshold']:>7.2f} {r['auc']:>7.4f} "
          f"{r['f1']:>7.4f} {r['sensitivity']:>7.4f} {r['specificity']:>7.4f}")

# Save best
best_name = max(all_results, key=lambda k: all_results[k]['f1'])
print(f"\n  Best F1 overall: {best_name} — F1={all_results[best_name]['f1']:.4f}, "
      f"AUC={all_results[best_name]['auc']:.4f}")

json.dump({'all_results': all_results,
           'xgb_stages': {'baseline': baseline, 'threshold_tuned': optimized,
                           'smote': smote_only, 'smote_threshold': smote_optimized}},
          open(os.path.join(BASE, 'f1_optimization_results.json'), 'w'), indent=2)
print("  Saved to: f1_optimization_results.json")
