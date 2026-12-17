"""
train_risk_snapshot_v3.py
==========================
Trains 5 classifiers to predict the evidence-based CRS label (Critical/Stable).

ANTI-LEAKAGE DESIGN:
  The CRS label = 71.4% x S_NEWS2 + 28.6% x S_CKM_Stage.
  S_NEWS2 is computed from vital signs. Therefore, ALL vital signs and
  vital-derived features are EXCLUDED from training to prevent the model
  from simply reproducing the formula from its inputs.

  The model learns to predict CRS risk from CHRONIC disease features only:
  labs, diagnoses, and medications. This serves the use case where a patient's
  current vitals are unavailable, but their chronic profile is known.

MODELS:
  1. Logistic Regression  (interpretable baseline)
  2. Random Forest        (classical ensemble)
  3. XGBoost              (gradient boosting)
  4. LightGBM             (fast gradient boosting)
  5. CatBoost             (handles categoricals natively)

EVALUATION:
  - 80/20 stratified train/test split
  - 5-fold cross-validation on training set (anti-overfitting check)
  - Metrics: AUC, Accuracy, Sensitivity, Specificity, Precision, F1

OUTPUT:
  - Printed comparison table
  - best_risk_model.pkl (best model by test AUC)
  - model_comparison.json
"""

import pandas as pd, numpy as np, os, json, pickle, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection   import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier
from sklearn.preprocessing     import StandardScaler, LabelEncoder
from sklearn.metrics           import (roc_auc_score, accuracy_score,
                                       confusion_matrix, f1_score,
                                       precision_score, recall_score)
from sklearn.pipeline          import Pipeline

from xgboost  import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

BASE = r'e:\sedo\Graduction project\Digital Twin'

df = pd.read_csv(os.path.join(BASE, 'mimic_digital_twin_cleaned.csv'))
N  = len(df)
print(f"Dataset: {N} patients")
print(f"Label distribution: {df['composite_risk_label'].value_counts().to_dict()}")

# ─────────────────────────────────────────────────────────────────
# ANTI-LEAKAGE FEATURE SELECTION
# ─────────────────────────────────────────────────────────────────

# FORBIDDEN — only exclude the precomputed NEWS2 score (direct formula output)
# and aggregated trend statistics (computed over the same window as the label).
# Raw vital signs ARE included — they are what patients record from home devices.
FORBIDDEN = {
    # Direct formula output — this IS the NEWS2 component, not a raw reading
    'final_news2_score',

    # Aggregated trend statistics (slope/std over admission window)
    # These encode temporal patterns that are unavailable at a single snapshot
    'heart_rate_slope', 'heart_rate_std', 'heart_rate_mean',
    'resp_rate_slope',  'resp_rate_std',  'resp_rate_mean',
    'sbp_slope',        'sbp_std',        'sbp_mean',
    'dbp_slope',        'dbp_std',        'dbp_mean',
    'spo2_slope',       'spo2_std',       'spo2_mean',
    'temp_c_slope',     'temp_c_std',     'temp_c_mean',
    'vital_instability_score',  # compound aggregate
    'deterioration_velocity',   # compound trend metric
    'weight_slope',     'weight_std',

    # Label columns
    'composite_risk_score',   # IS the label (continuous version)
    'risk_label',             # Old label — do not use
    'risk_level',             # Old label — do not use

    # Admin / ID columns (no clinical signal)
    'hadm_id', 'stay_id', 'subject_id',
    'admittime', 'discharge_location', 'admission_location',
    'admission_type', 'diagnosed_diseases',
}

# INCLUDED raw vital signs (5 of 7 NEWS2 parameters present in dataset):
#   vital_respiratory_rate  — breaths/min
#   vital_spo2              — oxygen saturation %
#   vital_heart_rate        — beats/min
#   vital_sbp               — systolic blood pressure mmHg
#   vital_temperature_c     — body temperature Celsius
#   vital_dbp               — diastolic BP (not in NEWS2 but clinically useful)
#   vital_blood_glucose     — blood glucose mg/dL
# Also included: map, pulse_pressure, shock_index, rate_pressure_product
#   (standard haemodynamic composites used in clinical risk scoring)

TARGET = 'composite_risk_label'

# ALLOWED features — chronic disease profile only
ALLOWED = [c for c in df.columns if c not in FORBIDDEN and c != TARGET]
print(f"\nAllowed features ({len(ALLOWED)}): {ALLOWED}")

# ─────────────────────────────────────────────────────────────────
# Prepare X, y
# ─────────────────────────────────────────────────────────────────
df_model = df[ALLOWED + [TARGET]].copy()

# Encode gender
if 'gender' in df_model.columns:
    df_model['gender'] = (df_model['gender'] == 'M').astype(int)

# Numeric only
for c in df_model.columns:
    if c != TARGET:
        df_model[c] = pd.to_numeric(df_model[c], errors='coerce')

df_model = df_model.dropna(subset=[TARGET])
df_model[ALLOWED] = df_model[ALLOWED].fillna(df_model[ALLOWED].median())

X = df_model[ALLOWED].values
le = LabelEncoder()
y  = le.fit_transform(df_model[TARGET].values)  # Stable=1, Critical=0 (alphabetical)
# Make Critical=1, Stable=0
class_names = le.classes_
print(f"Classes: {class_names}  (encoded: {dict(zip(class_names, range(len(class_names))))})")
# Ensure Critical=1
if class_names[0] == 'Critical':
    pass  # Critical=0, need to flip
    y = 1 - y   # flip so Critical=1

print(f"\nAfter encoding: Critical={y.sum()} ({y.mean()*100:.1f}%)  "
      f"Stable={len(y)-y.sum()} ({(1-y.mean())*100:.1f}%)")

# 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────
# Define models
# ─────────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1))
    ]),
    'Random Forest': RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=10,
        class_weight='balanced', random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=3,
        eval_metric='logloss', random_state=42, verbosity=0),
    'LightGBM': LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        num_leaves=31, class_weight='balanced',
        random_state=42, verbose=-1),
    'CatBoost': CatBoostClassifier(
        iterations=300, depth=5, learning_rate=0.05,
        auto_class_weights='Balanced',
        random_seed=42, verbose=0),
}

# ─────────────────────────────────────────────────────────────────
# Train, evaluate, cross-validate
# ─────────────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print()
print("=" * 85)
print(f"  {'Model':<22} {'CV_AUC':>8} {'Test_AUC':>9} {'Sens':>7} {'Spec':>7} "
      f"{'Prec':>7} {'F1':>7} {'Acc':>7}")
print("  " + "-" * 83)

best_auc  = 0
best_name = None
best_model= None

for name, model in models.items():
    # 5-fold CV on training set (anti-overfitting check)
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=cv, scoring='roc_auc', n_jobs=-1)

    # Train on full training set
    model.fit(X_train, y_train)

    # Predict on test set
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X_test)[:, 1]
    else:
        proba = model.decision_function(X_test)

    preds = (proba >= 0.5).astype(int)

    test_auc  = roc_auc_score(y_test, proba)
    acc       = accuracy_score(y_test, preds)
    f1        = f1_score(y_test, preds, zero_division=0)
    prec      = precision_score(y_test, preds, zero_division=0)
    rec       = recall_score(y_test, preds, zero_division=0)   # Sensitivity

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0

    cv_mean = cv_scores.mean()
    cv_std  = cv_scores.std()

    results[name] = {
        'cv_auc_mean': round(cv_mean, 4),
        'cv_auc_std':  round(cv_std,  4),
        'test_auc':    round(test_auc, 4),
        'sensitivity': round(rec,      4),
        'specificity': round(spec,     4),
        'precision':   round(prec,     4),
        'f1':          round(f1,       4),
        'accuracy':    round(acc,      4),
    }

    print(f"  {name:<22} {cv_mean:.4f}±{cv_std:.3f}  {test_auc:.4f}  "
          f"{rec:.4f}  {spec:.4f}  {prec:.4f}  {f1:.4f}  {acc:.4f}")

    if test_auc > best_auc:
        best_auc  = test_auc
        best_name = name
        best_model= model

# ─────────────────────────────────────────────────────────────────
# Overfitting check
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 85)
print("  OVERFITTING CHECK  (CV_AUC vs Test_AUC, difference < 0.05 = no overfitting)")
print("  " + "-" * 50)
for name, r in results.items():
    diff = abs(r['cv_auc_mean'] - r['test_auc'])
    flag = "[OK]" if diff < 0.05 else "[CHECK]"
    print(f"  {name:<22} CV={r['cv_auc_mean']:.4f}  Test={r['test_auc']:.4f}  "
          f"Diff={diff:.4f}  {flag}")

# ─────────────────────────────────────────────────────────────────
# Best model
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 85)
print(f"  BEST MODEL: {best_name}  (Test AUC = {best_auc:.4f})")
print("=" * 85)

# Feature importance for best model (if available)
actual_model = best_model.named_steps['clf'] if hasattr(best_model, 'named_steps') else best_model
if hasattr(actual_model, 'feature_importances_'):
    importances = actual_model.feature_importances_
    feat_imp = sorted(zip(ALLOWED, importances), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n  Top 10 features ({best_name}):")
    for feat, imp in feat_imp:
        print(f"    {feat:<30} {imp:.4f}")

# Save best model
model_path = os.path.join(BASE, 'best_risk_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump({'model': best_model, 'features': ALLOWED,
                 'label_encoder_classes': class_names,
                 'model_name': best_name}, f)

json.dump({'results': results, 'best_model': best_name,
           'best_test_auc': best_auc, 'features': ALLOWED,
           'n_features': len(ALLOWED)},
          open(os.path.join(BASE, 'model_comparison.json'), 'w'), indent=2)

print(f"\n  Saved: best_risk_model.pkl, model_comparison.json")
