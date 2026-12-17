"""
Train Snapshot Diagnosis v2 -- CKM Disease Detection (Redesigned)
=================================================================
8 Targets in 2 Groups:

  GROUP A: CKM TRIAD (3 targets) -- per-target feature exclusion
    - target_has_diabetes     (exclude direct diabetes markers)
    - target_has_hypertension (exclude direct BP markers)
    - target_has_ckd          (exclude direct kidney markers)

  GROUP B: CKM COMPLICATIONS (5 targets) -- all features
    - target_dm_kidney       (Diabetic Kidney Disease)
    - target_dm_neuropathy   (Diabetic Neuropathy)
    - target_htn_heart       (Hypertensive Heart Disease)
    - target_advanced_ckd    (Advanced CKD Stage 4-5/ESRD)
    - target_anemia_ckd      (Anemia in CKD)

For Group A targets, directly diagnostic features are EXCLUDED
so the model must learn cross-system patterns.

Input:  mimic_diagnosis_labels_v2.csv + diagnosis_feature_sets.json
Output: diagnosis_results_v2/

Usage:
  python train_diagnosis_snapshot_v2.py
"""

import pandas as pd
import numpy as np
import os
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, precision_recall_curve, average_precision_score
)
from sklearn.impute import SimpleImputer

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False

from sklearn.ensemble import RandomForestClassifier

# --- Configuration ---
if os.path.exists('/content'):
    BASE_DIR = '/content'
    print("Running on Google Colab")
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Running locally: {BASE_DIR}")

INPUT_FILE = os.path.join(BASE_DIR, 'mimic_diagnosis_labels_v2.csv')
FEATURE_SETS_FILE = os.path.join(BASE_DIR, 'diagnosis_feature_sets.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'diagnosis_results_v2')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Columns that are NEVER features (IDs, text, raw targets)
EXCLUDE_ALWAYS = [
    'subject_id', 'hadm_id', 'stay_id',
    'risk_level', 'risk_label', 'final_news2_score',
    'composite_risk_score', 'composite_risk_label',
    'admittime', 'admission_type', 'admission_location', 'discharge_location',
    'diagnosed_diseases',
]

# All diagnosis targets (only keeping targets with >90% AUPRC)
ALL_TARGETS = [
    # Group A: CKM Triad (per-target feature exclusion)
    'target_has_diabetes',
    'target_has_hypertension',
    'target_has_ckd',
    # Group B: Strong Complications (all features)
    'target_dm_kidney',
    'target_advanced_ckd',
]

DISPLAY_NAMES = {
    'target_has_diabetes':      'Diabetes Detection',
    'target_has_hypertension':  'Hypertension Detection',
    'target_has_ckd':           'CKD Detection',
    'target_dm_kidney':         'Diabetic Kidney Disease',
    'target_advanced_ckd':      'Advanced CKD (Stage 4-5/ESRD)',
}

SEED = 42
N_FOLDS = 5


def get_feature_cols(df, target_name, excluded_features):
    """
    Get feature columns for a specific target.
    Excludes IDs, all targets, and per-target excluded features.
    """
    all_targets = [c for c in df.columns if c.startswith('target_')]
    per_target_excludes = excluded_features.get(target_name, [])

    feature_cols = [
        c for c in df.columns
        if c not in EXCLUDE_ALWAYS
        and c not in all_targets
        and c not in per_target_excludes
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return feature_cols


def get_models():
    """Get candidate models."""
    models = {}
    if HAS_XGB:
        models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            random_state=SEED, n_jobs=-1, eval_metric='logloss'
        )
    if HAS_LGB:
        models['LightGBM'] = lgb.LGBMClassifier(
            n_estimators=300, num_leaves=31, learning_rate=0.05,
            random_state=SEED, n_jobs=-1, verbose=-1, is_unbalance=True
        )
    if HAS_CAT:
        models['CatBoost'] = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            verbose=False, random_seed=SEED, auto_class_weights='Balanced'
        )
    models['RandomForest'] = RandomForestClassifier(
        n_estimators=300, max_depth=12, random_state=SEED,
        n_jobs=-1, class_weight='balanced'
    )
    return models


def find_optimal_threshold(y_true, y_prob):
    """Find threshold that maximizes F1."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = []
    for p, r in zip(precisions, recalls):
        f1_scores.append(2 * p * r / (p + r) if (p + r) > 0 else 0)
    f1_scores = np.array(f1_scores[:-1])
    if len(f1_scores) == 0:
        return 0.5
    return float(thresholds[np.argmax(f1_scores)])


def train_single_target(df, target_name, excluded_features):
    """Train models for one target with per-target feature exclusion."""
    display_name = DISPLAY_NAMES.get(target_name, target_name)
    y = df[target_name].values

    # Get features for this specific target
    feature_cols = get_feature_cols(df, target_name, excluded_features)
    X = df[feature_cols].copy()

    # Check if this is a Group A target (has excluded features)
    per_target_excludes = excluded_features.get(target_name, [])
    group = "A (cross-system)" if per_target_excludes else "B (all features)"

    print(f"\n{'=' * 60}")
    print(f"  {display_name} ({target_name})")
    print(f"  Group {group} | Positive: {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"  Features: {len(feature_cols)}", end="")
    if per_target_excludes:
        print(f" (excluded {len(per_target_excludes)}: {per_target_excludes})")
    else:
        print()
    print(f"{'=' * 60}")

    if y.sum() < 10:
        print(f"  SKIP: Too few positive samples ({y.sum()})")
        return None, None, None, feature_cols

    models = get_models()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    best_model_name = None
    best_auprc = -1
    all_results = []

    for name, model_template in models.items():
        fold_auprcs, fold_f1s, fold_thresholds = [], [], []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            imputer = SimpleImputer(strategy='median')
            X_train_imp = imputer.fit_transform(X_train)
            X_val_imp = imputer.transform(X_val)

            # Handle XGBoost class imbalance
            if name == 'XGBoost':
                neg = (y_train == 0).sum()
                pos = max((y_train == 1).sum(), 1)
                model = xgb.XGBClassifier(
                    n_estimators=300, max_depth=6, learning_rate=0.05,
                    random_state=SEED, n_jobs=-1, eval_metric='logloss',
                    scale_pos_weight=neg/pos
                )
            else:
                model = type(model_template)(**model_template.get_params())

            try:
                model.fit(X_train_imp, y_train)
                y_prob = model.predict_proba(X_val_imp)[:, 1]
                auprc = average_precision_score(y_val, y_prob)
                thr = find_optimal_threshold(y_val, y_prob)
                f1 = f1_score(y_val, (y_prob >= thr).astype(int), zero_division=0)

                fold_auprcs.append(auprc)
                fold_f1s.append(f1)
                fold_thresholds.append(thr)
            except Exception as e:
                print(f"    {name} fold {fold} error: {e}")

        if fold_auprcs:
            avg_auprc = np.mean(fold_auprcs)
            avg_f1 = np.mean(fold_f1s)
            avg_thr = np.mean(fold_thresholds)
            print(f"    {name}: AUPRC={avg_auprc:.4f}, F1={avg_f1:.4f}, Threshold={avg_thr:.3f}")

            all_results.append({
                'model': name, 'auprc': avg_auprc,
                'f1': avg_f1, 'threshold': avg_thr
            })
            if avg_auprc > best_auprc:
                best_auprc = avg_auprc
                best_model_name = name

    if best_model_name is None:
        print("  No model succeeded")
        return None, None, None, feature_cols

    print(f"\n  Winner: {best_model_name} (AUPRC={best_auprc:.4f})")

    # Retrain winner on full data
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(X)

    if best_model_name == 'XGBoost':
        neg = (y == 0).sum()
        pos = max((y == 1).sum(), 1)
        best_model = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            random_state=SEED, n_jobs=-1, eval_metric='logloss',
            scale_pos_weight=neg/pos
        )
    else:
        best_model = type(models[best_model_name])(**models[best_model_name].get_params())

    best_model.fit(X_imp, y)
    threshold = [r for r in all_results if r['model'] == best_model_name][0]['threshold']

    return best_model, imputer, threshold, feature_cols


def main():
    print("=" * 60)
    print("PHASE 3b: TRAIN SNAPSHOT DIAGNOSIS v2 (REDESIGNED)")
    print("=" * 60)

    # Load data
    print(f"\nLoading {INPUT_FILE}...")
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found!")
        print("Run build_diagnosis_labels_v2.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"  Shape: {df.shape}")

    # Load per-target feature exclusion sets
    excluded_features = {}
    if os.path.exists(FEATURE_SETS_FILE):
        with open(FEATURE_SETS_FILE, 'r') as f:
            excluded_features = json.load(f)
        print(f"  Loaded feature exclusions for {len(excluded_features)} targets")
    else:
        print(f"  WARNING: {FEATURE_SETS_FILE} not found, using all features for all targets")

    # Find which targets exist in data
    available_targets = [t for t in ALL_TARGETS if t in df.columns]
    print(f"  Available targets: {len(available_targets)}")

    # Train per target
    thresholds = {}
    comparison_rows = []

    for target in available_targets:
        model, imputer, threshold, feat_cols = train_single_target(
            df, target, excluded_features
        )

        if model is None:
            continue

        # Save artifacts
        with open(os.path.join(OUTPUT_DIR, f'{target}_model.pkl'), 'wb') as f:
            pickle.dump(model, f)
        with open(os.path.join(OUTPUT_DIR, f'{target}_imputer.pkl'), 'wb') as f:
            pickle.dump(imputer, f)
        with open(os.path.join(OUTPUT_DIR, f'{target}_features.json'), 'w') as f:
            json.dump(feat_cols, f)

        thresholds[target] = threshold
        comparison_rows.append({
            'target': target,
            'display_name': DISPLAY_NAMES.get(target, target),
            'n_features': len(feat_cols),
            'threshold': round(threshold, 4),
            'positive_pct': round(float(df[target].mean() * 100), 1)
        })

        # SHAP
        if HAS_SHAP and HAS_PLT and hasattr(model, 'feature_importances_'):
            try:
                print(f"    Computing SHAP for {target}...")
                X_target = df[feat_cols].copy()
                X_imp = imputer.transform(X_target)
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_imp[:1000])

                plt.figure(figsize=(10, 8))
                shap.summary_plot(shap_vals, X_target.iloc[:1000],
                                  feature_names=feat_cols, show=False, max_display=15)
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, f'{target}_shap.png'),
                            dpi=150, bbox_inches='tight')
                plt.close()
                print(f"    SHAP plot saved.")
            except Exception as e:
                print(f"    SHAP failed: {e}")

    # Save thresholds
    with open(os.path.join(OUTPUT_DIR, 'diagnosis_thresholds.json'), 'w') as f:
        json.dump(thresholds, f, indent=2)

    # Save comparison
    if comparison_rows:
        comp_df = pd.DataFrame(comparison_rows)
        comp_df.to_csv(os.path.join(OUTPUT_DIR, 'diagnosis_comparison.csv'), index=False)

    # Summary
    print(f"\n{'=' * 60}")
    print("PHASE 3b COMPLETE - DIAGNOSIS TRAINING DONE")
    print(f"{'=' * 60}")

    print(f"\n  GROUP A: CKM TRIAD DETECTION (indirect features only)")
    for r in comparison_rows:
        if r['target'].startswith('target_has_'):
            print(f"    {r['display_name']:30s} | {r['n_features']} features | {r['positive_pct']}% positive")

    print(f"\n  GROUP B: CKM COMPLICATIONS (ICD-based, all features)")
    for r in comparison_rows:
        if not r['target'].startswith('target_has_'):
            print(f"    {r['display_name']:30s} | {r['n_features']} features | {r['positive_pct']}% positive")

    print(f"\n  Models saved to: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
