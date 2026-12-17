"""
compute_diagnosis_metrics.py
============================
Recomputes CKM Triad detection metrics with full set:
  AUC-ROC, AUPRC, Accuracy, Sensitivity, Specificity, Precision, F1
Same anti-leakage feature exclusion as before.
"""
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)
from catboost import CatBoostClassifier

BASE = r'e:\sedo\Graduction project\Digital Twin'
df   = pd.read_csv(os.path.join(BASE, 'mimic_digital_twin_cleaned.csv'))

ALWAYS_EXCLUDE = {
    'hadm_id','stay_id','subject_id','admittime','discharge_location',
    'admission_location','admission_type','diagnosed_diseases',
    'composite_risk_score','composite_risk_label','risk_label','risk_level',
    'hospital_expire_flag','icu_los_days',
}

TARGETS = {
    'Diabetes': {
        'col': 'has_diabetes',
        'exclude': {'lab_hba1c','vital_blood_glucose','on_insulin',
                    'on_oral_hypoglycemic','age_ckd_interaction'}
    },
    'Hypertension': {
        'col': 'has_hypertension',
        'exclude': {'vital_sbp','vital_dbp','map','map_trend','pulse_pressure',
                    'on_ace_arb','on_beta_blocker','on_diuretic',
                    'sbp_mean','sbp_slope','sbp_std',
                    'dbp_mean','dbp_slope','dbp_std'}
    },
    'CKD': {
        'col': 'has_ckd',
        'exclude': {'calc_egfr','egfr_stage','lab_creatinine','lab_bun',
                    'on_dialysis','renal_composite','ckm_stage',
                    'lab_potassium','age_ckd_interaction'}
    },
}

print("="*75)
print(f"  {'Target':<15} {'AUC-ROC':>8} {'AUPRC':>8} {'Acc':>8} "
      f"{'Sens':>8} {'Spec':>8} {'Prec':>8} {'F1':>8} {'Thresh':>8}")
print("  "+"-"*73)

all_results = {}
for name, cfg in TARGETS.items():
    target_col = cfg['col']
    exclude    = ALWAYS_EXCLUDE | cfg['exclude'] | {target_col}
    features   = [c for c in df.columns if c not in exclude]

    sub = df[features + [target_col]].copy()
    for c in features:
        sub[c] = pd.to_numeric(sub[c], errors='coerce')
    sub = sub.dropna(subset=[target_col])
    sub[features] = sub[features].fillna(sub[features].median())
    sub[target_col] = sub[target_col].astype(int)

    X = sub[features].values
    y = sub[target_col].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    mdl = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,
                              auto_class_weights='Balanced',
                              random_seed=42, verbose=0)
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)[:, 1]

    # Find optimal threshold (Youden)
    from sklearn.metrics import roc_curve
    fpr, tpr, threshs = roc_curve(y_te, proba)
    yj = tpr - fpr
    opt_thresh = float(threshs[np.argmax(yj)])

    preds = (proba >= opt_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, preds).ravel()

    r = {
        'auc_roc':     round(roc_auc_score(y_te, proba), 4),
        'auprc':       round(average_precision_score(y_te, proba)*100, 1),
        'accuracy':    round(accuracy_score(y_te, preds)*100, 1),
        'sensitivity': round(recall_score(y_te, preds)*100, 1),
        'specificity': round(tn/(tn+fp)*100 if (tn+fp)>0 else 0, 1),
        'precision':   round(precision_score(y_te, preds, zero_division=0)*100, 1),
        'f1':          round(f1_score(y_te, preds, zero_division=0), 3),
        'threshold':   round(opt_thresh, 3),
        'positive_rate': round(y.mean()*100, 1),
        'n_features':  len(features),
    }
    all_results[name] = r
    print(f"  {name:<15} {r['auc_roc']:>8.4f} {r['auprc']:>7.1f}% "
          f"{r['accuracy']:>7.1f}% {r['sensitivity']:>7.1f}% "
          f"{r['specificity']:>7.1f}% {r['precision']:>7.1f}% "
          f"{r['f1']:>8.3f} {r['threshold']:>8.3f}")

print("="*75)
import json
json.dump(all_results, open(os.path.join(BASE,'diagnosis_full_metrics.json'),'w'), indent=2)
print("Saved: diagnosis_full_metrics.json")
