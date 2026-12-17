"""
compute_crs_and_threshold.py
============================
1. Computes CRS for all 10,000 patients using the final formula:
   CRS = 71.4% x S_NEWS2 + 28.6% x S_CKM_Stage

2. Finds the optimal Critical/Stable threshold using:
   - 80/20 train/test split
   - ROC curve on hospital_expire_flag (mortality)
   - Youden Index (maximizes Sensitivity + Specificity)

3. Prints the final distribution and validation metrics
"""

import pandas as pd, numpy as np, os, json, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

BASE = r'e:\sedo\Graduction project\Digital Twin'

cox_df   = pd.read_csv(os.path.join(BASE, 'cox_full_cohort.csv'))
clean_df = pd.read_csv(os.path.join(BASE, 'mimic_digital_twin_cleaned.csv'))

# All 10,000 patients — we need mortality outcome so include everyone
df = clean_df.merge(
    cox_df[['hadm_id','hospital_expire_flag']].drop_duplicates('hadm_id'),
    on='hadm_id', how='inner'
)
df['hospital_expire_flag'] = pd.to_numeric(df['hospital_expire_flag'],
                                            errors='coerce').fillna(0).astype(int)
N = len(df)
print(f"All patients: {N}  |  Deaths: {df['hospital_expire_flag'].sum()} "
      f"({df['hospital_expire_flag'].mean()*100:.1f}%)")

# ─────────────────────────────────────────────────────────────────
# COMPUTE S_NEWS2
# Source: Royal College of Physicians, NEWS2 Technical Report, 2017
# ─────────────────────────────────────────────────────────────────
df['S_NEWS2'] = np.clip(df['final_news2_score'], 0, 20) / 20.0 * 100

# ─────────────────────────────────────────────────────────────────
# COMPUTE S_CKM_Stage
# Source: Ndumele et al., JACC 2023, DOI:10.1016/j.jacc.2023.09.010
# ─────────────────────────────────────────────────────────────────
for c in ['has_diabetes','has_hypertension','has_ckd','on_dialysis']:
    df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)

if 'egfr_stage' not in df.columns:
    df['egfr_stage'] = pd.cut(df['calc_egfr'],
        bins=[-1, 15, 29, 44, 59, 89, 10000],
        labels=[5, 4, 3, 2, 1, 0]).astype(float).fillna(0)
df['egfr_stage'] = pd.to_numeric(df['egfr_stage'], errors='coerce').fillna(0)

def ckm_stage(row):
    if row['on_dialysis'] == 1:                  return 4
    if row['egfr_stage'] >= 4:                   return 3   # eGFR < 30
    if (row['has_diabetes'] or
        row['has_hypertension'] or
        row['has_ckd']):                         return 2
    return 1

df['ckm_stage']  = df.apply(ckm_stage, axis=1)
df['S_CKM']      = df['ckm_stage'] / 4.0 * 100

# ─────────────────────────────────────────────────────────────────
# COMPUTE CRS
# Weights from Cox regression, survivors only, n=8650 MIMIC-IV
# NEWS2: HR=0.9848, p<0.0001
# CKM:   HR=0.9939, p<0.0001
# ─────────────────────────────────────────────────────────────────
ALPHA = 0.714   # NEWS2 weight
BETA  = 0.286   # CKM stage weight

df['composite_risk_score'] = ALPHA * df['S_NEWS2'] + BETA * df['S_CKM']

print(f"\nCRS stats:")
print(f"  mean={df['composite_risk_score'].mean():.1f}  "
      f"std={df['composite_risk_score'].std():.1f}  "
      f"min={df['composite_risk_score'].min():.1f}  "
      f"max={df['composite_risk_score'].max():.1f}")

print(f"\nCKM Stage Distribution:")
for s in [1,2,3,4]:
    n = (df['ckm_stage']==s).sum()
    print(f"  Stage {s}: {n:,} ({n/N*100:.1f}%)")

# ─────────────────────────────────────────────────────────────────
# THRESHOLD DERIVATION — 80/20 split + ROC + Youden Index
# ─────────────────────────────────────────────────────────────────
valid = df[['composite_risk_score','hospital_expire_flag']].dropna()
X = valid['composite_risk_score'].values
y = valid['hospital_expire_flag'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print(f"\n80/20 split:")
print(f"  Train: {len(X_train)} patients, {y_train.sum()} deaths ({y_train.mean()*100:.1f}%)")
print(f"  Test:  {len(X_test)}  patients, {y_test.sum()} deaths ({y_test.mean()*100:.1f}%)")

# ROC on TRAINING set -> find optimal threshold
fpr, tpr, thresholds = roc_curve(y_train, X_train)
youden_j = tpr - fpr
best_idx  = np.argmax(youden_j)
optimal_threshold = round(float(thresholds[best_idx]), 1)
train_auc = roc_auc_score(y_train, X_train)

print(f"\nTraining ROC:")
print(f"  AUC = {train_auc:.4f}")
print(f"  Optimal threshold (Youden Index): {optimal_threshold}")
print(f"  Youden J at threshold: {youden_j[best_idx]:.4f}")
print(f"  Sensitivity: {tpr[best_idx]*100:.1f}%")
print(f"  Specificity: {(1-fpr[best_idx])*100:.1f}%")

# Validate on HELD-OUT TEST SET
test_labels = (X_test >= optimal_threshold).astype(int)
test_auc    = roc_auc_score(y_test, X_test)
tn, fp, fn, tp = confusion_matrix(y_test, test_labels).ravel()
sens = tp / (tp + fn)
spec = tn / (tn + fp)

print(f"\nTest set validation (unseen data):")
print(f"  AUC = {test_auc:.4f}")
print(f"  Sensitivity: {sens*100:.1f}%")
print(f"  Specificity: {spec*100:.1f}%")
print(f"  True Positives (caught):    {tp}")
print(f"  False Negatives (missed):   {fn}")
print(f"  True Negatives (correct):   {tn}")
print(f"  False Positives (false alarm): {fp}")

# ─────────────────────────────────────────────────────────────────
# FINAL DISTRIBUTION with derived threshold
# ─────────────────────────────────────────────────────────────────
df['composite_risk_label'] = (df['composite_risk_score'] >= optimal_threshold).astype(int)
n_critical = df['composite_risk_label'].sum()
n_stable   = N - n_critical

print(f"\n{'='*60}")
print(f"  FINAL CRS RESULTS")
print(f"{'='*60}")
print(f"  Formula: CRS = {ALPHA*100:.1f}% x S_NEWS2 + {BETA*100:.1f}% x S_CKM")
print(f"  Threshold: {optimal_threshold} (Youden Index, 80/20 split)")
print(f"  Critical (CRS >= {optimal_threshold}): {n_critical:,} patients ({n_critical/N*100:.1f}%)")
print(f"  Stable   (CRS <  {optimal_threshold}): {n_stable:,}  patients ({n_stable/N*100:.1f}%)")
print()
print(f"  Validation AUC (test set): {test_auc:.4f}")
print(f"  Sensitivity: {sens*100:.1f}%  |  Specificity: {spec*100:.1f}%")

# ─────────────────────────────────────────────────────────────────
# MORTALITY RATE by label — face validity check
# ─────────────────────────────────────────────────────────────────
mort_critical = df[df['composite_risk_label']==1]['hospital_expire_flag'].mean()*100
mort_stable   = df[df['composite_risk_label']==0]['hospital_expire_flag'].mean()*100
print(f"\n  Face validity check:")
print(f"  Mortality in CRITICAL group: {mort_critical:.1f}%")
print(f"  Mortality in STABLE group:   {mort_stable:.1f}%")
print(f"  Ratio: {mort_critical/mort_stable:.1f}x higher in Critical (should be > 2x)")

# Save results
out = {
    'formula': f'CRS = {ALPHA} x S_NEWS2 + {BETA} x S_CKM',
    'alpha_news2': ALPHA, 'beta_ckm': BETA,
    'threshold': optimal_threshold,
    'threshold_method': 'Youden Index, ROC on hospital_expire_flag, 80/20 split',
    'test_auc': round(test_auc, 4),
    'test_sensitivity': round(sens, 4),
    'test_specificity': round(spec, 4),
    'n_critical': int(n_critical),
    'n_stable': int(n_stable),
    'pct_critical': round(n_critical/N*100, 1)
}
json.dump(out, open(os.path.join(BASE, 'crs_threshold_results.json'), 'w'), indent=2)
print(f"\n  Saved to: crs_threshold_results.json")
