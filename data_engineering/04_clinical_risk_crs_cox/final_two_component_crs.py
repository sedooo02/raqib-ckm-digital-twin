"""
final_two_component_crs.py
==========================
Final CRS design:
  CRS = alpha x S_NEWS2 + beta x S_CKM_Stage

S_NEWS2:      NEWS2 raw score normalized 0-100
              Source: Royal College of Physicians, NEWS2 Technical Report, 2017

S_CKM_Stage:  AHA 2023 CKM Syndrome staging (Stage 0-4 -> 0/25/50/75/100)
              Source: Ndumele et al., JACC 2023 (AHA CKM consensus)

alpha, beta:  Derived from Cox regression, ICU LOS, survivors only (n~8650)
              Same method as within-component weight derivation.
              Two variables only -> no multicollinearity.
"""

import pandas as pd, numpy as np, os, json, warnings
warnings.filterwarnings('ignore')
from lifelines import CoxPHFitter

BASE = r'e:\sedo\Graduction project\Digital Twin'

cox_df   = pd.read_csv(os.path.join(BASE, 'cox_full_cohort.csv'))
clean_df = pd.read_csv(os.path.join(BASE, 'mimic_digital_twin_cleaned.csv'))

# Merge - survivors only (competing risks fix)
df = clean_df.merge(
    cox_df[['hadm_id','icu_los_days','hospital_expire_flag']].drop_duplicates('hadm_id'),
    on='hadm_id', how='inner'
)
df['icu_los_days']         = pd.to_numeric(df['icu_los_days'], errors='coerce').clip(lower=0.1)
df['hospital_expire_flag'] = pd.to_numeric(df['hospital_expire_flag'], errors='coerce').fillna(0).astype(int)
df = df[df['hospital_expire_flag'] == 0].copy()
df['discharged'] = 1
N = len(df)
print(f"Survivors only: {N} patients  |  Median LOS: {df['icu_los_days'].median():.1f} days")

# ─────────────────────────────────────────────────────────────────
# S_NEWS2: NEWS2 raw score -> 0-100
# Source: Royal College of Physicians, NEWS2 Technical Report, 2017
#         (externally validated acute deterioration score)
# ─────────────────────────────────────────────────────────────────
df['S_NEWS2'] = np.clip(df['final_news2_score'], 0, 20) / 20.0 * 100

# ─────────────────────────────────────────────────────────────────
# S_CKM_Stage: AHA 2023 CKM Syndrome staging -> 0-100
# Source: Ndumele CE et al. JACC 2023;82(24):2287-2380
#         DOI: 10.1016/j.jacc.2023.09.010
#
# Stage 4: on dialysis (end-stage kidney disease / organ support)
# Stage 3: CKD stage 4-5 (eGFR < 30) without dialysis
# Stage 2: Diabetes, hypertension, or CKD stage 1-3
# Stage 1: Metabolic risk only (not identifiable in this cohort)
# Stage 0: No risk factors (not present in this CKM cohort)
#
# Normalization: 0->0, 1->25, 2->50, 3->75, 4->100
# ─────────────────────────────────────────────────────────────────
for c in ['has_diabetes','has_hypertension','has_ckd','on_dialysis']:
    df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)

# eGFR-based CKD staging
if 'egfr_stage' not in df.columns:
    df['egfr_stage'] = pd.cut(df['calc_egfr'],
        bins=[-1, 15, 29, 44, 59, 89, 10000],
        labels=[5, 4, 3, 2, 1, 0]).astype(float).fillna(0)
df['egfr_stage'] = pd.to_numeric(df['egfr_stage'], errors='coerce').fillna(0)

def assign_ckm_stage(row):
    if row['on_dialysis'] == 1:
        return 4
    if row['egfr_stage'] >= 4:          # eGFR < 30 = CKD stage 4-5
        return 3
    if (row['has_diabetes'] == 1 or
        row['has_hypertension'] == 1 or
        row['has_ckd'] == 1):
        return 2
    return 1                             # metabolic risk (everyone in cohort)

df['ckm_stage'] = df.apply(assign_ckm_stage, axis=1)
df['S_CKM'] = df['ckm_stage'] / 4.0 * 100   # 0->0, 1->25, 2->50, 3->75, 4->100

# ─────────────────────────────────────────────────────────────────
# Descriptive stats
# ─────────────────────────────────────────────────────────────────
print()
print("CKM Stage Distribution:")
for s in [1,2,3,4]:
    n = (df['ckm_stage'] == s).sum()
    print(f"  Stage {s}: {n:,} patients ({n/N*100:.1f}%)")

print()
print("Sub-score stats:")
for col in ['S_NEWS2','S_CKM']:
    v = df[col].dropna()
    print(f"  {col:<10} mean={v.mean():.1f}  std={v.std():.1f}  "
          f"min={v.min():.1f}  max={v.max():.1f}")

# Check correlation between the two components
corr = df[['S_NEWS2','S_CKM']].corr().iloc[0,1]
print(f"\nCorrelation between S_NEWS2 and S_CKM: {corr:.4f}")
print("(Should be near zero - they measure different things)")

# ─────────────────────────────────────────────────────────────────
# COX REGRESSION: Multivariate (2 variables, no collinearity concern)
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("  COX REGRESSION: S_NEWS2 + S_CKM on ICU LOS (survivors only)")
print("=" * 65)

sub = df[['S_NEWS2','S_CKM','icu_los_days','discharged']].dropna()
cph = CoxPHFitter(penalizer=0.1)
cph.fit(sub, duration_col='icu_los_days', event_col='discharged', show_progress=False)

print()
print(f"  Concordance Index (C-stat): {cph.concordance_index_:.4f}")
print()
print(f"  {'Component':<12} {'HR':>8} {'95% CI':>18} {'p':>8} {'Raw_w(1-HR)':>13}")
print("  " + "-"*62)

results = {}
for feat in ['S_NEWS2','S_CKM']:
    s     = cph.summary.loc[feat]
    hr    = float(np.exp(s['coef']))
    ci_lo = float(np.exp(s['coef lower 95%']))
    ci_hi = float(np.exp(s['coef upper 95%']))
    p     = float(s['p'])
    raw_w = max(1.0 - hr, 0.0)
    results[feat] = {'HR': round(hr,4), 'CI_lo': round(ci_lo,4),
                     'CI_hi': round(ci_hi,4), 'p': round(p,4), 'raw_w': round(raw_w,4)}
    ci_str = f"[{ci_lo:.3f},{ci_hi:.3f}]"
    print(f"  {feat:<12} {hr:>8.4f} {ci_str:>18} {p:>8.4f} {raw_w:>13.4f}")

# Normalize to 100%
total = sum(r['raw_w'] for r in results.values())
final = {f: round(r['raw_w']/total*100, 1) for f, r in results.items()}

print()
print("=" * 65)
print("  FINAL CRS FORMULA")
print("=" * 65)
a = final['S_NEWS2']
b = final['S_CKM']
print(f"""
  CRS = {a:.1f}% x S_NEWS2  +  {b:.1f}% x S_CKM_Stage

  Where:
    S_NEWS2    = (min(news2_raw, 20) / 20) x 100       [0-100]
    S_CKM_Stage = (ckm_stage / 4) x 100                [0-100]

    Stage 4 (dialysis)              -> S_CKM = 100
    Stage 3 (eGFR < 30)             -> S_CKM =  75
    Stage 2 (DM / HTN / CKD 1-3)   -> S_CKM =  50
    Stage 1 (metabolic risk only)   -> S_CKM =  25
    Stage 0 (no risk factors)       -> S_CKM =   0

  Sources:
    S_NEWS2 weights:   Royal College of Physicians, NEWS2 Report, 2017
    S_CKM stages:      Ndumele et al., JACC 2023, DOI:10.1016/j.jacc.2023.09.010
    alpha / beta:      Cox regression, ICU LOS, survivors only, n={N} MIMIC-IV patients
                       NEWS2 HR={results['S_NEWS2']['HR']}, p={results['S_NEWS2']['p']}
                       CKM    HR={results['S_CKM']['HR']},  p={results['S_CKM']['p']}
""")

# ─────────────────────────────────────────────────────────────────
# SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────────────────────────
def crs_score(row, w_news, w_ckm):
    return w_news * row['S_NEWS2'] + w_ckm * row['S_CKM']

base_w = (a/100, b/100)
base_crs    = sub.apply(lambda r: crs_score(r, *base_w), axis=1)
base_thresh = base_crs.quantile(0.75)
base_labels = (base_crs >= base_thresh).astype(int)

combos = {
    f"Data-derived ({a:.0f}/{b:.0f})": (a/100, b/100),
    "50/50":                           (0.50, 0.50),
    "60/40":                           (0.60, 0.40),
    "70/30":                           (0.70, 0.30),
    "40/60":                           (0.40, 0.60),
}

print("=" * 65)
print("  SENSITIVITY ANALYSIS")
print(f"  {'Weights':<30} {'Critical%':>10} {'Agree_baseline':>15}")
print("  " + "-"*56)
for name, (wn, wc) in combos.items():
    scores = sub.apply(lambda r: crs_score(r, wn, wc), axis=1)
    thresh = scores.quantile(0.75)
    lbls   = (scores >= thresh).astype(int)
    agree  = (lbls == base_labels).mean() * 100
    print(f"  {name:<30} {25.0:>9.1f}% {agree:>14.1f}%")

json.dump({'formula': f'CRS = {a}% x S_NEWS2 + {b}% x S_CKM',
           'alpha_news2_pct': a, 'beta_ckm_pct': b,
           'cox_results': results, 'n_survivors': N,
           'source_news2': 'Royal College of Physicians, NEWS2 Technical Report, 2017',
           'source_ckm': 'Ndumele et al., JACC 2023, DOI:10.1016/j.jacc.2023.09.010'},
          open(os.path.join(BASE, 'final_two_component_weights.json'), 'w'), indent=2)
print(f"\n  Saved to: final_two_component_weights.json")
