"""
diagnostics_collinearity.py
===========================
Runs the diagnostics the spec required BEFORE any deletion decision:
1. Univariate Cox for each medication — one at a time, no other covariates
2. Univariate Cox for creatinine alone, eGFR alone, together
3. Univariate Cox for HbA1c alone, glucose alone, together
4. Comparison table: univariate vs multivariate sign+magnitude
"""
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
from lifelines import CoxPHFitter

BASE = r'e:\sedo\Graduction project\Digital Twin'
cox_df   = pd.read_csv(os.path.join(BASE, 'cox_full_cohort.csv'))
clean_df = pd.read_csv(os.path.join(BASE, 'mimic_digital_twin_cleaned.csv'))

# Merge to get lab values + outcome
merged = clean_df.merge(
    cox_df[['hadm_id','hospital_expire_flag','icu_los_days']].drop_duplicates('hadm_id'),
    on='hadm_id', how='inner'
)
merged['icu_los_days'] = pd.to_numeric(merged['icu_los_days'], errors='coerce').clip(lower=0.1)
merged['hospital_expire_flag'] = merged['hospital_expire_flag'].astype(int)
N = len(merged)
print(f"Dataset: {N} patients, {merged['hospital_expire_flag'].sum()} deaths")

def univariate(df, feature, duration='icu_los_days', event='hospital_expire_flag'):
    sub = df[[feature, duration, event]].dropna()
    if sub[feature].std() == 0:
        return None
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(sub, duration_col=duration, event_col=event, show_progress=False)
    s = cph.summary.loc[feature]
    return {
        'HR':    round(float(np.exp(s['coef'])), 4),
        'CI_lo': round(float(np.exp(s['coef lower 95%'])), 4),
        'CI_hi': round(float(np.exp(s['coef upper 95%'])), 4),
        'p':     round(float(s['p']), 4)
    }

def joint(df, features, duration='icu_los_days', event='hospital_expire_flag'):
    sub = df[features + [duration, event]].dropna()
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(sub, duration_col=duration, event_col=event, show_progress=False)
    out = {}
    for f in features:
        s = cph.summary.loc[f]
        out[f] = {
            'HR':    round(float(np.exp(s['coef'])), 4),
            'p':     round(float(s['p']), 4)
        }
    return out

print()
print("="*70)
print("DIAGNOSTIC 1 — MEDICATIONS: Univariate vs Multivariate")
print("="*70)

# Multivariate (from previous run — reproduce here for comparison)
med_feats = ['on_dialysis','on_insulin','on_anticoagulant',
             'on_ace_arb','on_beta_blocker','on_diuretic']

# Map from cox_full_cohort which has these columns
cox_meds = cox_df[['hadm_id'] + med_feats].drop_duplicates('hadm_id')
med_df = clean_df[['hadm_id']].merge(
    cox_df[['hadm_id','hospital_expire_flag','icu_los_days'] + med_feats].drop_duplicates('hadm_id'),
    on='hadm_id', how='inner'
)
med_df['icu_los_days'] = pd.to_numeric(med_df['icu_los_days'], errors='coerce').clip(lower=0.1)
for f in med_feats:
    med_df[f] = pd.to_numeric(med_df[f], errors='coerce').fillna(0).astype(int)

multi = joint(med_df, med_feats)

print(f"\n{'Feature':<22} {'Uni_HR':>8} {'Uni_p':>7} | {'Multi_HR':>9} {'Multi_p':>8} | {'Sign_flip?':>11}")
print("-"*75)
for f in med_feats:
    uni = univariate(med_df, f)
    if uni:
        mu = multi.get(f, {})
        uni_pos  = uni['HR'] >= 1.0
        multi_pos = mu.get('HR', 1.0) >= 1.0
        flip = "*** FLIP ***" if uni_pos != multi_pos else "same"
        print(f"{f:<22} {uni['HR']:>8.4f} {uni['p']:>7.4f} | {mu.get('HR','-'):>9} {mu.get('p','-'):>8} | {flip:>11}")

print()
print("="*70)
print("DIAGNOSTIC 2 — KIDNEY LABS: Creatinine alone / eGFR alone / Together")
print("="*70)

lab_df = merged[['lab_creatinine','calc_egfr','hospital_expire_flag','icu_los_days']].dropna()

# Normalize to [0,1] scale same as lab component
lab_df = lab_df.copy()
lab_df['creatinine_dev'] = np.clip((lab_df['lab_creatinine'] - 1.2) / 3.0, 0, 1)
lab_df['egfr_dev']       = np.clip((90 - lab_df['calc_egfr']) / 75.0, 0, 1)

r_cr_alone = univariate(lab_df, 'creatinine_dev')
r_egfr_alone = univariate(lab_df, 'egfr_dev')
r_joint = joint(lab_df, ['creatinine_dev','egfr_dev'])

print(f"\nCreatinine alone:   HR={r_cr_alone['HR']:.4f}  p={r_cr_alone['p']:.4f}")
print(f"eGFR alone:         HR={r_egfr_alone['HR']:.4f}  p={r_egfr_alone['p']:.4f}")
print(f"Joint creatinine:   HR={r_joint['creatinine_dev']['HR']:.4f}  p={r_joint['creatinine_dev']['p']:.4f}")
print(f"Joint eGFR:         HR={r_joint['egfr_dev']['HR']:.4f}  p={r_joint['egfr_dev']['p']:.4f}")
cr_corr = lab_df[['creatinine_dev','egfr_dev']].corr().iloc[0,1]
print(f"\nCorrelation creatinine_dev vs egfr_dev: {cr_corr:.4f}")
print("--> Both in same model = collinearity artifact" if abs(cr_corr) > 0.5 else "--> Moderate correlation")

print()
print("="*70)
print("DIAGNOSTIC 3 — GLYCEMIC LABS: HbA1c alone / Glucose alone / Together")
print("="*70)

glyc_df = merged[['lab_hba1c','vital_blood_glucose','hospital_expire_flag','icu_los_days']].dropna()
glyc_df = glyc_df.copy()
glyc_df['hba1c_dev']   = np.clip((glyc_df['lab_hba1c'] - 5.7) / 6.0, 0, 1)
g_dev = np.maximum((glyc_df['vital_blood_glucose'] - 140) / 200,
                   (70 - glyc_df['vital_blood_glucose']) / 40)
glyc_df['glucose_dev'] = np.clip(g_dev, 0, 1)

r_hba1c_alone  = univariate(glyc_df, 'hba1c_dev')
r_glucose_alone = univariate(glyc_df, 'glucose_dev')
r_glyc_joint    = joint(glyc_df, ['hba1c_dev','glucose_dev'])

print(f"\nHbA1c alone:        HR={r_hba1c_alone['HR']:.4f}  p={r_hba1c_alone['p']:.4f}")
print(f"Glucose alone:      HR={r_glucose_alone['HR']:.4f}  p={r_glucose_alone['p']:.4f}")
print(f"Joint HbA1c:        HR={r_glyc_joint['hba1c_dev']['HR']:.4f}  p={r_glyc_joint['hba1c_dev']['p']:.4f}")
print(f"Joint Glucose:      HR={r_glyc_joint['glucose_dev']['HR']:.4f}  p={r_glyc_joint['glucose_dev']['p']:.4f}")
glyc_corr = glyc_df[['hba1c_dev','glucose_dev']].corr().iloc[0,1]
print(f"\nCorrelation HbA1c_dev vs glucose_dev: {glyc_corr:.4f}")

print()
print("="*70)
print("SUMMARY — Sign flips confirm collinearity artifacts")
print("="*70)
