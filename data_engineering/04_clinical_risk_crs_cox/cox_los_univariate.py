"""
cox_los_univariate.py
=====================
Univariate Cox regression for all CRS variables using ICU Length of Stay
as the outcome (time-to-discharge), event flag = 1 for all patients.

Interpretation:
    - Outcome = time until discharge (longer stay = more severe disease)
    - Event flag = 1 for ALL patients (everyone is eventually discharged)
    - HR > 1 means variable -> faster discharge -> LESS severe
    - HR < 1 means variable -> slower discharge -> MORE severe
    - CRS weight = max(1 - HR, 0)  [floored at zero]

Variables covered:
    - Labs (9 deviation scores)
    - Comorbidities (has_diabetes, has_hypertension, has_ckd, is_anemic, egfr_stage)
    - Treatments (on_dialysis, on_insulin, on_anticoagulant, on_ace_arb,
                  on_beta_blocker, on_diuretic, polypharmacy_count)
"""

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')
from lifelines import CoxPHFitter

BASE = r'e:\sedo\Graduction project\Digital Twin'

# ── Load data ─────────────────────────────────────────────────────────────────
cox_df   = pd.read_csv(os.path.join(BASE, 'cox_full_cohort.csv'))
clean_df = pd.read_csv(os.path.join(BASE, 'mimic_digital_twin_cleaned.csv'))

# Merge to get lab values + LOS
merged_raw = clean_df.merge(
    cox_df[['hadm_id', 'icu_los_days', 'hospital_expire_flag']].drop_duplicates('hadm_id'),
    on='hadm_id', how='inner'
)
merged_raw['icu_los_days'] = pd.to_numeric(merged_raw['icu_los_days'], errors='coerce').clip(lower=0.1)
merged_raw['hospital_expire_flag'] = pd.to_numeric(merged_raw['hospital_expire_flag'], errors='coerce').fillna(0).astype(int)

# FIX: Filter to SURVIVORS ONLY (competing risks correction)
# Patients who died are EXCLUDED — their LOS ended due to death, not recovery.
# Including them would make "dying quickly" look like fast discharge = less severe.
# Keeping only discharged-alive patients gives a clean "time to recovery" outcome.
merged = merged_raw[merged_raw['hospital_expire_flag'] == 0].copy()

n_excluded = len(merged_raw) - len(merged)
print(f"Competing risks fix: excluded {n_excluded} deaths ({n_excluded/len(merged_raw)*100:.1f}%)")
print(f"Survivors only cohort: {len(merged)} patients")

# Event flag = 1 for ALL survivors (every survivor is eventually discharged)
merged['discharged'] = 1

N = len(merged)
print(f"Dataset: {N} patients")
print(f"Avg ICU LOS: {merged['icu_los_days'].mean():.1f} days")
print(f"Median ICU LOS: {merged['icu_los_days'].median():.1f} days")

# ── Compute lab deviation scores (same as build_composite_risk_label.py) ──────
merged['dev_creatinine'] = np.clip((merged['lab_creatinine'] - 1.2) / 3.0,   0, 1)
merged['dev_bun']        = np.clip((merged['lab_bun'] - 20) / 40.0,           0, 1)
merged['dev_egfr']       = np.clip((90 - merged['calc_egfr']) / 75.0,         0, 1)
k_dev = np.abs(merged['lab_potassium'] - 4.25) - 0.75
merged['dev_potassium']  = np.clip(k_dev / 2.0,                               0, 1)
na_dev = np.abs(merged['lab_sodium'] - 140.5) - 4.5
merged['dev_sodium']     = np.clip(na_dev / 15.0,                             0, 1)
merged['dev_hemoglobin'] = np.clip((12 - merged['lab_hemoglobin']) / 6.0,     0, 1)
merged['dev_hba1c']      = np.clip((merged['lab_hba1c'] - 5.7) / 6.0,        0, 1)
g_dev = np.maximum(
    (merged['vital_blood_glucose'] - 140) / 200,
    (70 - merged['vital_blood_glucose']) / 40
)
merged['dev_glucose']    = np.clip(g_dev,                                     0, 1)
merged['dev_albumin']    = np.clip((3.5 - merged['lab_albumin']) / 2.0,       0, 1)

# polypharmacy normalized
merged['polypharmacy_norm'] = merged.get(
    'polypharmacy_count',
    pd.Series(0, index=merged.index)
).clip(0, 20) / 20.0

# ── Univariate Cox helper ──────────────────────────────────────────────────────
def run_univariate(df, feature, duration='icu_los_days', event='discharged'):
    sub = df[[feature, duration, event]].dropna()
    sub = sub[sub[feature].notna()]
    if sub[feature].std() == 0 or len(sub) < 50:
        return None
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(sub, duration_col=duration, event_col=event, show_progress=False)
    s = cph.summary.loc[feature]
    hr    = float(np.exp(s['coef']))
    ci_lo = float(np.exp(s['coef lower 95%']))
    ci_hi = float(np.exp(s['coef upper 95%']))
    p     = float(s['p'])
    # CRS weight = max(1 - HR, 0)
    # HR < 1 means longer stay (more severe) -> positive weight
    # HR > 1 means shorter stay (less severe) -> weight = 0
    crs_weight = round(max(1.0 - hr, 0.0), 4)
    sig = p < 0.05
    direction = "longer_stay (MORE SEVERE)" if hr < 1.0 else "shorter_stay (less severe)"
    return {
        'HR':        round(hr, 4),
        'CI_lo':     round(ci_lo, 4),
        'CI_hi':     round(ci_hi, 4),
        'p':         round(p, 4),
        'sig':       sig,
        'direction': direction,
        'crs_weight_raw': crs_weight
    }

# ── Variable groups ───────────────────────────────────────────────────────────
lab_vars = [
    'dev_creatinine', 'dev_bun', 'dev_egfr', 'dev_potassium',
    'dev_sodium', 'dev_hemoglobin', 'dev_hba1c', 'dev_glucose', 'dev_albumin'
]

comorbidity_vars = [
    'has_diabetes', 'has_hypertension', 'has_ckd', 'is_anemic',
    'egfr_stage', 'total_disease_count'
]

treatment_vars = [
    'on_dialysis', 'on_insulin', 'on_anticoagulant',
    'on_ace_arb', 'on_beta_blocker', 'on_diuretic', 'polypharmacy_norm'
]

# ── Run and print ─────────────────────────────────────────────────────────────
all_results = {}

def print_section(title, variables):
    print()
    print("=" * 75)
    print(f"  {title}")
    print("=" * 75)
    print(f"  {'Variable':<22} {'HR':>7} {'95% CI':>18} {'p':>8} {'Sig':>5} {'CRS_weight':>11} {'Direction'}")
    print("  " + "-"*73)
    for var in variables:
        if var not in merged.columns:
            print(f"  {var:<22} -- NOT IN DATASET --")
            continue
        r = run_univariate(merged, var)
        if r is None:
            print(f"  {var:<22} -- insufficient variance --")
            continue
        all_results[var] = r
        sig_str = "YES" if r['sig'] else "no"
        ci_str = f"[{r['CI_lo']:.3f},{r['CI_hi']:.3f}]"
        print(f"  {var:<22} {r['HR']:>7.4f} {ci_str:>18} {r['p']:>8.4f} {sig_str:>5} {r['crs_weight_raw']:>11.4f}  {r['direction']}")

print_section("LABS — Deviation Scores", lab_vars)
print_section("COMORBIDITIES", comorbidity_vars)
print_section("TREATMENTS", treatment_vars)

# ── Normalize weights within each component ───────────────────────────────────
print()
print("=" * 75)
print("  NORMALIZED CRS WEIGHTS (per component)")
print("  Rule: keep only sig=YES AND direction=longer_stay")
print("=" * 75)

def normalize_component(variables, label):
    kept = {v: all_results[v] for v in variables
            if v in all_results
            and all_results[v]['sig']
            and all_results[v]['HR'] < 1.0}
    if not kept:
        print(f"\n  {label}: NO variables meet criteria.")
        return {}
    total = sum(r['crs_weight_raw'] for r in kept.values())
    print(f"\n  {label}:")
    print(f"  {'Variable':<22} {'HR':>7} {'raw_weight':>12} {'norm_weight':>13} {'Source'}")
    print("  " + "-"*70)
    out = {}
    for v, r in kept.items():
        nw = round(r['crs_weight_raw'] / total, 4)
        out[v] = {'HR': r['HR'], 'p': r['p'], 'raw_weight': r['crs_weight_raw'], 'norm_weight': nw}
        print(f"  {v:<22} {r['HR']:>7.4f} {r['crs_weight_raw']:>12.4f} {nw:>13.4f}  Data-derived (MIMIC-IV LOS Cox)")
    return out

lab_final       = normalize_component(lab_vars,       "LAB COMPONENT")
comorb_final    = normalize_component(comorbidity_vars,"COMORBIDITY COMPONENT")
treatment_final = normalize_component(treatment_vars,  "TREATMENT COMPONENT")

# ── Save ──────────────────────────────────────────────────────────────────────
output = {
    "method": "Univariate Cox regression, outcome=ICU LOS (time-to-discharge), event=1 for all",
    "interpretation": "HR < 1 = longer stay = more severe = positive CRS weight. HR > 1 = shorter stay = removed.",
    "n_patients": N,
    "lab_weights": lab_final,
    "comorbidity_weights": comorb_final,
    "treatment_weights": treatment_final,
    "all_raw_results": {k: v for k, v in all_results.items()}
}

out_path = os.path.join(BASE, 'cox_los_weights.json')
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n  Saved to: cox_los_weights.json")
print("=" * 75)
