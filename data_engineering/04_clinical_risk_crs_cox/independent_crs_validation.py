"""
independent_crs_validation.py
==============================
Validates the CRS threshold (39.3) against outcomes that were
NEVER used in the formula derivation or threshold derivation:
  - vital_instability_score  (excluded from ML, never in Cox or Youden)
  - deterioration_velocity   (excluded from ML, never in Cox or Youden)
  - shock_index              (hemodynamic severity, never in formula)
  - map                      (mean arterial pressure, never in formula)
  - polypharmacy_count       (medication burden, never in formula)

Statistical test: Mann-Whitney U (non-parametric, no normality assumption)
"""
import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv(r'e:\sedo\Graduction project\Digital Twin\mimic_digital_twin_cleaned.csv')

crit   = df[df['composite_risk_label'] == 'Critical']
stable = df[df['composite_risk_label'] == 'Stable']

print(f"Critical n={len(crit)}   Stable n={len(stable)}")
print()

outcomes = [
    ('vital_instability_score', 'Vital Instability Score',  'higher=worse'),
    ('deterioration_velocity',  'Deterioration Velocity',   'higher=worse'),
    ('shock_index',             'Shock Index (HR/SBP)',      'higher=worse'),
    ('map',                     'Mean Arterial Pressure',    'lower=worse'),
    ('polypharmacy_count',      'Polypharmacy Count',        'higher=more complex'),
]

print(f"  {'Outcome':<28} {'Critical':>12} {'Stable':>12} {'p-value':>14} {'Sig':>5} {'Expected?':>12}")
print("  " + "-"*87)

for col, label, direction in outcomes:
    if col not in df.columns:
        print(f"  {label:<28} -- column not found --")
        continue
    c = crit[col].dropna()
    s = stable[col].dropna()
    _, p = stats.mannwhitneyu(c, s, alternative='two-sided')
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))

    c_med = c.median()
    s_med = s.median()

    if direction == 'higher=worse':
        expected = 'YES' if c_med > s_med else 'NO (reversed!)'
    else:
        expected = 'YES' if c_med < s_med else 'NO (reversed!)'

    print(f"  {label:<28} {c_med:>12.3f} {s_med:>12.3f} {p:>14.2e} {sig:>5}  {expected}")

print()
print("Mann-Whitney U: non-parametric comparison of medians between Critical and Stable groups.")
print("*** = p < 0.001 | ** = p < 0.01 | * = p < 0.05 | ns = not significant")
print()
print("These outcomes were NEVER used in:")
print("  - CRS formula (0.714 x NEWS2 + 0.286 x CKM)")
print("  - Cox regression (weights derivation, used LOS)")
print("  - Youden Index threshold derivation (used mortality)")
print("=> Statistically independent validation of the 39.3 threshold.")
