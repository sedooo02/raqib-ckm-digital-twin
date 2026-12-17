"""
Build Diagnosis Labels v2 -- Redesigned CKM Diagnosis Targets
==============================================================
Creates 8 binary diagnosis targets in TWO groups:

GROUP A: CKM TRIAD DETECTION (3 targets)
  Uses has_diabetes / has_hypertension / has_ckd as labels.
  For EACH target, we remove directly diagnostic features to force
  the model to detect conditions from cross-system signals.

GROUP B: CKM COMPLICATIONS (5 targets)
  Uses ICD codes from diagnosed_diseases to detect specific
  multi-organ complications of CKM syndrome.

Input:  mimic_digital_twin_cleaned.csv
Output: mimic_diagnosis_labels_v2.csv (original + 8 target columns)
        diagnosis_feature_sets.json   (per-target excluded features)

Usage:
  python build_diagnosis_labels_v2.py
"""

import pandas as pd
import numpy as np
import os
import json

# --- Configuration ---
if os.path.exists('/content'):
    BASE_DIR = '/content'
    print("Running on Google Colab")
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Running locally: {BASE_DIR}")

INPUT_FILE = os.path.join(BASE_DIR, 'mimic_digital_twin_cleaned.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'mimic_diagnosis_labels_v2.csv')
FEATURE_SETS_FILE = os.path.join(BASE_DIR, 'diagnosis_feature_sets.json')


# =============================================================================
# GROUP A: CKM TRIAD DETECTION
# =============================================================================
# The key: for each condition, we EXCLUDE the direct diagnostic features.
# This forces the model to learn cross-system patterns.

# Features to EXCLUDE when predicting each condition
EXCLUDED_FEATURES = {
    'target_has_diabetes': [
        'has_diabetes',          # The label itself
        'lab_hba1c',             # Direct diabetes marker
        'vital_blood_glucose',   # Direct diabetes marker
        'on_insulin',            # Direct treatment indicator
        'on_oral_hypoglycemic',  # Direct treatment indicator
    ],
    'target_has_hypertension': [
        'has_hypertension',      # The label itself
        'vital_sbp',             # Direct BP measurement
        'vital_dbp',             # Direct BP measurement
        'sbp_mean',              # Derived from SBP
        'sbp_std',               # Derived from SBP
        'sbp_slope',             # Derived from SBP
        'dbp_mean',              # Derived from DBP
        'dbp_std',               # Derived from DBP
        'dbp_slope',             # Derived from DBP
        'map',                   # Derived from SBP/DBP
        'map_trend',             # Derived from MAP
        'pulse_pressure',        # Derived from SBP-DBP
        'on_ace_arb',            # Direct HTN treatment
    ],
    'target_has_ckd': [
        'has_ckd',               # The label itself
        'calc_egfr',             # Direct CKD marker
        'lab_creatinine',        # Direct kidney marker
        'lab_bun',               # Direct kidney marker
        'egfr_stage',            # Derived from eGFR
        'renal_composite',       # Derived from kidney labs
        'on_dialysis',           # Direct CKD treatment
        'age_ckd_interaction',   # Uses has_ckd
    ],
}


def build_triad_labels(df):
    """Build CKM triad detection targets."""
    print("\n--- GROUP A: CKM TRIAD DETECTION ---")
    print("  (Each target removes directly diagnostic features)")

    # Target 1: Diabetes detection
    df['target_has_diabetes'] = df['has_diabetes'].astype(int)
    pos = df['target_has_diabetes'].sum()
    print(f"\n  target_has_diabetes: {pos} positive ({pos/len(df)*100:.1f}%)")
    print(f"    Excluded features: {EXCLUDED_FEATURES['target_has_diabetes']}")

    # Target 2: Hypertension detection
    df['target_has_hypertension'] = df['has_hypertension'].astype(int)
    pos = df['target_has_hypertension'].sum()
    print(f"\n  target_has_hypertension: {pos} positive ({pos/len(df)*100:.1f}%)")
    print(f"    Excluded features: {EXCLUDED_FEATURES['target_has_hypertension']}")

    # Target 3: CKD detection
    df['target_has_ckd'] = df['has_ckd'].astype(int)
    pos = df['target_has_ckd'].sum()
    print(f"\n  target_has_ckd: {pos} positive ({pos/len(df)*100:.1f}%)")
    print(f"    Excluded features: {EXCLUDED_FEATURES['target_has_ckd']}")

    return df


# =============================================================================
# GROUP B: CKM COMPLICATIONS
# =============================================================================

def build_complication_labels(df):
    """
    Build CKM complication targets from ICD diagnosis codes.
    Uses richer pattern matching on diagnosed_diseases text.
    """
    print("\n--- GROUP B: CKM COMPLICATIONS ---")
    print("  (From ICD codes in diagnosed_diseases)")

    diseases = df['diagnosed_diseases'].fillna('').str.lower()

    # Target 4: Diabetic Kidney Disease (DM causing CKD)
    df['target_dm_kidney'] = (
        diseases.str.contains('diabetes', regex=False) &
        (
            diseases.str.contains('renal', regex=False) |
            diseases.str.contains('kidney', regex=False) |
            diseases.str.contains('nephropathy', regex=False)
        )
    ).astype(int)
    pos = df['target_dm_kidney'].sum()
    print(f"\n  target_dm_kidney (Diabetic Kidney Disease): {pos} ({pos/len(df)*100:.1f}%)")

    # Target 5: Diabetic Neuropathy (DM causing nerve damage)
    df['target_dm_neuropathy'] = (
        diseases.str.contains('neuropathy', regex=False) |
        diseases.str.contains('neurological manifestation', regex=False) |
        diseases.str.contains('polyneuropathy', regex=False)
    ).astype(int)
    pos = df['target_dm_neuropathy'].sum()
    print(f"  target_dm_neuropathy (Diabetic Neuropathy): {pos} ({pos/len(df)*100:.1f}%)")

    # Target 6: Hypertensive Heart Disease (HTN causing heart problems)
    df['target_htn_heart'] = (
        (
            diseases.str.contains('hypertensive heart', regex=False) |
            diseases.str.contains('hypertensive chronic kidney disease', regex=False)
        ) &
        diseases.str.contains('heart failure', regex=False)
    ).astype(int)
    pos = df['target_htn_heart'].sum()
    print(f"  target_htn_heart (Hypertensive Heart Disease): {pos} ({pos/len(df)*100:.1f}%)")

    # Target 7: Advanced CKD (Stage 4, 5 or ESRD)
    df['target_advanced_ckd'] = (
        diseases.str.contains('stage 4', regex=False) |
        diseases.str.contains('stage iv', regex=False) |
        diseases.str.contains('stage 5', regex=False) |
        diseases.str.contains('stage v', regex=False) |
        diseases.str.contains('end stage renal', regex=False)
    ).astype(int)
    pos = df['target_advanced_ckd'].sum()
    print(f"  target_advanced_ckd (Advanced CKD Stage 4-5/ESRD): {pos} ({pos/len(df)*100:.1f}%)")

    # Target 8: Anemia in CKD (CKD causing blood problems)
    df['target_anemia_ckd'] = (
        diseases.str.contains('anemia', regex=False) &
        (
            diseases.str.contains('kidney', regex=False) |
            diseases.str.contains('renal', regex=False) |
            diseases.str.contains('ckd', regex=False)
        )
    ).astype(int)
    pos = df['target_anemia_ckd'].sum()
    print(f"  target_anemia_ckd (Anemia in CKD): {pos} ({pos/len(df)*100:.1f}%)")

    return df


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("BUILD DIAGNOSIS LABELS v2 (REDESIGNED)")
    print("=" * 60)

    # Load data
    print(f"\nLoading {INPUT_FILE}...")
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found!")
        print("Run clean_and_engineer_features.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"  Shape: {df.shape}")

    # Remove any old target columns
    old_targets = [c for c in df.columns if c.startswith('target_')]
    if old_targets:
        print(f"  Removing {len(old_targets)} old target columns: {old_targets}")
        df = df.drop(columns=old_targets)

    # Build labels
    df = build_triad_labels(df)
    df = build_complication_labels(df)

    # Save feature sets (which features to exclude per target)
    print(f"\nSaving feature exclusion sets to {FEATURE_SETS_FILE}...")
    with open(FEATURE_SETS_FILE, 'w') as f:
        json.dump(EXCLUDED_FEATURES, f, indent=2)

    # Save dataset
    print(f"Saving to {OUTPUT_FILE}...")
    df.to_csv(OUTPUT_FILE, index=False)

    # Summary
    target_cols = [c for c in df.columns if c.startswith('target_')]
    print(f"\n{'=' * 60}")
    print(f"DONE! Created {len(target_cols)} diagnosis targets:")
    print(f"\n  GROUP A: CKM TRIAD DETECTION (indirect features only)")
    for c in target_cols[:3]:
        count = df[c].sum()
        print(f"    {c}: {count} positive ({count/len(df)*100:.1f}%)")

    print(f"\n  GROUP B: CKM COMPLICATIONS (from ICD codes)")
    for c in target_cols[3:]:
        count = df[c].sum()
        print(f"    {c}: {count} positive ({count/len(df)*100:.1f}%)")

    print(f"\n  Output shape: {df.shape}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Feature sets: {FEATURE_SETS_FILE}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
