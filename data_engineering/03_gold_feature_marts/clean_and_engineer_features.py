"""
Clean & Engineer Features for Digital Twin Dataset
====================================================
Phase 0: Fixes critical outliers, encodes categoricals,
adds clinically-meaningful engineered features.

Input:  mimic_digital_twin_final_matrix.csv
Output: mimic_digital_twin_cleaned.csv

Issues Fixed:
  - vital_blood_glucose max 999,999 -> clamped [30, 600]
  - vital_spo2 max 9,900,000 -> clamped [50, 100]
  - Other vitals clamped to physiological ranges
  - gender encoded M=1, F=0
  - Redundant weight_mean removed (r=0.99 with patient_weight_kg)

Engineered Features:
  - MAP (Mean Arterial Pressure)
  - Pulse Pressure
  - Shock Index (Allgöwer)
  - Renal Composite Score
  - HR×SBP interaction
  - Age×CKD interaction
  - eGFR stage (ordinal)
  - Anemia flag
  - Polypharmacy count
"""

import pandas as pd
import numpy as np
import os

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, 'mimic_digital_twin_final_matrix.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'mimic_digital_twin_cleaned.csv')


# =============================================================================
# CLINICAL CLAMPING RANGES (physiologically valid)
# =============================================================================
CLAMP_RANGES = {
    'vital_heart_rate':          (20, 250),
    'vital_respiratory_rate':    (4, 60),
    'vital_sbp':                 (40, 260),
    'vital_dbp':                 (20, 180),
    'vital_temperature_c':       (32, 42),
    'vital_spo2':                (50, 100),
    'vital_blood_glucose':       (30, 600),
    'patient_weight_kg':         (20, 300),
    'lab_creatinine':            (0.1, 25),
    'lab_bun':                   (1, 300),
    'lab_potassium':             (1.5, 9),
    'lab_sodium':                (110, 180),
    'lab_hemoglobin':            (2, 22),
    'lab_albumin':               (0.5, 6),
    'calc_egfr':                 (1, 200),
    'lab_hba1c':                 (3, 20),
    'lab_hdl':                   (3, 250),
    # Trend features - clamp the raw vital-derived stats too
    'heart_rate_mean':           (20, 250),
    'sbp_mean':                  (40, 260),
    'dbp_mean':                  (20, 180),
    'spo2_mean':                 (50, 100),
    'resp_rate_mean':            (4, 60),
    'temp_c_mean':               (32, 42),
    'weight_mean':               (20, 300),
}


def clamp_outliers(df):
    """Clamp feature values to physiologically valid ranges."""
    print("\n--- Clamping Outliers ---")
    for col, (lo, hi) in CLAMP_RANGES.items():
        if col not in df.columns:
            continue
        n_below = (df[col] < lo).sum()
        n_above = (df[col] > hi).sum()
        if n_below + n_above > 0:
            print(f"  {col}: {n_below} below {lo}, {n_above} above {hi} -> clamped")
            df[col] = df[col].clip(lo, hi)
    return df


def encode_categoricals(df):
    """Encode categorical columns as numeric."""
    print("\n--- Encoding Categoricals ---")
    # Gender: M=1, F=0
    if 'gender' in df.columns:
        df['gender'] = (df['gender'] == 'M').astype(int)
        print(f"  gender: M->1, F->0 (distribution: {df['gender'].value_counts().to_dict()})")
    return df


def remove_redundant(df):
    """Remove highly redundant features."""
    print("\n--- Removing Redundant Features ---")
    # weight_mean is 0.99 correlated with patient_weight_kg
    if 'weight_mean' in df.columns:
        df = df.drop(columns=['weight_mean'])
        print("  Dropped: weight_mean (r=0.99 with patient_weight_kg)")
    return df


def engineer_features(df):
    """Add clinically-meaningful engineered features."""
    print("\n--- Engineering Clinical Features ---")

    # 1. MAP — Mean Arterial Pressure = (SBP + 2×DBP) / 3
    df['map'] = (df['vital_sbp'] + 2 * df['vital_dbp']) / 3
    print(f"  map (Mean Arterial Pressure): mean={df['map'].mean():.1f}")

    # 2. Pulse Pressure = SBP - DBP
    df['pulse_pressure'] = df['vital_sbp'] - df['vital_dbp']
    print(f"  pulse_pressure: mean={df['pulse_pressure'].mean():.1f}")

    # 3. Shock Index = HR / SBP (Allgöwer index, >0.7 suggests shock)
    df['shock_index'] = df['vital_heart_rate'] / df['vital_sbp'].clip(lower=1)
    print(f"  shock_index: mean={df['shock_index'].mean():.3f}")

    # 4. MAP from trends (using mean vitals)
    df['map_trend'] = (df['sbp_mean'] + 2 * df['dbp_mean']) / 3
    print(f"  map_trend: mean={df['map_trend'].mean():.1f}")

    # 5. Renal Composite Score = creatinine × BUN / eGFR
    #    Higher = worse renal function
    df['renal_composite'] = (df['lab_creatinine'] * df['lab_bun']) / df['calc_egfr'].clip(lower=1)
    print(f"  renal_composite: mean={df['renal_composite'].mean():.2f}")

    # 6. HR × SBP interaction (rate-pressure product, cardiac workload proxy)
    df['rate_pressure_product'] = df['vital_heart_rate'] * df['vital_sbp'] / 100
    print(f"  rate_pressure_product: mean={df['rate_pressure_product'].mean():.1f}")

    # 7. Age × CKD interaction (older CKD patients are higher risk)
    df['age_ckd_interaction'] = df['age'] * df['has_ckd']
    print(f"  age_ckd_interaction: mean={df['age_ckd_interaction'].mean():.1f}")

    # 8. eGFR Stage (ordinal encoding of kidney function)
    #    Stage 1: >=90, Stage 2: 60-89, Stage 3a: 45-59, Stage 3b: 30-44, Stage 4: 15-29, Stage 5: <15
    conditions = [
        df['calc_egfr'] >= 90,
        df['calc_egfr'] >= 60,
        df['calc_egfr'] >= 45,
        df['calc_egfr'] >= 30,
        df['calc_egfr'] >= 15,
    ]
    choices = [0, 1, 2, 3, 4]  # Higher = worse
    df['egfr_stage'] = np.select(conditions, choices, default=5)
    print(f"  egfr_stage: distribution={dict(zip(*np.unique(df['egfr_stage'], return_counts=True)))}")

    # 9. Anemia flag (hemoglobin < 10)
    df['is_anemic'] = (df['lab_hemoglobin'] < 10).astype(int)
    print(f"  is_anemic: {df['is_anemic'].sum()} patients ({df['is_anemic'].mean()*100:.1f}%)")

    # 10. Polypharmacy count (sum of medication flags)
    med_cols = ['on_insulin', 'on_oral_hypoglycemic', 'on_ace_arb', 'on_beta_blocker',
                'on_diuretic', 'on_statin', 'on_anticoagulant', 'on_dialysis']
    df['polypharmacy_count'] = df[med_cols].sum(axis=1)
    print(f"  polypharmacy_count: mean={df['polypharmacy_count'].mean():.1f}, max={df['polypharmacy_count'].max()}")

    # 11. Vital instability score (sum of all vital std values, normalized)
    std_cols = ['heart_rate_std', 'sbp_std', 'dbp_std', 'spo2_std', 'resp_rate_std', 'temp_c_std']
    existing_std_cols = [c for c in std_cols if c in df.columns]
    if existing_std_cols:
        # Z-score each std, then sum -> overall instability
        for col in existing_std_cols:
            col_mean = df[col].mean()
            col_std_val = df[col].std()
            if col_std_val > 0:
                df[f'{col}_z'] = (df[col] - col_mean) / col_std_val
            else:
                df[f'{col}_z'] = 0
        z_cols = [f'{c}_z' for c in existing_std_cols]
        df['vital_instability_score'] = df[z_cols].sum(axis=1)
        df = df.drop(columns=z_cols)  # Drop intermediate z-score columns
        print(f"  vital_instability_score: mean={df['vital_instability_score'].mean():.2f}")

    # 12. Deterioration velocity (sum of negative slopes = worsening trends)
    slope_cols = ['spo2_slope', 'dbp_slope']  # Negative = deteriorating
    pos_slope_cols = ['heart_rate_slope', 'resp_rate_slope']  # Positive = deteriorating
    deterioration = 0
    for col in slope_cols:
        if col in df.columns:
            deterioration = deterioration + df[col].clip(upper=0).abs()  # Lower = worse -> abs of negative
    for col in pos_slope_cols:
        if col in df.columns:
            deterioration = deterioration + df[col].clip(lower=0)  # Higher = worse -> positive values
    df['deterioration_velocity'] = deterioration
    print(f"  deterioration_velocity: mean={df['deterioration_velocity'].mean():.3f}")

    return df


def main():
    print("=" * 60)
    print("PHASE 0: CLEAN & ENGINEER FEATURES")
    print("=" * 60)

    # Load
    print(f"\nLoading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    print(f"  Shape: {df.shape}")
    print(f"  Patients: {len(df)}")

    # Pre-cleaning stats
    print("\n--- Pre-Cleaning Stats ---")
    print(f"  vital_blood_glucose max: {df['vital_blood_glucose'].max()}")
    print(f"  vital_spo2 max: {df['vital_spo2'].max()}")
    print(f"  gender dtype: {df['gender'].dtype}")

    # Step 1: Clamp outliers
    df = clamp_outliers(df)

    # Step 2: Encode categoricals
    df = encode_categoricals(df)

    # Step 3: Remove redundant
    df = remove_redundant(df)

    # Step 4: Engineer features
    df = engineer_features(df)

    # Post-cleaning validation
    print("\n--- Post-Cleaning Validation ---")
    print(f"  Shape: {df.shape}")
    print(f"  vital_blood_glucose range: [{df['vital_blood_glucose'].min()}, {df['vital_blood_glucose'].max()}]")
    print(f"  vital_spo2 range: [{df['vital_spo2'].min()}, {df['vital_spo2'].max()}]")
    print(f"  gender values: {df['gender'].unique()}")
    print(f"  Null counts: {df.isnull().sum().sum()}")

    # List all features
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                    and c not in ['subject_id', 'hadm_id', 'stay_id']]
    print(f"\n  Total numeric features: {len(numeric_cols)}")
    print(f"  New engineered features: map, pulse_pressure, shock_index, map_trend,")
    print(f"    renal_composite, rate_pressure_product, age_ckd_interaction,")
    print(f"    egfr_stage, is_anemic, polypharmacy_count, vital_instability_score,")
    print(f"    deterioration_velocity")

    # Save
    print(f"\nSaving to {OUTPUT_FILE}...")
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\n{'=' * 60}")
    print("PHASE 0 COMPLETE")
    print(f"  Input:  {INPUT_FILE}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
