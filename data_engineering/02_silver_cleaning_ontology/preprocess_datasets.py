"""
Complete Data Preprocessing with Physiological Range Validation
"""

import pandas as pd
import numpy as np

# Physiological Valid Ranges (Clinical Standards)
VALID_RANGES = {
    'heart_rate': (20, 250),      # bpm
    'sbp': (40, 300),             # mmHg
    'dbp': (20, 200),             # mmHg
    'spo2': (50, 100),            # percentage
    'resp_rate': (4, 60),         # breaths/min
    'temp_c': (32, 42),           # Celsius
    'weight': (20, 300),          # kg
    'vital_heart_rate': (20, 250),
    'vital_sbp': (40, 300),
    'vital_dbp': (20, 200),
    'vital_temperature_c': (32, 42),
    'patient_weight_kg': (20, 300),
}

def apply_range_filter(df, col, min_val, max_val):
    """Replace out-of-range values with median"""
    if col not in df.columns:
        return df
    before_invalid = ((df[col] < min_val) | (df[col] > max_val)).sum()
    valid_median = df[(df[col] >= min_val) & (df[col] <= max_val)][col].median()
    df.loc[(df[col] < min_val) | (df[col] > max_val), col] = valid_median
    after_invalid = ((df[col] < min_val) | (df[col] > max_val)).sum()
    if before_invalid > 0:
        print(f"  {col}: {before_invalid} out-of-range -> replaced with median {valid_median:.1f}")
    return df

def preprocess_v6():
    print("=" * 50)
    print("STATIC DATASET (V6) - COMPLETE PREPROCESSING")
    print("=" * 50)
    
    df = pd.read_csv(r'e:\sedo\Graduction project\Digital Twin\mimic_10k_dataset_v6.csv')
    print(f"Loaded: {df.shape}")
    
    # 1. Drop 100% missing
    df = df.drop(columns=['lab_ldl'], errors='ignore')
    print("\n1. Dropped lab_ldl (100% missing)")
    
    # 2. Apply physiological range filtering
    print("\n2. Applying physiological range validation:")
    for col, (min_v, max_v) in VALID_RANGES.items():
        df = apply_range_filter(df, col, min_v, max_v)
    
    # 3. Groupwise median for high-missing labs
    print("\n3. Groupwise median imputation for high-missing labs:")
    high_missing = ['lab_hdl', 'lab_hba1c', 'lab_albumin']
    for col in high_missing:
        if col in df.columns:
            before = df[col].isnull().sum()
            for grp in ['has_diabetes', 'has_hypertension', 'has_ckd']:
                if grp in df.columns:
                    df[col] = df.groupby(grp)[col].transform(lambda x: x.fillna(x.median()))
            df[col] = df[col].fillna(df[col].median())
            after = df[col].isnull().sum()
            print(f"  {col}: {before} -> {after} missing")
    
    # 4. Global median for remaining
    print("\n4. Global median for remaining features:")
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            before = df[col].isnull().sum()
            df[col] = df[col].fillna(df[col].median())
            print(f"  {col}: {before} -> 0 missing")
    
    # 5. Save
    output_path = r'e:\sedo\Graduction project\Digital Twin\mimic_10k_dataset_v6_clean.csv'
    df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
    print(f"Final shape: {df.shape}")
    print(f"Total missing: {df.isnull().sum().sum()}")
    return df

def preprocess_v1():
    print("\n" + "=" * 50)
    print("TIME-SERIES DATASET (V1) - COMPLETE PREPROCESSING")
    print("=" * 50)
    
    df = pd.read_csv(r'e:\sedo\Graduction project\Digital Twin\mimic_timeseries_v1.csv')
    print(f"Loaded: {df.shape}")
    
    vitals = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'weight']
    
    # 1. Apply physiological range filtering FIRST (convert out-of-range to NaN)
    print("\n1. Marking out-of-range values as NaN:")
    for col in vitals:
        if col in df.columns and col in VALID_RANGES:
            min_v, max_v = VALID_RANGES[col]
            invalid = ((df[col] < min_v) | (df[col] > max_v)).sum()
            df.loc[(df[col] < min_v) | (df[col] > max_v), col] = np.nan
            print(f"  {col}: {invalid} out-of-range values -> NaN")
    
    # 2. Forward-fill within each patient
    print("\n2. Forward-fill imputation:")
    df = df.sort_values(['stay_id', 'seq_num'])
    for col in vitals:
        if col in df.columns:
            before = df[col].isnull().sum()
            df[col] = df.groupby('stay_id')[col].ffill()
            df[col] = df.groupby('stay_id')[col].bfill()
            after = df[col].isnull().sum()
            print(f"  {col}: {before} -> {after} missing")
    
    # 3. Global median for remaining
    print("\n3. Global median for remaining:")
    for col in vitals:
        if col in df.columns and df[col].isnull().any():
            before = df[col].isnull().sum()
            df[col] = df[col].fillna(df[col].median())
            print(f"  {col}: {before} -> 0 missing")
    
    # 4. Save
    output_path = r'e:\sedo\Graduction project\Digital Twin\mimic_timeseries_v1_clean.csv'
    df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
    print(f"Final shape: {df.shape}")
    
    # 5. Final verification
    print("\n=== FINAL VERIFICATION ===")
    for col in vitals:
        if col in df.columns:
            print(f"  {col}: min={df[col].min():.1f}, max={df[col].max():.1f}")
    
    return df

if __name__ == "__main__":
    preprocess_v6()
    preprocess_v1()
    print("\n" + "=" * 50)
    print("COMPLETE PREPROCESSING DONE!")
    print("=" * 50)
