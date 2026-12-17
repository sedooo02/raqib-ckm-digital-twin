
import pandas as pd
import numpy as np
import os

# Paths
BASE_DIR = r'e:\sedo\Graduction project\Digital Twin'
STATIC_INPUT = os.path.join(BASE_DIR, 'mimic_10k_dataset_v6_clean.csv')
TIMESERIES_INPUT = os.path.join(BASE_DIR, 'mimic_timeseries_v1_clean.csv')

STATIC_OUTPUT = os.path.join(BASE_DIR, 'mimic_10k_dataset_v7_featured.csv')
TIMESERIES_OUTPUT = os.path.join(BASE_DIR, 'mimic_timeseries_v2_featured.csv')

def engineer_static_features():
    print("Loading Static Data...")
    df = pd.read_csv(STATIC_INPUT)
    print(f"Original Shape: {df.shape}")

    # 1. Clinical Ratios & Calculated Vitals
    # BUN/Creatinine Ratio (Key for Prerenal vs Intrinsic Kidney Failure)
    if 'lab_bun' in df.columns and 'lab_creatinine' in df.columns:
        df['derived_bun_cr_ratio'] = df['lab_bun'] / df['lab_creatinine'].replace(0, 0.1)
    
    # Pulse Pressure (Indicator of arterial stiffness/cardiac risk)
    if 'vital_sbp' in df.columns and 'vital_dbp' in df.columns:
        df['derived_pulse_pressure'] = df['vital_sbp'] - df['vital_dbp']
        # Mean Arterial Pressure (MAP) approx
        df['derived_map'] = df['vital_dbp'] + (df['derived_pulse_pressure'] / 3)

    # 2. Comorbidity Complexity Index
    # Counting how many of the "Big 3" they have
    conditions = ['has_diabetes', 'has_hypertension', 'has_ckd']
    existing_conditions = [c for c in conditions if c in df.columns]
    if existing_conditions:
        df['derived_comorbidity_score'] = df[existing_conditions].sum(axis=1)

    # 3. Interaction Features (e.g., Diabetes + Age)
    # Age factor for diabetes risk
    if 'age' in df.columns and 'has_diabetes' in df.columns:
        df['interact_age_diabetes'] = df['age'] * df['has_diabetes']

    print(f"Engineered Shape: {df.shape}")
    df.to_csv(STATIC_OUTPUT, index=False)
    print(f"Saved Static Features to: {STATIC_OUTPUT}")
    return df.columns.tolist()

def engineer_timeseries_features():
    print("\nLoading Time-Series Data...")
    df = pd.read_csv(TIMESERIES_INPUT)
    print(f"Original Shape: {df.shape}")

    # Sort is critical for rolling windows
    df = df.sort_values(['stay_id', 'seq_num'])

    # Key Vitals to process
    vitals = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate']
    present_vitals = [v for v in vitals if v in df.columns]

    # 1. Rolling Window Statistics (Contextual History)
    # Window = 4 steps (approx 4 hours if 1 step = 1 hour, or just recent history)
    for col in present_vitals:
        # Mean (General Trend)
        df[f'{col}_roll_mean_4'] = df.groupby('stay_id')[col].transform(lambda x: x.rolling(window=4, min_periods=1).mean())
        # Max (Peak detection - e.g., Hypertensive Crisis)
        df[f'{col}_roll_max_4'] = df.groupby('stay_id')[col].transform(lambda x: x.rolling(window=4, min_periods=1).max())
        # Std (Variability - High variability often usually implies instability)
        df[f'{col}_roll_std_4'] = df.groupby('stay_id')[col].transform(lambda x: x.rolling(window=4, min_periods=1).std().fillna(0))

    # 2. Velocity/Delta Features (Rate of Change)
    # "Is it rising fast?"
    for col in present_vitals:
        df[f'{col}_delta'] = df.groupby('stay_id')[col].diff().fillna(0)

    # 3. Lag Features (Immediate History)
    # "What was it 1 step ago?"
    for col in present_vitals:
        df[f'{col}_lag_1'] = df.groupby('stay_id')[col].shift(1).fillna(method='bfill')

    print(f"Engineered Shape: {df.shape}")
    df.to_csv(TIMESERIES_OUTPUT, index=False)
    print(f"Saved Time-Series Features to: {TIMESERIES_OUTPUT}")

if __name__ == "__main__":
    print("STARTING FEATURE ENGINEERING...")
    engineer_static_features()
    engineer_timeseries_features()
    print("DONE.")
