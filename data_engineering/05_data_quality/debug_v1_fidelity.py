import pandas as pd
import numpy as np

V1_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_timeseries_v1.csv'
V6_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_10k_dataset_v6.csv'

def check_fidelity():
    print("Loading datasets...")
    try:
        v1 = pd.read_csv(V1_FILE)
        v6 = pd.read_csv(V6_FILE)
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    print(f"V1 Shape: {v1.shape}")
    print(f"V6 Shape: {v6.shape}")

    # 1. Check Patient Overlap
    v1_ids = set(v1['stay_id'].unique())
    v6_ids = set(v6['stay_id'].unique())
    
    missing_in_v1 = v6_ids - v1_ids
    extra_in_v1 = v1_ids - v6_ids
    
    print(f"\n[Patient Overlap Check]")
    print(f"IDs in V6: {len(v6_ids)}")
    print(f"IDs in V1: {len(v1_ids)}")
    print(f"Missing from V1: {len(missing_in_v1)}")
    print(f"Extra in V1: {len(extra_in_v1)}")
    
    if len(missing_in_v1) > 0:
        print(f"Example Missing IDs: {list(missing_in_v1)[:5]}")

    # 2. Check Variance of Dynamic Columns
    # If standard deviation is 0 for a patient, the value is static.
    print(f"\n[Dynamic Variance Check]")
    dynamic_cols = ['heart_rate', 'sbp', 'spo2', 'temp_c', 'resp_rate']
    
    for col in dynamic_cols:
        if col not in v1.columns:
            print(f"Column {col} missing in V1")
            continue
            
        # Group by stay_id and calculate std dev
        std = v1.groupby('stay_id')[col].std()
        
        # Count 0 std (Static) vs NaN (Missing) vs >0 (Dynamic)
        static_count = (std == 0).sum()
        dynamic_count = (std > 0).sum()
        all_nan_count = v1.groupby('stay_id')[col].count().eq(0).sum() # count() excludes NaNs
        
        print(f"Column: {col}")
        print(f"  - Patients with Static Values (Std=0): {static_count} ({static_count/len(v1_ids)*100:.1f}%)")
        print(f"  - Patients with DYNAMIC Values (Std>0): {dynamic_count} ({dynamic_count/len(v1_ids)*100:.1f}%)")
        print(f"  - Patients with ALL NaNs: {all_nan_count}")

    # 3. Inspect a sample patient
    sample_id = list(v1_ids)[0]
    print(f"\n[Sample Data for Stay ID: {sample_id}]")
    print(v1[v1['stay_id'] == sample_id][['seq_num'] + dynamic_cols].head(10))

if __name__ == "__main__":
    check_fidelity()
