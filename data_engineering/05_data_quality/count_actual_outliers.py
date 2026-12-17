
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
}

def count_outliers():
    print("Loading mimic_timeseries_v1.csv...")
    try:
        # Read only necessary columns to speed up
        df = pd.read_csv(r'e:\sedo\Graduction project\Digital Twin\mimic_timeseries_v1.csv')
    except FileNotFoundError:
        print("File not found.")
        return

    vitals = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'weight']
    
    total_outliers = 0
    print("\nChecking outliers:")
    
    for col in vitals:
        if col in df.columns and col in VALID_RANGES:
            min_v, max_v = VALID_RANGES[col]
            # Count values strictly outside range (and not NaN)
            mask = (df[col] < min_v) | (df[col] > max_v)
            count = mask.sum()
            total_outliers += count
            print(f"  {col}: {count} outliers (Limit: {min_v}-{max_v})")
            
    print(f"\nTotal Outliers found: {total_outliers}")

if __name__ == "__main__":
    count_outliers()
