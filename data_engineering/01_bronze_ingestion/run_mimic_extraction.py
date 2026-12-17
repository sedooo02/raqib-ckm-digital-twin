from google.cloud import bigquery
import os
import pandas as pd
import numpy as np

PROJECT_ID = 'graduation-project-476214'
SQL_FILE = r'e:\sedo\Graduction project\Digital Twin\extract_mimic_10k.sql'
OUTPUT_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_10k_dataset_v6.csv'

def run_extraction():
    client = bigquery.Client(project=PROJECT_ID)
    
    if not os.path.exists(SQL_FILE):
        print(f"Error: SQL file not found at {SQL_FILE}")
        return

    with open(SQL_FILE, 'r') as f:
        query = f.read()

    print("Executing Extraction V6 (Weight Added)...")
    try:
        query_job = client.query(query)
        result = query_job.result()
        df = result.to_dataframe()
        
        print("\n--- Analytics Report (V6) ---")
        
        # 1. Weight Analysis
        print("\n[Weight Measurement Analysis]")
        weight_present = df['patient_weight_kg'].notnull().sum()
        print(f"Weight Present: {weight_present} ({weight_present/len(df)*100:.1f}%)")
        
        if 'weight_count' in df.columns:
            w_mean = df['weight_count'].mean()
            w_median = df['weight_count'].median()
            w_max = df['weight_count'].max()
            print(f"Measurements Frequency - Mean: {w_mean:.2f}, Median: {w_median}, Max: {w_max}")
        
        # 2. Vital Cleaning Check
        print("\n[Vital Signs Cleaning Check]")
        min_hr = df['vital_heart_rate'].min()
        min_sbp = df['vital_sbp'].min()
        print(f"Min Heart Rate: {min_hr} (Expect >= 20)")
        print(f"Min SBP: {min_sbp} (Expect > 0)")
        
        # 3. Temp/SpO2 Check
        max_temp = df['vital_temperature_c'].max()
        spo2_missing = df['vital_spo2'].isnull().sum()
        print(f"Max Temp: {max_temp:.1f}C")
        print(f"Missing SpO2: {spo2_missing}")

        # CLEANUP
        # Drop metadata columns (including weight_count as requested for CSV)
        cols_to_drop = ['hr_count', 'sbp_count', 'rr_count', 'stay_duration_hours', 
                        'hr_density', 'sbp_density', 'rr_density', 'avg_density',
                        'weight_count']
        df_clean = df.drop(columns=cols_to_drop, errors='ignore')
        
        print(f"\nSaving clean dataset to {OUTPUT_FILE}...")
        df_clean.to_csv(OUTPUT_FILE, index=False)
        print("Done!")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    run_extraction()
