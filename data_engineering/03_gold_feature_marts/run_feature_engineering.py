
import pandas as pd
import numpy as np

# Configuration
V6_PATH = 'e:/sedo/Graduction project/Digital Twin/mimic_10k_dataset_v6_clean.csv'
V1_PATH = 'e:/sedo/Graduction project/Digital Twin/mimic_timeseries_v1_clean.csv'
OUTPUT_PATH = 'e:/sedo/Graduction project/Digital Twin/mimic_digital_twin_final_matrix.csv'

def calculate_slope_vectorized(pivot_df):
    """
    Calculates linear slope for every row in pivot_df (patients x time) using vectorized operations.
    Assumes columns are ordered time steps 0..47.
    """
    # x is time steps 0 to 47
    x = np.arange(pivot_df.shape[1])
    x_mean = x.mean()
    x_demeaned = x - x_mean
    denominator = (x_demeaned**2).sum()
    
    # y is the values matrix associated with pivot_df
    # We need to handle NaNs if any (though we expect clean data)
    # If clean:
    return pivot_df.dot(x_demeaned) / denominator

def run_feature_engineering():
    print("=== Digital Twin Feature Engineering (Optimized) ===")
    
    # 1. Load Data
    print(f"Loading V6 (Static) from: {V6_PATH}")
    v6 = pd.read_csv(V6_PATH)
    print(f"Loading V1 (Time-Series) from: {V1_PATH}")
    v1 = pd.read_csv(V1_PATH)
    
    # 2. Dynamic Feature Extraction (Trend Features)
    print("\n--- Extracting Trend Features from Time-Series ---")
    print("Calculating Mean, Std, and Slope for vital signs over 48h window...")
    
    # Define vital columns
    vitals = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'weight']
    
    # Ensure correct sorting for pivot
    v1 = v1.sort_values(['stay_id', 'seq_num'])
    
    # Initialize result dataframe with index
    trend_features = pd.DataFrame(index=v1['stay_id'].unique())
    trend_features.index.name = 'stay_id'
    
    for vital in vitals:
        print(f"Processing {vital}...")
        # Pivot to shape (patients, 48)
        pivot = v1.pivot(index='stay_id', columns='seq_num', values=vital)
        
        # 1. Mean
        trend_features[f'{vital}_mean'] = pivot.mean(axis=1)
        
        # 2. Std (Population std or sample? Pandas default is sample (ddof=1))
        trend_features[f'{vital}_std'] = pivot.std(axis=1)
        
        # 3. Slope (Vectorized)
        # Note: If there are NaNs, this dot product might propagate them. 
        # But we claimed V1 is clean. Let's assume clean.
        slope = calculate_slope_vectorized(pivot)
        trend_features[f'{vital}_slope'] = slope

    trend_features = trend_features.reset_index()
    print(f"Designed {len(trend_features.columns) - 1} trend features.")
    
    # 3. Merge with Static Data
    print("\n--- Merging Static and Dynamic Features ---")
    final_df = pd.merge(v6, trend_features, on='stay_id', how='left')
    
    print(f"Original V6 features: {v6.shape[1]}")
    print(f"Final Dataset features: {final_df.shape[1]}")
    
    # 4. Feature Selection Prep (Boruta/SHAP ready)
    # Drop identifying columns that are not features (but keep keys for tracking)
    ids = ['subject_id', 'hadm_id', 'stay_id', 'admittime', 'admission_type', 'admission_location', 'discharge_location']
    
    # Identify feature columns (excluding IDs)
    feature_cols = [c for c in final_df.columns if c not in ids]
    
    print("\nFeature Summary:")
    print(f"Total Features ready for AI: {len(feature_cols)}")
    print("Sample Trend Features:")
    print(final_df[['heart_rate_mean', 'heart_rate_slope', 'sbp_mean', 'sbp_slope']].head())
    
    # 5. Save
    print(f"\nSaving final matrix to: {OUTPUT_PATH}")
    final_df.to_csv(OUTPUT_PATH, index=False)
    print("Feature Engineering Complete.")

if __name__ == "__main__":
    run_feature_engineering()
