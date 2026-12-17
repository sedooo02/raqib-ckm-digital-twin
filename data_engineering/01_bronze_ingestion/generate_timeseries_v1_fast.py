import pandas as pd
from google.cloud import bigquery
import numpy as np
import os
import sys

# Configuration
V6_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_10k_dataset_v6.csv'
OUTPUT_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_timeseries_v1.csv'
PROJECT_ID = 'graduation-project-476214'

def generate_v1():
    print("1. Loading V6 Cohort...", flush=True)
    if not os.path.exists(V6_FILE):
        print(f"Error: {V6_FILE} not found.", flush=True)
        return

    df_static = pd.read_csv(V6_FILE)
    stay_ids = df_static['stay_id'].unique().tolist()
    print(f"   Loaded {len(stay_ids)} patients.", flush=True)

    client = bigquery.Client(project=PROJECT_ID)

    # 2. Fetch Accurate Outtimes
    print("2. Fetching Outtimes...", flush=True)
    outtime_map = {}
    
    # Chunking IDs for Outtime Query
    chunk_size_out = 2000
    for i in range(0, len(stay_ids), chunk_size_out):
        chunk = stay_ids[i:i + chunk_size_out]
        ids_str = ",".join(map(str, chunk))
        query = f"""
            SELECT stay_id, outtime 
            FROM `physionet-data.mimiciv_3_1_icu.icustays`
            WHERE stay_id IN ({ids_str})
        """
        try:
            # Check for BQ Storage warning by just running it
            job = client.query(query)
            rows = job.result()
            for row in rows:
                outtime_map[row.stay_id] = row.outtime
        except Exception as e:
            print(f"Error fetching outtimes: {e}", flush=True)
            return
            
    print(f"   Mapped {len(outtime_map)} outtimes.", flush=True)

    # 3. Fetch Events (Smaller Chunks for REST API reliability)
    print("3. Fetching Vital Signs (Chunked)...", flush=True)
    
    start_chunk_size = 500 # Rest API is slow, smaller chunks show progress
    all_chunks = [stay_ids[i:i + start_chunk_size] for i in range(0, len(stay_ids), start_chunk_size)]
    
    ts_dfs = []
    total_events = 0
    
    for i, chunk in enumerate(all_chunks):
        ids_str = ",".join(map(str, chunk))
        # Optimized Query: Filter items
        query_ts = f"""
            SELECT stay_id, charttime, itemid, valuenum
            FROM `physionet-data.mimiciv_3_1_icu.chartevents`
            WHERE stay_id IN ({ids_str})
            AND itemid IN (220045, 220179, 220050, 220277, 223762, 223761, 220210, 224639, 226512)
            AND valuenum IS NOT NULL
        """
        try:
            df_chunk = client.query(query_ts).to_dataframe()
            if not df_chunk.empty:
                ts_dfs.append(df_chunk)
                total_events += len(df_chunk)
            print(f"   Fetched chunk {i+1}/{len(all_chunks)} ({len(df_chunk)} rows)", flush=True)
        except Exception as e:
            print(f"   Error in chunk {i+1}: {e}", flush=True)

    if not ts_dfs:
        print("No events fetched!", flush=True)
        return

    df_events = pd.concat(ts_dfs, ignore_index=True)
    print(f"   Total events fetched: {len(df_events)}", flush=True)
    
    # 4. Processing
    print("4. Processing Time Series...", flush=True)
    
    # Map itemids
    item_map = {
        220045: 'heart_rate',
        220179: 'sbp', 220050: 'sbp',
        220277: 'spo2',
        223762: 'temp_c', 223761: 'temp_c', # F converted below
        220210: 'resp_rate',
        224639: 'weight', 226512: 'weight'
    }
    
    # Pre-filter for F->C conversion
    mask_f = df_events['itemid'] == 223762
    df_events.loc[mask_f, 'valuenum'] = (df_events.loc[mask_f, 'valuenum'] - 32) * 5/9
    
    df_events['variable'] = df_events['itemid'].map(item_map)
    
    # Filter Last 48h
    df_events['outtime'] = df_events['stay_id'].map(outtime_map)
    df_events['charttime'] = pd.to_datetime(df_events['charttime'])
    
    # Vectorized time filter
    df_events['outtime'] = pd.to_datetime(df_events['outtime'])
    df_events['start_window'] = df_events['outtime'] - pd.Timedelta(hours=48)
    
    mask_valid = (df_events['charttime'] >= df_events['start_window']) & (df_events['charttime'] <= df_events['outtime'])
    df_filtered = df_events[mask_valid].copy()
    
    print(f"   Events in Last 48h: {len(df_filtered)}", flush=True)
    
    # Pivot and Resample
    # Efficient approach:
    # 1. Round charttime to 'Outtime Relative Hour'
    #    H = floor( (charttime - outtime) / 1h )
    #    H ranges from -48 to -1 (or similar)
    #    Let's map them to Sequence 1..48
    
    df_filtered['hours_from_out'] = (df_filtered['charttime'] - df_filtered['outtime']).dt.total_seconds() / 3600
    # Values will be [-48.0, 0.0]
    # We want buckets: 
    # Hour 1: [-48, -47)
    # ...
    # Hour 48: [-1, 0]
    
    # Ceiling? 
    # If -47.5 -> Hour 1.
    # If -0.5 -> Hour 48.
    # Formula: floor(hours_from_out + 48) + 1 ?
    # -48.0 + 48 = 0 -> +1 = 1
    # -0.1 + 48 = 47.9 -> floor 47 -> +1 = 48
    
    df_filtered['seq_num'] = np.floor(df_filtered['hours_from_out'] + 48).astype(int) + 1
    
    # Clamp to 1-48 (just in case bounds are slightly off)
    df_filtered = df_filtered[(df_filtered['seq_num'] >= 1) & (df_filtered['seq_num'] <= 48)]
    
    # Pivot: Index=[stay_id, seq_num], Col=variable
    pivot = df_filtered.pivot_table(index=['stay_id', 'seq_num'], columns='variable', values='valuenum', aggfunc='mean')
    
    # Reindex to ensure full grid 1..48 for every patient
    # MultiIndex from product
    all_stays = df_filtered['stay_id'].unique()
    all_seq = range(1, 49)
    full_idx = pd.MultiIndex.from_product([all_stays, all_seq], names=['stay_id', 'seq_num'])
    
    df_full = pivot.reindex(full_idx)
    
    # Forward Fill (Groupwise)
    print("   Forward Filling items...", flush=True)
    df_full = df_full.groupby(level=0).ffill()
    
    # Reset index to clean columns
    df_full.reset_index(inplace=True)
    
    # 6. Merge Static
    print("6. Merging Static Data...", flush=True)
    result = pd.merge(df_full, df_static, on='stay_id', how='left')
    
    # Fill missing Weight
    if 'weight' in result.columns and 'patient_weight_kg' in result.columns:
        result['weight'] = result['weight'].fillna(result['patient_weight_kg'])
        
    # Reorder
    ts_cols = ['heart_rate', 'sbp', 'spo2', 'temp_c', 'resp_rate', 'weight']
    final_cols = ['stay_id', 'seq_num'] + ts_cols + [c for c in df_static.columns if c != 'stay_id']
    
    # Filter columns that actually exist
    final_cols = [c for c in final_cols if c in result.columns]
    
    print(f"7. Saving to {OUTPUT_FILE}...", flush=True)
    result[final_cols].to_csv(OUTPUT_FILE, index=False)
    print("Done!", flush=True)

if __name__ == "__main__":
    generate_v1()
