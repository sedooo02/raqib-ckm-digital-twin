import pandas as pd
from google.cloud import bigquery
import os
import sys

# Configuration
V6_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_10k_dataset_v6.csv'
OUTPUT_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_timeseries_v1.csv'
PROJECT_ID = 'graduation-project-476214'

def generate_via_sql():
    print("1. Loading V6 Cohort...", flush=True)
    if not os.path.exists(V6_FILE):
        print(f"Error: {V6_FILE} not found.", flush=True)
        return

    df_static = pd.read_csv(V6_FILE)
    stay_ids = df_static['stay_id'].unique().tolist()
    print(f"   Loaded {len(stay_ids)} patients.", flush=True)
    
    ids_str = ",".join(map(str, stay_ids))
    
    print("2. Executing BigQuery Pivot & Fill...", flush=True)
    
    # COMPLEX QUERY: Grid Generation -> Sparse Join -> Pivot -> Forward Fill
    query = f"""
    WITH Cohort AS (
        SELECT stay_id, outtime 
        FROM `physionet-data.mimiciv_3_1_icu.icustays`
        WHERE stay_id IN ({ids_str})
    ),
    -- Generate 48 hourly slots per patient (1 to 48)
    Grid AS (
        SELECT 
            c.stay_id,
            c.outtime,
            h as seq_num,
            DATETIME_SUB(c.outtime, INTERVAL (49 - h) HOUR) as start_hour,
            DATETIME_SUB(c.outtime, INTERVAL (48 - h) HOUR) as end_hour
        FROM Cohort c
        CROSS JOIN UNNEST(GENERATE_ARRAY(1, 48)) as h
    ),
    -- Fetch Raw Events within the 48h window
    RawEvents AS (
        SELECT 
            ce.stay_id,
            ce.charttime,
            ce.itemid,
            ce.valuenum
        FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
        WHERE ce.stay_id IN ({ids_str})
        AND ce.itemid IN (
            220045, -- HR
            220179, 220050, -- SBP (NIBP, Arterial)
            220181, 220051, -- DBP (NIBP, Arterial)
            220277, -- SpO2
            223762, 223761, -- Temp F, C
            220210, -- RR
            224639, 226512 -- Weight
        )
    ),
    -- Map and Normalize
    MappedEvents AS (
        SELECT 
            stay_id, charttime, valuenum,
            CASE 
                WHEN itemid = 220045 THEN 'heart_rate'
                WHEN itemid IN (220179, 220050) THEN 'sbp'
                WHEN itemid IN (220181, 220051) THEN 'dbp'
                WHEN itemid = 220277 THEN 'spo2'
                WHEN itemid IN (220210) THEN 'resp_rate'
                WHEN itemid IN (224639, 226512) THEN 'weight'
                WHEN itemid IN (223762, 223761) THEN 'temp_c'
            END as variable,
            CASE 
                -- Temperature Fix
                WHEN itemid IN (223762, 223761) AND valuenum > 50 THEN (valuenum - 32) * 5/9
                WHEN itemid = 223762 AND valuenum <= 50 THEN (valuenum - 32) * 5/9 
                ELSE valuenum 
            END as val_norm
        FROM RawEvents
    ),
    -- Aggregate to Hourly Grid
    HourlyAgg AS (
        SELECT 
            g.stay_id,
            g.seq_num,
            AVG(CASE WHEN variable = 'heart_rate' THEN val_norm END) as hr,
            AVG(CASE WHEN variable = 'sbp' THEN val_norm END) as sbp,
            AVG(CASE WHEN variable = 'dbp' THEN val_norm END) as dbp,
            AVG(CASE WHEN variable = 'spo2' THEN val_norm END) as spo2,
            AVG(CASE WHEN variable = 'resp_rate' THEN val_norm END) as resp,
            AVG(CASE WHEN variable = 'temp_c' THEN val_norm END) as temp,
            AVG(CASE WHEN variable = 'weight' THEN val_norm END) as weight
        FROM Grid g
        LEFT JOIN MappedEvents e
            ON g.stay_id = e.stay_id 
            AND e.charttime >= g.start_hour 
            AND e.charttime < g.end_hour
        GROUP BY g.stay_id, g.seq_num
    ),
    -- Forward Fill (Last Value Ignore Nulls)
    Filled AS (
        SELECT
            stay_id, 
            seq_num,
            LAST_VALUE(hr IGNORE NULLS) OVER (PARTITION BY stay_id ORDER BY seq_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as heart_rate,
            LAST_VALUE(sbp IGNORE NULLS) OVER (PARTITION BY stay_id ORDER BY seq_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as sbp,
            LAST_VALUE(dbp IGNORE NULLS) OVER (PARTITION BY stay_id ORDER BY seq_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as dbp,
            LAST_VALUE(spo2 IGNORE NULLS) OVER (PARTITION BY stay_id ORDER BY seq_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as spo2,
            LAST_VALUE(resp IGNORE NULLS) OVER (PARTITION BY stay_id ORDER BY seq_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as resp_rate,
            LAST_VALUE(temp IGNORE NULLS) OVER (PARTITION BY stay_id ORDER BY seq_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as temp_c,
            LAST_VALUE(weight IGNORE NULLS) OVER (PARTITION BY stay_id ORDER BY seq_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as weight_dynamic
        FROM HourlyAgg
    )
    SELECT * FROM Filled ORDER BY stay_id, seq_num
    """
    
    client = bigquery.Client(project=PROJECT_ID)
    
    try:
        job = client.query(query)
        df_ts = job.result().to_dataframe()
        print(f"   Downloaded {len(df_ts)} rows of time series data.", flush=True)
        
        print("3. Merging with Static V6 Data (Cleaning redundant vitals)...", flush=True)
        
        # Remove 'vital_' columns from static before merging to avoid duplication/confusion
        cols_to_drop = [c for c in df_static.columns if c.startswith('vital_')]
        if cols_to_drop:
            print(f"   Dropping redundant static vitals: {cols_to_drop}", flush=True)
            df_static = df_static.drop(columns=cols_to_drop)

        # Merge
        result = pd.merge(df_ts, df_static, on='stay_id', how='left')
        
        # 4. Handle Weight Logic (Look Backfill First, then Static Fallback)
        print("4. Applying Backfill for accurate Weight precision...", flush=True)
        
        # Rename for clarity
        if 'weight_dynamic' in result.columns:
            result.rename(columns={'weight_dynamic': 'weight'}, inplace=True)

        if 'weight' in result.columns:
            # FIX: Use bfill() to propagate the "Measured" weight (112kg) BACKWARDS to the start
            # This logic assumes the later measurement is the 'correct' one for the whole stay foundation
            # unless there's an earlier measurement.
            result['weight'] = result.groupby('stay_id')['weight'].bfill()
            
            # Then fill any remaining NaNs (if no dynamic weight ever existed) with V6 static
            if 'patient_weight_kg' in result.columns:
                 result['weight'] = result['weight'].fillna(result['patient_weight_kg'])
            
        print(f"5. Saving to {OUTPUT_FILE}...", flush=True)
        result.to_csv(OUTPUT_FILE, index=False)
        print("Done Successfully!", flush=True)
        
    except Exception as e:
        print(f"Query Failed: {e}", flush=True)

if __name__ == "__main__":
    generate_via_sql()
