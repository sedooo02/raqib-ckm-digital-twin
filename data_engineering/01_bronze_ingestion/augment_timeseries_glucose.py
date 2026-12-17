"""
Augment Time-Series with Glucose Data from MIMIC-IV
====================================================
Extracts hourly glucose readings from BigQuery (chartevents) for the same
10K patient cohort and merges them into the existing time-series CSV.

Glucose itemids in MIMIC-IV ICU chartevents:
  220621 - Glucose (fingerstick / blood gas)
  225664 - Glucose whole blood
  226537 - Glucose (serum)
"""

import pandas as pd
import numpy as np
from google.cloud import bigquery
import os

# Configuration
BASE_DIR = r'e:\sedo\Graduction project\Digital Twin'
TS_INPUT = os.path.join(BASE_DIR, 'mimic_timeseries_v1_clean.csv')
TS_OUTPUT = os.path.join(BASE_DIR, 'mimic_timeseries_v3_with_glucose.csv')
PROJECT_ID = 'graduation-project-476214'

# Glucose item IDs in MIMIC-IV chartevents
GLUCOSE_ITEMS = [220621, 225664, 226537]

# Valid physiological range for glucose (mg/dL)
GLUCOSE_MIN = 20
GLUCOSE_MAX = 600


def fetch_outtimes(client, stay_ids):
    """Fetch ICU discharge times for the 48h window calculation."""
    print("  Fetching outtimes...", flush=True)
    outtime_map = {}
    chunk_size = 2000
    for i in range(0, len(stay_ids), chunk_size):
        chunk = stay_ids[i:i + chunk_size]
        ids_str = ",".join(map(str, chunk))
        query = f"""
            SELECT stay_id, outtime
            FROM `physionet-data.mimiciv_3_1_icu.icustays`
            WHERE stay_id IN ({ids_str})
        """
        for row in client.query(query).result():
            outtime_map[row.stay_id] = row.outtime
    print(f"  Mapped {len(outtime_map)} outtimes.", flush=True)
    return outtime_map


def fetch_glucose_events(client, stay_ids):
    """Fetch raw glucose events from chartevents."""
    print("  Fetching glucose events...", flush=True)
    items_str = ",".join(map(str, GLUCOSE_ITEMS))
    chunk_size = 500
    all_chunks = [stay_ids[i:i + chunk_size] for i in range(0, len(stay_ids), chunk_size)]

    dfs = []
    for i, chunk in enumerate(all_chunks):
        ids_str = ",".join(map(str, chunk))
        query = f"""
            SELECT stay_id, charttime, valuenum
            FROM `physionet-data.mimiciv_3_1_icu.chartevents`
            WHERE stay_id IN ({ids_str})
            AND itemid IN ({items_str})
            AND valuenum IS NOT NULL
        """
        try:
            df_chunk = client.query(query).to_dataframe()
            if not df_chunk.empty:
                dfs.append(df_chunk)
            print(f"  Chunk {i+1}/{len(all_chunks)}: {len(df_chunk)} rows", flush=True)
        except Exception as e:
            print(f"  Error in chunk {i+1}: {e}", flush=True)

    if not dfs:
        print("  WARNING: No glucose events fetched!", flush=True)
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    print(f"  Total glucose events: {len(df)}", flush=True)
    return df


def process_glucose_to_hourly(df_events, outtime_map, stay_ids):
    """Convert raw glucose events to 48-hour hourly grid."""
    print("  Processing glucose to hourly grid...", flush=True)

    # Map outtimes and filter to 48h window
    df_events['outtime'] = df_events['stay_id'].map(outtime_map)
    df_events['charttime'] = pd.to_datetime(df_events['charttime'])
    df_events['outtime'] = pd.to_datetime(df_events['outtime'])
    df_events['start_window'] = df_events['outtime'] - pd.Timedelta(hours=48)

    mask = (df_events['charttime'] >= df_events['start_window']) & \
           (df_events['charttime'] <= df_events['outtime'])
    df_filtered = df_events[mask].copy()
    print(f"  Events in 48h window: {len(df_filtered)}", flush=True)

    if df_filtered.empty:
        return pd.DataFrame()

    # Calculate hourly bucket (seq_num 1-48, same logic as generate_timeseries_v1_fast.py)
    df_filtered['hours_from_out'] = (
        df_filtered['charttime'] - df_filtered['outtime']
    ).dt.total_seconds() / 3600
    df_filtered['seq_num'] = np.floor(df_filtered['hours_from_out'] + 48).astype(int) + 1
    df_filtered = df_filtered[(df_filtered['seq_num'] >= 1) & (df_filtered['seq_num'] <= 48)]

    # Apply physiological range filter
    invalid = ((df_filtered['valuenum'] < GLUCOSE_MIN) | (df_filtered['valuenum'] > GLUCOSE_MAX)).sum()
    if invalid > 0:
        print(f"  Removing {invalid} out-of-range glucose values", flush=True)
        df_filtered = df_filtered[
            (df_filtered['valuenum'] >= GLUCOSE_MIN) & (df_filtered['valuenum'] <= GLUCOSE_MAX)
        ]

    # Pivot: average if multiple readings in same hour
    pivot = df_filtered.pivot_table(
        index=['stay_id', 'seq_num'],
        values='valuenum',
        aggfunc='mean'
    ).rename(columns={'valuenum': 'glucose'})

    # Reindex to full grid (all stays × all 48 hours)
    all_stays = stay_ids
    all_seq = range(1, 49)
    full_idx = pd.MultiIndex.from_product([all_stays, all_seq], names=['stay_id', 'seq_num'])
    df_full = pivot.reindex(full_idx)

    # Forward-fill within each patient, then backward-fill
    df_full = df_full.groupby(level=0).ffill()
    df_full = df_full.groupby(level=0).bfill()

    df_full = df_full.reset_index()

    # Stats
    has_glucose = df_full['glucose'].notna().sum()
    total = len(df_full)
    patients_with_data = df_full[df_full['glucose'].notna()].stay_id.nunique()
    print(f"  Glucose coverage: {has_glucose}/{total} timesteps ({has_glucose/total*100:.1f}%)", flush=True)
    print(f"  Patients with glucose data: {patients_with_data}/{len(all_stays)}", flush=True)

    return df_full


def main():
    print("=" * 60)
    print("AUGMENTING TIME-SERIES WITH GLUCOSE DATA")
    print("=" * 60)

    # 1. Load existing time-series to get stay_ids
    print("\n1. Loading existing time-series...", flush=True)
    df_ts = pd.read_csv(TS_INPUT)
    stay_ids = sorted(df_ts['stay_id'].unique().tolist())
    print(f"   Patients: {len(stay_ids)}", flush=True)
    print(f"   Existing columns: {list(df_ts.columns)}", flush=True)

    # 2. Connect to BigQuery
    print("\n2. Connecting to BigQuery...", flush=True)
    client = bigquery.Client(project=PROJECT_ID)

    # 3. Fetch outtimes
    print("\n3. Fetching ICU outtimes...", flush=True)
    outtime_map = fetch_outtimes(client, stay_ids)

    # 4. Fetch glucose events
    print("\n4. Fetching glucose from chartevents...", flush=True)
    df_glucose_raw = fetch_glucose_events(client, stay_ids)

    if df_glucose_raw.empty:
        print("ERROR: No glucose data found. Exiting.", flush=True)
        return

    # 5. Process to hourly grid
    print("\n5. Processing to hourly grid...", flush=True)
    df_glucose = process_glucose_to_hourly(df_glucose_raw, outtime_map, stay_ids)

    if df_glucose.empty:
        print("ERROR: No glucose after processing. Exiting.", flush=True)
        return

    # 6. Merge with existing time-series
    print("\n6. Merging with existing time-series...", flush=True)
    df_merged = pd.merge(
        df_ts,
        df_glucose[['stay_id', 'seq_num', 'glucose']],
        on=['stay_id', 'seq_num'],
        how='left'
    )

    # Fill remaining NaNs with global median
    remaining_nan = df_merged['glucose'].isna().sum()
    if remaining_nan > 0:
        median_glucose = df_merged['glucose'].median()
        print(f"  Filling {remaining_nan} remaining NaN glucose values with median ({median_glucose:.1f})", flush=True)
        df_merged['glucose'] = df_merged['glucose'].fillna(median_glucose)

    # 7. Save
    print(f"\n7. Saving to {TS_OUTPUT}...", flush=True)
    df_merged.to_csv(TS_OUTPUT, index=False)

    # Final summary
    print("\n" + "=" * 60)
    print("GLUCOSE AUGMENTATION COMPLETE")
    print("=" * 60)
    print(f"Output file: {TS_OUTPUT}")
    print(f"Final shape: {df_merged.shape}")
    print(f"Columns: {list(df_merged.columns)}")
    print(f"Glucose stats:")
    print(df_merged['glucose'].describe().to_string())


if __name__ == "__main__":
    main()
