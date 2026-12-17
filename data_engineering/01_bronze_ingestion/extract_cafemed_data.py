"""
Download Pre-Processed CafeMed Data from BigQuery
===================================================
All heavy processing already done in BigQuery.
This script ONLY downloads the pre-built tables.

Usage (Colab):
  !pip install google-cloud-bigquery pandas -q
  from google.colab import auth; auth.authenticate_user()
  !python extract_cafemed_data.py
"""

import pandas as pd
import numpy as np
import json
import os
import pickle

from google.cloud import bigquery

PROJECT_ID = 'graduation-project-476214'
DATASET = 'project_dataset'
OUTPUT_DIR = './cafemed_data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("DOWNLOAD CAFEMED DATASET (CKM-ONLY MEDS)")
print("=" * 60)

client = bigquery.Client(project=PROJECT_ID)


def query(sql, desc=""):
    print(f"  {desc}...", end=" ", flush=True)
    df = client.query(sql).to_dataframe()
    print(f"done - {len(df):,} rows")
    return df


# --- 1. Download pre-built vocabularies ---
print("\n--- Step 1: Download Vocabularies (pre-built in BigQuery) ---")
med_df = query(f"SELECT * FROM `{PROJECT_ID}.{DATASET}.cafemed_med_vocab` ORDER BY med_idx", "Medication vocab (61 CKM drugs)")
diag_df = query(f"SELECT * FROM `{PROJECT_ID}.{DATASET}.cafemed_diag_vocab` ORDER BY diag_idx", "Diagnosis vocab")
proc_df = query(f"SELECT * FROM `{PROJECT_ID}.{DATASET}.cafemed_proc_vocab` ORDER BY proc_idx", "Procedure vocab")

med_vocab = {k: int(v) for k, v in zip(med_df['drug'], med_df['med_idx'])}
diag_vocab = {k: int(v) for k, v in zip(diag_df['code'], diag_df['diag_idx'])}
proc_vocab = {k: int(v) for k, v in zip(proc_df['code'], proc_df['proc_idx'])}

print(f"  Medications: {len(med_vocab)}, Diagnoses: {len(diag_vocab)}, Procedures: {len(proc_vocab)}")
print(f"\n  CKM Medications:")
for _, row in med_df.sort_values('pct', ascending=False).head(15).iterrows():
    print(f"    {row['drug']:45s} {row['pct']:.1f}%")


# --- 2. Download pre-built patient sequences ---
print("\n--- Step 2: Download Patient Sequences (pre-built in BigQuery) ---")
patients_df = query(
    f"SELECT * FROM `{PROJECT_ID}.{DATASET}.cafemed_patient_sequences` ORDER BY subject_id",
    "Patient sequences"
)

# Parse the compact format into CafeMed lists
print("  Parsing visit sequences...", end=" ", flush=True)
patient_records = []
for _, row in patients_df.iterrows():
    visits_str = row['visits']
    visit_list = []
    for visit_str in visits_str.split('||'):
        parts = visit_str.split(';')
        diags = [int(x) for x in parts[0].split(',') if x]
        procs = [int(x) for x in parts[1].split(',') if x] if len(parts) > 1 and parts[1] else []
        meds = [int(x) for x in parts[2].split(',') if x] if len(parts) > 2 and parts[2] else []
        if len(meds) > 0:
            visit_list.append([diags, procs, meds])
    if len(visit_list) >= 2:
        patient_records.append(visit_list)

print(f"done - {len(patient_records):,} patients")


# --- 3. Split train/val/test (4:1:1) ---
print("\n--- Step 3: Split Dataset (4:1:1) ---")
np.random.seed(42)
np.random.shuffle(patient_records)

n = len(patient_records)
n_train = int(n * 4 / 6)
n_val = int(n * 1 / 6)
train_data = patient_records[:n_train]
val_data = patient_records[n_train:n_train + n_val]
test_data = patient_records[n_train + n_val:]
print(f"  Train: {len(train_data):,} | Val: {len(val_data):,} | Test: {len(test_data):,}")


# --- 4. Save ---
print("\n--- Step 4: Save Dataset ---")

dataset = {
    'patient_records': patient_records,
    'train_data': train_data,
    'val_data': val_data,
    'test_data': test_data,
    'diag_vocab': diag_vocab,
    'proc_vocab': proc_vocab,
    'med_vocab': med_vocab,
    'diag_vocab_size': len(diag_vocab),
    'proc_vocab_size': len(proc_vocab),
    'med_vocab_size': len(med_vocab),
}

with open(os.path.join(OUTPUT_DIR, 'cafemed_dataset.pkl'), 'wb') as f:
    pickle.dump(dataset, f)

with open(os.path.join(OUTPUT_DIR, 'vocabs.json'), 'w') as f:
    json.dump({'diag_vocab': diag_vocab, 'proc_vocab': proc_vocab, 'med_vocab': med_vocab}, f, indent=2)

with open(os.path.join(OUTPUT_DIR, 'med_index_to_name.json'), 'w') as f:
    json.dump({str(v): k for k, v in med_vocab.items()}, f, indent=2)

# Stats
total_visits = sum(len(p) for p in patient_records)
avg_d = np.mean([len(v[0]) for p in patient_records for v in p])
avg_p = np.mean([len(v[1]) for p in patient_records for v in p])
avg_m = np.mean([len(v[2]) for p in patient_records for v in p])

summary = {
    'num_patients': len(patient_records),
    'total_visits': total_visits,
    'train': len(train_data), 'val': len(val_data), 'test': len(test_data),
    'diag_vocab_size': len(diag_vocab),
    'proc_vocab_size': len(proc_vocab),
    'med_vocab_size': len(med_vocab),
    'avg_visits': round(total_visits / len(patient_records), 2),
    'avg_diag_per_visit': round(avg_d, 2),
    'avg_proc_per_visit': round(avg_p, 2),
    'avg_med_per_visit': round(avg_m, 2),
}
with open(os.path.join(OUTPUT_DIR, 'dataset_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n{'=' * 60}")
print("CAFEMED DATASET READY (CKM-ONLY MEDICATIONS)")
print(f"{'=' * 60}")
for k, v in summary.items():
    print(f"  {k:25s}: {v}")
print(f"  Output: {OUTPUT_DIR}")
print(f"{'=' * 60}")
