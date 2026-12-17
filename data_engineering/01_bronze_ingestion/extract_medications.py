import pandas as pd
from google.cloud import bigquery
import os

# Configuration
V6_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_10k_dataset_v6.csv'
OUTPUT_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_medications.csv'
PROJECT_ID = 'graduation-project-476214'

def extract_medications():
    print("1. Loading V6 Cohort...", flush=True)
    if not os.path.exists(V6_FILE):
        print(f"Error: {V6_FILE} not found.", flush=True)
        return

    df_static = pd.read_csv(V6_FILE)
    # We need subject_id because prescriptions are linked to subject/hadm, not always stay_id
    subject_ids = df_static['subject_id'].unique().tolist()
    print(f"   Loaded {len(subject_ids)} unique subjects.", flush=True)
    
    # Chunking to avoid "Query too large" error if 10k IDs is too big for IN clause
    chunk_size = 2000
    chunks = [subject_ids[i:i + chunk_size] for i in range(0, len(subject_ids), chunk_size)]
    
    client = bigquery.Client(project=PROJECT_ID)
    all_meds = []

    print(f"2. Querying Prescriptions in {len(chunks)} chunks...", flush=True)

    for i, chunk in enumerate(chunks):
        ids_str = ",".join(map(str, chunk))
        
        query = f"""
        SELECT 
            p.subject_id,
            p.hadm_id,
            p.starttime,
            p.stoptime,
            p.drug,
            p.drug_type,
            p.ndc,
            p.prod_strength,
            p.dose_val_rx,
            p.dose_unit_rx,
            p.route
        FROM `physionet-data.mimiciv_3_1_hosp.prescriptions` p
        WHERE p.subject_id IN ({ids_str})
        ORDER BY p.subject_id, p.starttime
        """
        
        try:
            print(f"   - Chunk {i+1}/{len(chunks)}...", flush=True)
            job = client.query(query)
            chunk_df = job.result().to_dataframe()
            all_meds.append(chunk_df)
        except Exception as e:
            print(f"   Error in Chunk {i+1}: {e}", flush=True)

    if all_meds:
        print("3. Combining and Saving...", flush=True)
        final_df = pd.concat(all_meds, ignore_index=True)
        print(f"   Total Prescription Records: {len(final_df)}")
        
        final_df.to_csv(OUTPUT_FILE, index=False)
        print(f"   Saved to {OUTPUT_FILE}", flush=True)
    else:
        print("   No data extracted.", flush=True)

if __name__ == "__main__":
    extract_medications()
