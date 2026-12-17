from google.cloud import bigquery
from google.api_core.exceptions import NotFound, Forbidden

PROJECT_ID = 'graduation-project-476214'
TARGET_DATASETS = [
    'physionet-data.mimiciv_hosp',
    'physionet-data.mimiciv_icu',
    'physionet-data.mimiciv_ed',
    'physionet-data.mimic_iv_hosp',
    'physionet-data.mimic_iv_ed',
    'physionet-data.mimiciv_3_1_hosp',
    'physionet-data.mimiciv_3_1_ed'
]

def check_access():
    client = bigquery.Client(project=PROJECT_ID)
    
    print("Checking access to datasets...")
    for dataset in TARGET_DATASETS:
        table_ref = f"{dataset}.patients" if 'ed' not in dataset else f"{dataset}.edstays"
        # For ED, patients table doesn't exist, strictly speaking ED has edstays, diagnosis etc. 
        # But 'patients' is in core/hosp. Let's use a table likely to exist.
        
        try:
            query = f"SELECT 1 FROM `{table_ref}` LIMIT 1"
            client.query(query).result()
            print(f"[SUCCESS] Access verified for: {dataset}")
        except NotFound:
             print(f"[NOT FOUND] Table not found in: {dataset} (Dataset might exist but table name wrong, or dataset doesn't exist)")
        except Forbidden:
             print(f"[DENIED] Access denied: {dataset}")
        except Exception as e:
            print(f"[ERROR] {dataset}: {e}")

if __name__ == "__main__":
    check_access()
