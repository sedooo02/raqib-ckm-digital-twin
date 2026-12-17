import pandas as pd

MAPPED_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_medications_mapped.csv'
TWOSIDES_FILE = r'e:\sedo\Graduction project\Digital Twin\TWOSIDES.csv'

def diagnosis():
    print("1. Loading TWOSIDES Library...", flush=True)
    # Using 'error_bad_lines' or 'on_bad_lines' might be needed if file is huge/messy, but let's try standard
    # Only need unique names/ids
    try:
        ts = pd.read_csv(TWOSIDES_FILE, usecols=['drug_1_rxnorn_id', 'drug_1_concept_name', 'drug_2_rxnorm_id', 'drug_2_concept_name'])
    except ValueError:
        # Fallback if specific columns not found (sometimes headers vary)
        ts = pd.read_csv(TWOSIDES_FILE, nrows=5)
        print("Columns found:", ts.columns.tolist())
        return

    # Collect all unique drugs in TWOSIDES (Names and IDs)
    valid_names = set(ts['drug_1_concept_name'].str.lower().unique()).union(set(ts['drug_2_concept_name'].str.lower().unique()))
    print(f"   TWOSIDES contains {len(valid_names)} Unique Drug Names.")

    print("2. Loading Mapped Medications...", flush=True)
    df = pd.read_csv(MAPPED_FILE)
    # We want to see if our CLEAN NAMES (from mimic) exist in TWOSIDES
    # We generated 'clean_name' in the mapping script, but maybe didn't save it? 
    # Check if 'clean_name' exists, if not recreate it
    if 'clean_name' not in df.columns:
         df['clean_name'] = df['drug'].astype(str).str.lower().str.replace(r"\(.*?\)", "", regex=True).str.replace(" flush", "").str.strip()
    
    our_drugs = set(df['clean_name'].dropna().unique())
    print(f"   We have {len(our_drugs)} Unique Drug Names in our cohort.")

    # Intersection (Fuzzy?)
    # Exact match first
    matches = our_drugs.intersection(valid_names)
    misses = our_drugs - valid_names
    
    print(f"\n======== MATCH ANALYSIS (Name Based) ========")
    print(f"   Total Matches: {len(matches)}")
    print(f"   Total Misses:  {len(misses)}")
    
    print(f"\n--- Top 10 Hits (We have these!) ---")
    print(list(matches)[:10])

    print(f"\n--- Top 10 Misses (TWOSIDES doesn't know them by this name) ---")
    print(list(misses)[:10])
    
    # HINT: If Misses contain simple things like 'Insulin', we check if TWOSIDES has 'Insulin Human' etc.


if __name__ == "__main__":
    diagnosis()
