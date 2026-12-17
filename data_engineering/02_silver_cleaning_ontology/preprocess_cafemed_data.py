import pandas as pd
import numpy as np
import pickle
import os
import re

# Configuration
INPUT_CSV = r'e:\sedo\Graduction project\Digital Twin\cafemed_triplets.csv'
TWOSIDES_FILE = r'e:\sedo\Graduction project\Digital Twin\TWOSIDES.csv'
OUTPUT_DIR = r'e:\sedo\Graduction project\Digital Twin'

def build_rxnorm_mapping(twosides_path):
    print("Building RxNorm Dictionary from TWOSIDES (Chunked)...", flush=True)
    name_to_id = {}
    
    # Helper to clean and add
    def process_chunk(chunk, name_col, id_col):
        # Dropna and duplicates within chunk strictly for these cols
        temp = chunk[[name_col, id_col]].dropna()
        # Iterate efficiently
        for _, row in temp.iterrows():
            name = str(row[name_col]).lower().strip()
            rim = row[id_col]
            name_to_id[name] = rim

    try:
        # Read in chunks of 50k
        chunk_iter = pd.read_csv(twosides_path, usecols=['drug_1_rxnorn_id', 'drug_1_concept_name', 'drug_2_rxnorm_id', 'drug_2_concept_name'], dtype=str, chunksize=50000)
        
        for i, chunk in enumerate(chunk_iter):
            if i % 10 == 0:
                print(f"  Processing chunk {i}...", flush=True)
            process_chunk(chunk, 'drug_1_concept_name', 'drug_1_rxnorn_id')
            process_chunk(chunk, 'drug_2_concept_name', 'drug_2_rxnorm_id')
            
    except Exception as e:
        print(f"Error reading TWOSIDES: {e}")
        return {}, {} 

    # First Word Heuristic Map
    print("Building Prefix Map...", flush=True)
    first_word_map = {}
    word_collision = set()
    
    for name, rim in name_to_id.items():
        parts = name.split()
        if not parts: continue
        first = parts[0]
        if len(first) < 4: continue 
        
        if first in word_collision: continue
        
        if first in first_word_map:
            if first_word_map[first] != rim:
                del first_word_map[first]
                word_collision.add(first)
        else:
            first_word_map[first] = rim
            
    print(f"RxNorm Map Size: {len(name_to_id)}")
    print(f"Prefix Map Size: {len(first_word_map)}")
    return name_to_id, first_word_map

def clean_drug_name(raw_name):
    if pd.isna(raw_name): return ""
    s = str(raw_name).lower()
    s = re.sub(r"\(.*?\)", "", s).strip() # Remove parens
    s = s.replace(" flush", "").replace(" solution", "").replace(" injection", "").strip()
    return s

def map_drug_name(raw_name, name_to_id, first_word_map):
    s = clean_drug_name(raw_name)
    if not s: return None
    
    # 1. Exact Match
    if s in name_to_id: return name_to_id[s]
    
    # 2. Heuristic Fixes (Common in MIMIC)
    if 'sodium chloride' in s or 'ns' == s or 'normal saline' == s: return name_to_id.get('sodium chloride')
    if 'dextrose' in s or 'd5w' in s or 'glucose' in s: return name_to_id.get('glucose')
    if 'insulin' in s: return name_to_id.get('regular insulin, human')
    if 'morphine' in s: return name_to_id.get('morphine')
    if 'senna' in s: return name_to_id.get('standardized senna concentrate')
    if 'heparin' in s: return name_to_id.get('heparin')
    if 'potassium chloride' in s: return name_to_id.get('potassium chloride')
    if 'magnesium sulfate' in s: return name_to_id.get('magnesium sulfate')
    if 'vancomycin' in s: return name_to_id.get('vancomycin')
    if 'bisacodyl' in s: return name_to_id.get('bisacodyl')
    
    # 3. First Word Match
    parts = s.split()
    if parts:
        first = parts[0]
        if first in first_word_map: return first_word_map[first]
        
    return None

def process_data():
    # 1. Load Data
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    
    # 2. Build Mapping
    name_to_id, first_word_map = build_rxnorm_mapping(TWOSIDES_FILE)
    
    # 3. Process Rows
    records = [] # List of [diag_list, proc_list, med_list_mapped]
    
    all_diag = set()
    all_proc = set()
    all_meds = set()
    
    print("Processing patient records...")
    for idx, row in df.iterrows():
        # Diagnoses
        diag_str = str(row['diag_codes']) if not pd.isna(row['diag_codes']) else ""
        diags = [d.strip() for d in diag_str.split(',')] if diag_str else []
        diags = [d for d in diags if d] # Filter empty
        all_diag.update(diags)

        # Procedures
        proc_str = str(row['proc_codes']) if not pd.isna(row['proc_codes']) else ""
        procs = [p.strip() for p in proc_str.split(',')] if proc_str else []
        procs = [p for p in procs if p]
        all_proc.update(procs)
        
        # Medications
        med_str = str(row['med_codes']) if not pd.isna(row['med_codes']) else ""
        med_names = [m.strip() for m in med_str.split('|')] if med_str else []
        med_names = [m for m in med_names if m]
        
        mapped_meds = []
        for m in med_names:
            rx_id = map_drug_name(m, name_to_id, first_word_map)
            if rx_id:
                mapped_meds.append(rx_id)
                all_meds.add(rx_id)
        
        # Only keep if we have data (CafeMed needs input and output)
        if mapped_meds: 
            # Note: We keep even if diags/procs are empty, model handles padding, but usually valid admissions have diags
            records.append({
                'subject_id': row['subject_id'],
                'hadm_id': row['hadm_id'],
                'diagnoses': diags,
                'procedures': procs,
                'medications': list(set(mapped_meds)) # Unique meds per visit for set prediction
            })

    print(f"Processed {len(records)} valid admissions (dropped empty medication visits).")
    
    # 4. Build Vocabularies
    print("Building Vocabularies...")
    # Sort for deterministic index
    sorted_diag = sorted(list(all_diag))
    sorted_proc = sorted(list(all_proc))
    sorted_meds = sorted(list(all_meds))
    
    # index 0 reserved for padding/masking usually, so start at 0 but ensure pad token is handled in collation
    # CafeMed typically uses 0 as vocabulary index.
    
    diag_voc = {code: i for i, code in enumerate(sorted_diag)}
    proc_voc = {code: i for i, code in enumerate(sorted_proc)}
    med_voc = {code: i for i, code in enumerate(sorted_meds)}
    
    print(f"Vocab Sizes -> Diag: {len(diag_voc)}, Proc: {len(proc_voc)}, Meds: {len(med_voc)}")
    
    # 5. Convert Records to Indices
    final_data = [] # List of [ [d_idxs], [p_idxs], [m_idxs] ]
    
    for r in records:
        d_idx = [diag_voc[d] for d in r['diagnoses'] if d in diag_voc]
        p_idx = [proc_voc[p] for p in r['procedures'] if p in proc_voc]
        m_idx = [med_voc[m] for m in r['medications'] if m in med_voc]
        
        if len(m_idx) > 0:
            final_data.append([d_idx, p_idx, m_idx])
            
    # 6. Generate DDI Matrix for this specific Med Vocab
    print("Generating DDI Matrix...")
    num_meds = len(med_voc)
    adj = np.zeros((num_meds, num_meds), dtype=int)
    
    # Reverse map for checking connections: index -> rx_id
    idx_to_rx = {v: k for k, v in med_voc.items()}
    
    # Load DDI pairs again to populate matrix - Chunked
    try:
        chunk_iter_ddi = pd.read_csv(TWOSIDES_FILE, usecols=['drug_1_rxnorn_id', 'drug_2_rxnorm_id'], dtype=str, chunksize=50000)
        
        edges = 0
        processed_chunks = 0
        
        for chunk in chunk_iter_ddi:
            if processed_chunks % 10 == 0:
                 print(f"  Processing DDI chunk {processed_chunks}...", flush=True)
            
            # Filter rows where both drugs are in vocabulary
            # Vectorized check is faster than iterating rows if possible, but map is fast enough
            # To go fast:
            # 1. Filter rows where ID1 is in Voc AND ID2 is in Voc
            # But IDs are strings in CSV and vocab keys.
            
            # Naive iteration on chunk is safer for logic correctness
            temp = chunk.dropna()
            for row in temp.itertuples(index=False):
                r1 = row.drug_1_rxnorn_id
                r2 = row.drug_2_rxnorm_id
                
                if r1 in med_voc and r2 in med_voc:
                    i1 = med_voc[r1]
                    i2 = med_voc[r2]
                    
                    if adj[i1, i2] == 0:
                        adj[i1, i2] = 1
                        adj[i2, i1] = 1
                        edges += 1
            
            processed_chunks += 1
                
        print(f"DDI Matrix populated with {edges} interactions.")
        
    except Exception as e:
        print(f"Warning: Could not build DDI matrix description: {e}")

    # 7. Save Everything
    print("Saving outputs...")
    
    # Save Vocabularies
    pickle.dump(diag_voc, open(os.path.join(OUTPUT_DIR, 'voc_diag.pkl'), 'wb'))
    pickle.dump(proc_voc, open(os.path.join(OUTPUT_DIR, 'voc_proc.pkl'), 'wb'))
    pickle.dump(med_voc, open(os.path.join(OUTPUT_DIR, 'voc_med.pkl'), 'wb'))
    
    # Save Data
    pickle.dump(final_data, open(os.path.join(OUTPUT_DIR, 'cafemed_data.pkl'), 'wb'))
    
    # Save DDI Matrix
    pickle.dump(adj, open(os.path.join(OUTPUT_DIR, 'ddi_A_final.pkl'), 'wb'))
    
    print("Success! Preprocessing complete.")

if __name__ == "__main__":
    process_data()
