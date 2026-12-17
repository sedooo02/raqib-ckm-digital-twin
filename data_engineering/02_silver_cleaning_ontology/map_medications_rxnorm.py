import pandas as pd
import re
import sys

# Configuration
MIMIC_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_medications.csv'
TWOSIDES_FILE = r'e:\sedo\Graduction project\Digital Twin\TWOSIDES.csv'
OUTPUT_FILE = r'e:\sedo\Graduction project\Digital Twin\mimic_medications_rxnorm.csv'

def map_to_rxnorm():
    print("1. Building RxNorm Dictionary from TWOSIDES...", flush=True)
    # Load just the columns needed to build the Name->ID map
    try:
        ts = pd.read_csv(TWOSIDES_FILE, usecols=['drug_1_rxnorn_id', 'drug_1_concept_name', 'drug_2_rxnorm_id', 'drug_2_concept_name'])
    except:
        print("   Key Error or File Error reading TWOSIDES. Check format.")
        return

    # Create Dictionary: Name (lower) -> RxNorm ID
    name_to_id = {}
    
    # Process Drug 1 columns
    d1 = ts[['drug_1_concept_name', 'drug_1_rxnorn_id']].dropna().drop_duplicates()
    for _, row in d1.iterrows():
        name = str(row['drug_1_concept_name']).lower()
        rim = row['drug_1_rxnorn_id']
        name_to_id[name] = rim
        
    # Process Drug 2 columns
    d2 = ts[['drug_2_concept_name', 'drug_2_rxnorm_id']].dropna().drop_duplicates()
    for _, row in d2.iterrows():
        name = str(row['drug_2_concept_name']).lower()
        rim = row['drug_2_rxnorm_id']
        name_to_id[name] = rim
        
    print(f"   Dictionary built: {len(name_to_id)} unique drug names from TWOSIDES.", flush=True)
    
    # Heuristic: First Word Map
    # e.g., 'Metoprolol' -> ID.
    # If multiple IDs map to 'Metoprolol' (ambiguous), we skip.
    first_word_map = {}
    word_collision = set()
    
    for name, rim in name_to_id.items():
        # Get first word (only if length > 3 to avoid 'The', 'Of', etc)
        parts = name.split()
        if not parts: continue
        first = parts[0]
        if len(first) < 4: continue
        
        if first in word_collision:
            continue
            
        if first in first_word_map:
            # Check if same ID (fine) or different (collision)
            if first_word_map[first] != rim:
                del first_word_map[first] # Remove ambiguous
                word_collision.add(first)
        else:
            first_word_map[first] = rim
            
    print(f"   First-Word Optimization built: {len(first_word_map)} unambiguous prefix keys.", flush=True)

    print("2. Loading MIMIC Data...", flush=True)
    df = pd.read_csv(MIMIC_FILE)
    print(f"   Loaded {len(df)} rows.", flush=True)

    print("3. Normalizing and Mapping...", flush=True)
    
    def get_rxnorm(raw_name):
        if pd.isna(raw_name): return None
        s = str(raw_name).lower()
        # Remove parens
        s = re.sub(r"\(.*?\)", "", s).strip()
        # Remove junk
        s = s.replace(" flush", "").replace(" solution", "").replace(" injection", "").strip()
        
        # 1. Exact Match against full dictionary
        if s in name_to_id:
            return name_to_id[s]
            
        # 2. First Word Match
        parts = s.split()
        if parts:
            first = parts[0]
            if first in first_word_map:
                return first_word_map[first]
                
        # 3. Known Manual Fixes (The "Big Misses" from before if generic logic fails)
        if 'sodium chloride' in s or 'ns' == s or 'normal saline' == s: 
            return name_to_id.get('sodium chloride', None) # 0.9% match?
        if 'dextrose' in s or 'd5w' in s:
            return name_to_id.get('glucose', None)
        
        # KEY FIXES FOR TWOSIDES NAMES
        if 'insulin' in s:
            # Map loosely to Regular Human Insulin if unspecified
            return name_to_id.get('regular insulin, human', None) 
        if 'morphine' in s:
            return name_to_id.get('morphine', None)
        if 'senna' in s:
            return name_to_id.get('standardized senna concentrate', None)
        if 'heparin' in s:
             return name_to_id.get('heparin', None)

        return None

    df['rxnorm_id'] = df['drug'].apply(get_rxnorm)
    
    # Cleaning: RxNorm IDs should be integers usually, but keep as is from file
    
    # Stats
    mapped_count = df['rxnorm_id'].notna().sum()
    print(f"   Mapped {mapped_count} / {len(df)} rows ({mapped_count/len(df):.1%})")
    
    print("\n--- Top 10 Misses ---")
    missed = df[df['rxnorm_id'].isna()]['drug'].value_counts().head(10)
    print(missed)
    
    print(f"\n4. Saving to {OUTPUT_FILE}...", flush=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    map_to_rxnorm()
