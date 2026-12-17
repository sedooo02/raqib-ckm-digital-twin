import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import urllib.request
import time

DATA_DIR = './cafemed_data'
DDI_FILE = 'drug-DDI.csv'

def get_cid_from_name(drug_name):
    """Hits the PubChem API to get the primary CID for a drug string."""
    try:
        # Pubchem PUG REST API
        safe_name = urllib.parse.quote(drug_name.split()[0].lower())
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{safe_name}/cids/JSON"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            if 'IdentifierList' in data:
                return data['IdentifierList']['CID'][0]
    except:
        return None
    return None

def build_ddi_matrix():
    print("1. Loading CafeMed Vocab...")
    vocab_path = os.path.join(DATA_DIR, 'vocabs.json')
    with open(vocab_path, 'r') as f:
        vocabs = json.load(f)
        med_vocab = vocabs['med_vocab']
        
    num_drugs = len(med_vocab)
    print(f"   Found {num_drugs} medications in our CKM dataset.")
    
    print("\n2. Fetching PubChem CIDs for our 61 drugs (Takes ~1 min)...")
    name_to_stitch = {}
    stitch_to_id = {}
    
    for drug_name, drug_id in tqdm(med_vocab.items()):
        # Handle saline/dextrose generic names better for pubchem
        search_name = drug_name
        if 'sodium chloride' in search_name: search_name = 'sodium chloride'
        if 'dextrose' in search_name: search_name = 'glucose'
        if 'insulin' in search_name: search_name = 'insulin'
        
        cid = get_cid_from_name(search_name)
        if cid is not None:
            # TWOSIDES format: CID000000000 (usually padded to 9 digits, prefixed by CID1 or CID0)
            # Actually TWOSIDES uses STITCH format: e.g. CID000002173 (CID + 0s to make 9 digits)
            # Or CIDm000... depending on format. In the file it's CID000xxxx
            stitch_id = f"CID1{str(cid).zfill(8)}" 
            stitch_id_2 = f"CID0{str(cid).zfill(8)}" # Flat vs stereo
            stitch_to_id[stitch_id] = drug_id
            stitch_to_id[stitch_id_2] = drug_id
            name_to_stitch[drug_name] = [stitch_id, stitch_id_2]
        time.sleep(0.2) # API Rate Limit
        
    print(f"   Mapped {len(name_to_stitch)} / {num_drugs} drugs successfully.")
    
    print("\n3. Scanning massive drug-DDI.csv for our matched CKM pairs...")
    ddi_adj = np.zeros((num_drugs, num_drugs), dtype=np.float32)
    
    # Read in chunks to avoid OOM for a 4.5M row CSV
    try:
        chunk_iter = pd.read_csv(DDI_FILE, usecols=['STITCH 1', 'STITCH 2'], chunksize=500000)
    except Exception as e:
        print(f"Could not load {DDI_FILE}: {e}")
        return
        
    found_pairs = 0
    for chunk in tqdm(chunk_iter, desc="Parsing DDI CSV Chunks"):
        for _, row in chunk.iterrows():
            s1 = str(row['STITCH 1']).strip()
            s2 = str(row['STITCH 2']).strip()
            
            if s1 in stitch_to_id and s2 in stitch_to_id:
                idx1 = stitch_to_id[s1]
                idx2 = stitch_to_id[s2]
                if ddi_adj[idx1, idx2] == 0:  # If we haven't already marked this pair
                    ddi_adj[idx1, idx2] = 1.0
                    ddi_adj[idx2, idx1] = 1.0
                    found_pairs += 1

    print(f"\n4. Success! Found {found_pairs} active dangerous drug-drug interactions among our 61 drugs.")
    
    out_path = os.path.join(DATA_DIR, 'ddi_A_final.npy')
    np.save(out_path, ddi_adj)
    print(f"Saved DDI Matrix to: {out_path}")
    print("Please update train_cafemed.py to load this .npy file directly!")

if __name__ == "__main__":
    build_ddi_matrix()
