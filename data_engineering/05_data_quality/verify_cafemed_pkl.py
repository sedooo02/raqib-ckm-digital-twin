import pickle
import sys

RECORDS_FILE = r'e:\sedo\Graduction project\Digital Twin\records_final.pkl'
VOC_FILE = r'e:\sedo\Graduction project\Digital Twin\voc_final.pkl'

def verify():
    print(f"Loading {RECORDS_FILE}...", flush=True)
    with open(RECORDS_FILE, 'rb') as f:
        records = pickle.load(f)
    
    print(f"Loading {VOC_FILE}...", flush=True)
    with open(VOC_FILE, 'rb') as f:
        voc = pickle.load(f)
        
    print(f"Vocabulary Size: {len(voc)}")
    print(f"Records Length (Patients): {len(records)}")
    
    if len(records) > 0:
        print(f"First Patient Sequence Length (should be 48): {len(records[0])}")
        print(f"Sample First Hour: {records[0][0]}")
        print(f"Sample Last Hour: {records[0][-1]}")
        
    # Check consistency
    assert len(records) == 10000, f"Expected 10000 patients, got {len(records)}"
    for i, pat in enumerate(records[:10]): # Check first 10
        assert len(pat) == 48, f"Patient {i} has {len(pat)} hours, expected 48"
        
    print("Verification Passed: Dimensions correct.")
    
if __name__ == "__main__":
    verify()
