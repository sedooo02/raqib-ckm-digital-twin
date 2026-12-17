import pickle
import numpy as np
import os

# Files
MEDS_FILE = r'e:\sedo\Graduction project\Digital Twin\records_final.pkl'
PROCS_FILE = r'e:\sedo\Graduction project\Digital Twin\records_procedures_final.pkl'

# Outputs
TRAIN_FILE = r'e:\sedo\Graduction project\Digital Twin\data_train.pkl'
VAL_FILE = r'e:\sedo\Graduction project\Digital Twin\data_eval.pkl'
TEST_FILE = r'e:\sedo\Graduction project\Digital Twin\data_test.pkl'

def create_triplets(meds_subset, procs_subset):
    """
    Merge into CafeMed Triplet structure: [Diagnosis, Procedure, Medication]
    Diagnosis is [] (Empty) as we are using Vitals as Procedures and have no diag signal yet.
    """
    triplet_data = [] 
    for pat_meds, pat_procs in zip(meds_subset, procs_subset):
        pat_seq = [] 
        # Assume 48 hours, or take min length
        length = min(len(pat_meds), len(pat_procs))
        for t in range(length):
            # Input_t = [Diagnosis_t, Procedure_t, Medication_t]
            diag_t = [0] # Dummy Token (Prevention of empty tensor crash)
            proc_t = pat_procs[t] # Vitals
            med_t = pat_meds[t] # Meds
            pat_seq.append([diag_t, proc_t, med_t])
        triplet_data.append(pat_seq)
    return triplet_data

def split_data():
    print(f"Loading Medications: {MEDS_FILE}...", flush=True)
    with open(MEDS_FILE, 'rb') as f:
        meds = pickle.load(f)
        
    print(f"Loading Procedures: {PROCS_FILE}...", flush=True)
    with open(PROCS_FILE, 'rb') as f:
        procs = pickle.load(f)
        
    # Check alignment
    assert len(meds) == len(procs), f"Mismatch! Meds: {len(meds)}, Procs: {len(procs)}"
    num_patients = len(meds)
    print(f"Total Patients: {num_patients}")
    
    # Shuffle Indices
    indices = np.arange(num_patients)
    np.random.seed(42) # Reproducibility
    np.random.shuffle(indices)
    
    # Ratios: 2/3 Train, 1/6 Val, 1/6 Test
    train_end = int(num_patients * 2 / 3)
    val_end = int(num_patients * 5 / 6)
    
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    
    print(f"Split Sizes: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
    
    # Helper to slice list
    def get_subset(data_list, idxs):
        return [data_list[i] for i in idxs]
    
    print("Formatting Training Set...", flush=True)
    data_train = create_triplets(get_subset(meds, train_idx), get_subset(procs, train_idx))
    
    print("Formatting Validation Set...", flush=True)
    data_val = create_triplets(get_subset(meds, val_idx), get_subset(procs, val_idx))
    
    print("Formatting Test Set...", flush=True)
    data_test = create_triplets(get_subset(meds, test_idx), get_subset(procs, test_idx))
    
    print("Saving Splits...", flush=True)
    with open(TRAIN_FILE, 'wb') as f:
        pickle.dump(data_train, f)
        
    with open(VAL_FILE, 'wb') as f:
        pickle.dump(data_val, f)
        
    with open(TEST_FILE, 'wb') as f:
        pickle.dump(data_test, f)
        
    print("Done. Splits saved in [ [], [Vitals], [Meds] ] format.")

if __name__ == "__main__":
    split_data()
