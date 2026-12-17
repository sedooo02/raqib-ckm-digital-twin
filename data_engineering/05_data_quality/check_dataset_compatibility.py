import pickle
import os

# Paths
BASE_DIR = r'e:\sedo\Graduction project\Digital Twin'
VOC_DIAG_FILE = os.path.join(BASE_DIR, 'voc_diag.pkl')
VOC_PROC_FILE = os.path.join(BASE_DIR, 'voc_proc.pkl')
VOC_MED_FILE = os.path.join(BASE_DIR, 'voc_med.pkl')

def check_compatibility():
    print("--- Research Compatibility Check ---")
    
    # Load
    try:
        voc_diag = pickle.load(open(VOC_DIAG_FILE, 'rb'))
        voc_proc = pickle.load(open(VOC_PROC_FILE, 'rb'))
        voc_med = pickle.load(open(VOC_MED_FILE, 'rb'))
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load vocabulary files. {e}")
        return

    # Sizes
    n_diag = len(voc_diag)
    n_proc = len(voc_proc)
    n_med = len(voc_med)
    
    print(f"Loaded Vocabularies:")
    print(f"  Diagnoses:   {n_diag}")
    print(f"  Procedures:  {n_proc}")
    print(f"  Medications: {n_med}")
    print("-" * 30)
    
    # Analysis
    status = "GO"
    warnings = []
    
    # Check 1: Diagnoses (Target 500 - 3000)
    if 500 <= n_diag <= 3000:
        print(f"[OK] Diagnoses ({n_diag}) is within target range (500-3000).")
    else:
        if n_diag < 500:
            msg = f"[WARNING] Diagnoses count ({n_diag}) is LOW. Data might be too sparse."
            warnings.append(msg)
            print(msg)
        else:
            msg = f"[WARNING] Diagnoses count ({n_diag}) is HIGH. Using full ICD set?"
            # High is okay for big models, but might dilute attention for 10k patients
            print(msg)
            
    # Check 2: Procedures (Target 50 - 500)
    if 50 <= n_proc <= 500:
        print(f"[OK] Procedures ({n_proc}) is within target range (50-500).")
    else:
        if n_proc < 50:
            msg = f"[WARNING] Procedure diversity ({n_proc}) is LOW."
            warnings.append(msg)
            print(msg)
        else:
            msg = f"[WARNING] Procedure count ({n_proc}) is HIGH."
            print(msg)

    # Check 3: Medications (Target 300 - 800)
    if 300 <= n_med <= 800:
        print(f"[OK] Medications ({n_med}) is within target range (300-800).")
    else:
        if n_med < 300:
            print(f"[INFO] Medications ({n_med}) is slightly below target (300).") 
        else:
             print(f"[INFO] Medications ({n_med}) is above target (800).")


    print("-" * 30)
    
    # Final Decision
    if n_diag > 100 and n_med > 100:
        print("CONCLUSION: GO FOR TRAINING 🚀")
        print("Reasoning: You have sufficient density in medical codes to learn embeddings.")
        if warnings:
            print("Notes on Warnings:")
            for w in warnings:
                print(f"  - {w}")
    else:
        print("CONCLUSION: NO-GO 🛑")
        print("Reasoning: Vocabulary is too small to learn meaningful relationships.")

if __name__ == "__main__":
    check_compatibility()
