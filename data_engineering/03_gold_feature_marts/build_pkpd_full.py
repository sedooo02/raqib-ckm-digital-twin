"""
Tier 1b: Full PK/PD Annotation (Literature + DrugBank)
Each drug has: onset_hrs, peak_hrs, duration_hrs, route, renal_clearance,
               ckd_dose_adjust, t1h_fraction, t2h_fraction, drug_class, acute_vital_effect
Merges with drug_ate_table.csv. Oral/chronic drugs get delta=0.
Output: drug_pkpd_full.csv
"""
import pandas as pd, numpy as np, os

ATE  = r"e:\sedo\Graduction project\Digital Twin\drug_ate_table.csv"
OUT  = r"e:\sedo\Graduction project\Digital Twin\drug_pkpd_full.csv"

# Source: DrugBank + UpToDate + Lexicomp clinical pharmacology
# renal_clearance: "High"=mostly renal, "Medium"=partial, "Low"=hepatic/other
# t1h_fraction: fraction of peak effect reached at T+1h  (0.0-1.0)
# t2h_fraction: fraction of peak effect reached at T+2h
# ckd_dose_adjust: whether dose must be reduced in CKD (Tier 3 modulation)
PKPD = {
  "Allopurinol":          dict(route="oral",onset_hrs=24,peak_hrs=48,duration_hrs=720,  renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="XO_inhibitor",    acute=False),
  "Amiodarone":           dict(route="IV",  onset_hrs=1, peak_hrs=6, duration_hrs=1440, renal="Low",   ckd_adj=False,t1h=0.5,t2h=0.8, cls="Antiarrhythmic",  acute=True ),
  "Amlodipine":           dict(route="oral",onset_hrs=6, peak_hrs=12,duration_hrs=36,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="CCB",             acute=False),
  "amLODIPine":           dict(route="oral",onset_hrs=6, peak_hrs=12,duration_hrs=36,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="CCB",             acute=False),
  "Apixaban":             dict(route="oral",onset_hrs=3, peak_hrs=4, duration_hrs=12,   renal="Medium",ckd_adj=True, t1h=0.0,t2h=0.0, cls="Anticoagulant",   acute=False),
  "Aspirin":              dict(route="oral",onset_hrs=0.5,peak_hrs=1,duration_hrs=168,  renal="High",  ckd_adj=False,t1h=0.0,t2h=0.0, cls="Antiplatelet",    acute=False),
  "Aspirin EC":           dict(route="oral",onset_hrs=2, peak_hrs=4, duration_hrs=168,  renal="High",  ckd_adj=False,t1h=0.0,t2h=0.0, cls="Antiplatelet",    acute=False),
  "Atenolol":             dict(route="oral",onset_hrs=2, peak_hrs=4, duration_hrs=24,   renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="Beta_blocker",    acute=False),
  "Atorvastatin":         dict(route="oral",onset_hrs=168,peak_hrs=336,duration_hrs=720,renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Statin",          acute=False),
  "CARVedilol":           dict(route="oral",onset_hrs=1.5,peak_hrs=3,duration_hrs=12,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Beta_blocker",    acute=False),
  "Calcitriol":           dict(route="oral",onset_hrs=2, peak_hrs=6, duration_hrs=72,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Vitamin_D",       acute=False),
  "Calcium Carbonate":    dict(route="oral",onset_hrs=0.5,peak_hrs=2,duration_hrs=6,    renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Phosphate_binder",acute=False),
  "Calcium Gluconate":    dict(route="IV",  onset_hrs=0.05,peak_hrs=0.2,duration_hrs=0.5,renal="Low",  ckd_adj=False,t1h=1.0,t2h=1.0, cls="Electrolyte",     acute=False),
  "Carvedilol":           dict(route="oral",onset_hrs=1.5,peak_hrs=3,duration_hrs=12,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Beta_blocker",    acute=False),
  "Clopidogrel":          dict(route="oral",onset_hrs=2, peak_hrs=6, duration_hrs=168,  renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Antiplatelet",    acute=False),
  "Cyanocobalamin":       dict(route="IM",  onset_hrs=24,peak_hrs=168,duration_hrs=720, renal="High",  ckd_adj=False,t1h=0.0,t2h=0.0, cls="Vitamin_B12",     acute=False),
  "Dextrose 50%":         dict(route="IV",  onset_hrs=0.05,peak_hrs=0.25,duration_hrs=1,renal="Low",   ckd_adj=False,t1h=1.0,t2h=1.0, cls="Glucose_booster", acute=True ),
  "Digoxin":              dict(route="IV",  onset_hrs=0.5,peak_hrs=2, duration_hrs=36,  renal="High",  ckd_adj=True, t1h=0.6,t2h=0.9, cls="Cardiac_glycoside",acute=True),
  "Diltiazem":            dict(route="IV",  onset_hrs=0.1,peak_hrs=0.5,duration_hrs=4,  renal="Low",   ckd_adj=False,t1h=0.8,t2h=1.0, cls="CCB",             acute=True ),
  "Diltiazem Extended-Release":dict(route="oral",onset_hrs=3,peak_hrs=6,duration_hrs=24,renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="CCB",             acute=False),
  "Enoxaparin":           dict(route="SC",  onset_hrs=1, peak_hrs=4, duration_hrs=12,   renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="LMWH",            acute=False),
  "Enoxaparin (Prophylaxis)":dict(route="SC",onset_hrs=1,peak_hrs=4,duration_hrs=12,    renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="LMWH",            acute=False),
  "Enoxaparin Sodium":    dict(route="SC",  onset_hrs=1, peak_hrs=4, duration_hrs=12,   renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="LMWH",            acute=False),
  "Epoetin Alfa":         dict(route="SC",  onset_hrs=168,peak_hrs=336,duration_hrs=720,renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="ESA",             acute=False),
  "Ferrous Sulfate":      dict(route="oral",onset_hrs=168,peak_hrs=720,duration_hrs=2160,renal="Low",  ckd_adj=False,t1h=0.0,t2h=0.0, cls="Iron",            acute=False),
  "FoLIC Acid":           dict(route="oral",onset_hrs=24,peak_hrs=168,duration_hrs=720, renal="High",  ckd_adj=False,t1h=0.0,t2h=0.0, cls="Vitamin_B9",      acute=False),
  "Furosemide":           dict(route="IV",  onset_hrs=0.5,peak_hrs=1, duration_hrs=6,   renal="High",  ckd_adj=True, t1h=0.7,t2h=1.0, cls="Loop_diuretic",   acute=True ),
  "Gabapentin":           dict(route="oral",onset_hrs=2, peak_hrs=3, duration_hrs=8,    renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="Anticonvulsant",  acute=False),
  "Glucagon":             dict(route="IM",  onset_hrs=0.1,peak_hrs=0.3,duration_hrs=1,  renal="Low",   ckd_adj=False,t1h=1.0,t2h=1.0, cls="Glucose_booster", acute=True ),
  "Glucose Gel":          dict(route="oral",onset_hrs=0.2,peak_hrs=0.5,duration_hrs=1,  renal="Low",   ckd_adj=False,t1h=1.0,t2h=1.0, cls="Glucose_booster", acute=True ),
  "Heparin":              dict(route="IV",  onset_hrs=0.1,peak_hrs=0.3,duration_hrs=4,  renal="Low",   ckd_adj=False,t1h=1.0,t2h=1.0, cls="Anticoagulant",   acute=False),
  "Heparin Flush (10 units/ml)":dict(route="IV",onset_hrs=0.1,peak_hrs=0.1,duration_hrs=0.5,renal="Low",ckd_adj=False,t1h=1.0,t2h=1.0,cls="Anticoagulant",  acute=False),
  "Heparin Flush (100 units/ml)":dict(route="IV",onset_hrs=0.1,peak_hrs=0.1,duration_hrs=0.5,renal="Low",ckd_adj=False,t1h=1.0,t2h=1.0,cls="Anticoagulant", acute=False),
  "Heparin Sodium":       dict(route="IV",  onset_hrs=0.1,peak_hrs=0.3,duration_hrs=4,  renal="Low",   ckd_adj=False,t1h=1.0,t2h=1.0, cls="Anticoagulant",   acute=False),
  "HydrALAZINE":          dict(route="IV",  onset_hrs=0.25,peak_hrs=1,duration_hrs=6,   renal="Medium",ckd_adj=False,t1h=0.7,t2h=1.0, cls="Vasodilator",     acute=True ),
  "HydrALAzine":          dict(route="IV",  onset_hrs=0.25,peak_hrs=1,duration_hrs=6,   renal="Medium",ckd_adj=False,t1h=0.7,t2h=1.0, cls="Vasodilator",     acute=True ),
  "Hydrochlorothiazide":  dict(route="oral",onset_hrs=2, peak_hrs=4, duration_hrs=12,   renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="Thiazide_diuretic",acute=False),
  "Insulin":              dict(route="IV",  onset_hrs=0.25,peak_hrs=1,duration_hrs=6,   renal="Medium",ckd_adj=True, t1h=0.7,t2h=1.0, cls="Insulin",         acute=True ),
  "Insulin Human Regular":dict(route="IV",  onset_hrs=0.25,peak_hrs=1,duration_hrs=6,   renal="Medium",ckd_adj=True, t1h=0.7,t2h=1.0, cls="Insulin",         acute=True ),
  "Lisinopril":           dict(route="oral",onset_hrs=1, peak_hrs=6, duration_hrs=24,   renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="ACE_inhibitor",   acute=False),
  "Losartan Potassium":   dict(route="oral",onset_hrs=1, peak_hrs=4, duration_hrs=24,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="ARB",             acute=False),
  "MetFORMIN (Glucophage)":dict(route="oral",onset_hrs=2,peak_hrs=4,duration_hrs=12,    renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="Biguanide",       acute=False),
  "Metoprolol Succinate XL":dict(route="oral",onset_hrs=2,peak_hrs=6,duration_hrs=24,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Beta_blocker",    acute=False),
  "Metoprolol Tartrate":  dict(route="IV",  onset_hrs=0.1,peak_hrs=0.3,duration_hrs=4,  renal="Low",   ckd_adj=False,t1h=0.7,t2h=1.0, cls="Beta_blocker",    acute=True ),
  "Nitroglycerin":        dict(route="IV",  onset_hrs=0.05,peak_hrs=0.1,duration_hrs=0.1,renal="Low",  ckd_adj=False,t1h=1.0,t2h=1.0, cls="Nitrate",         acute=True ),
  "Nitroglycerin SL":     dict(route="SL",  onset_hrs=0.05,peak_hrs=0.1,duration_hrs=0.5,renal="Low",  ckd_adj=False,t1h=1.0,t2h=1.0, cls="Nitrate",         acute=True ),
  "Potassium Chloride":   dict(route="IV",  onset_hrs=1, peak_hrs=2, duration_hrs=6,    renal="High",  ckd_adj=True, t1h=0.5,t2h=0.8, cls="Electrolyte",     acute=False),
  "Potassium Chloride (Powder)":dict(route="oral",onset_hrs=2,peak_hrs=4,duration_hrs=6,renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="Electrolyte",     acute=False),
  "Potassium Chloride Replacement (Critical Care and Oncology)":dict(route="IV",onset_hrs=1,peak_hrs=2,duration_hrs=6,renal="High",ckd_adj=True,t1h=0.5,t2h=0.8,cls="Electrolyte",acute=False),
  "Potassium Phosphate":  dict(route="IV",  onset_hrs=1, peak_hrs=2, duration_hrs=6,    renal="High",  ckd_adj=True, t1h=0.5,t2h=0.8, cls="Electrolyte",     acute=False),
  "Pravastatin":          dict(route="oral",onset_hrs=168,peak_hrs=336,duration_hrs=720,renal="Medium",ckd_adj=False,t1h=0.0,t2h=0.0, cls="Statin",          acute=False),
  "Pregabalin":           dict(route="oral",onset_hrs=1.5,peak_hrs=3,duration_hrs=8,    renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="Anticonvulsant",  acute=False),
  "Rosuvastatin Calcium": dict(route="oral",onset_hrs=168,peak_hrs=336,duration_hrs=720,renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Statin",          acute=False),
  "sevelamer CARBONATE":  dict(route="oral",onset_hrs=0.5,peak_hrs=1, duration_hrs=4,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Phosphate_binder",acute=False),
  "Simvastatin":          dict(route="oral",onset_hrs=168,peak_hrs=336,duration_hrs=720,renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Statin",          acute=False),
  "Sodium Bicarbonate":   dict(route="IV",  onset_hrs=0.1,peak_hrs=0.5,duration_hrs=2,  renal="High",  ckd_adj=True, t1h=0.8,t2h=1.0, cls="Alkalinizer",     acute=True ),
  "Sodium Phosphate":     dict(route="IV",  onset_hrs=1, peak_hrs=2, duration_hrs=6,    renal="High",  ckd_adj=True, t1h=0.5,t2h=0.8, cls="Electrolyte",     acute=False),
  "Spironolactone":       dict(route="oral",onset_hrs=48,peak_hrs=72,duration_hrs=72,   renal="High",  ckd_adj=True, t1h=0.0,t2h=0.0, cls="K_sparing_diuretic",acute=False),
  "Torsemide":            dict(route="IV",  onset_hrs=0.5,peak_hrs=1, duration_hrs=8,   renal="Low",   ckd_adj=False,t1h=0.6,t2h=1.0, cls="Loop_diuretic",   acute=True ),
  "Valsartan":            dict(route="oral",onset_hrs=2, peak_hrs=4, duration_hrs=24,   renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="ARB",             acute=False),
  "Vitamin D":            dict(route="oral",onset_hrs=168,peak_hrs=720,duration_hrs=2160,renal="Low",  ckd_adj=False,t1h=0.0,t2h=0.0, cls="Vitamin_D",       acute=False),
  "Warfarin":             dict(route="oral",onset_hrs=36,peak_hrs=72,duration_hrs=120,  renal="Low",   ckd_adj=False,t1h=0.0,t2h=0.0, cls="Anticoagulant",   acute=False),
}

VITALS = ["heart_rate","sbp","dbp","spo2","resp_rate","temperature","glucose"]

def run():
    ate_df = pd.read_csv(ATE) if os.path.exists(ATE) else pd.DataFrame()
    rows = []
    for drug, pk in PKPD.items():
        row = {
            "drug_name":    drug,
            "drug_class":   pk["cls"],
            "route":        pk["route"],
            "onset_hrs":    pk["onset_hrs"],
            "peak_hrs":     pk["peak_hrs"],
            "duration_hrs": pk["duration_hrs"],
            "renal_clearance": pk["renal"],
            "ckd_dose_adjust": pk["ckd_adj"],
            "t1h_fraction": pk["t1h"],
            "t2h_fraction": pk["t2h"],
            "acute_vital_effect": pk["acute"],
        }
        # Match ATE — partial match
        ate_row = None
        if not ate_df.empty:
            dl = drug.lower()
            exact = ate_df[ate_df["drug_name"].str.lower() == dl]
            if len(exact) == 1:
                ate_row = exact.iloc[0]
            else:
                for _, r in ate_df.iterrows():
                    al = r["drug_name"].lower()
                    if al in dl or dl in al:
                        ate_row = r; break

        for v in VITALS:
            if pk["acute"] and ate_row is not None:
                d2 = ate_row.get(f"mean_delta_{v}_t2h", np.nan)
                d1 = ate_row.get(f"mean_delta_{v}_t1h", np.nan)
                sd = ate_row.get(f"std_delta_{v}_t2h",  np.nan)
            else:
                d2 = d1 = sd = 0.0
            # Calcium Gluconate glucose artifact
            if drug == "Calcium Gluconate" and v == "glucose":
                d2 = d1 = sd = 0.0
            # Scale t1h from t2h if missing
            if pd.isna(d1) and not pd.isna(d2):
                d1 = d2 * pk["t1h"]
            row[f"delta_{v}_t1h"] = round(float(d1) if not pd.isna(d1) else 0.0, 4)
            row[f"delta_{v}_t2h"] = round(float(d2) if not pd.isna(d2) else 0.0, 4)
            row[f"std_{v}_t2h"]   = round(float(sd) if not pd.isna(sd) else 0.0, 4)
        row["n_ate_events"] = int(ate_row["n_events"]) if ate_row is not None else 0
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)

    print(f"Tier 1b complete: {len(out)} drugs")
    print("\nPK/PD sample (acute drugs):")
    cols = ["drug_name","drug_class","route","onset_hrs","peak_hrs","duration_hrs",
            "renal_clearance","ckd_dose_adjust","delta_heart_rate_t2h","delta_sbp_t2h","delta_glucose_t2h"]
    print(out[out["acute_vital_effect"]==True][cols].to_string(index=False))

if __name__ == "__main__":
    run()
