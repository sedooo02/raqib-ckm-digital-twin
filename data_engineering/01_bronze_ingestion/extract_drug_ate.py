"""
Step 1a: Extract Drug-Vital Average Treatment Effect (ATE) from MIMIC-IV v3.1

Mitigation Strategy:
- Mitigation 1: "Newly started" filter — only include drug events that are the first
  administration in the last 6 hours, AND no other new drugs were started in last 2 hours.
- Stable vitals condition: the vital being measured must have shown <10% change in 
  the 2 hours BEFORE drug administration (confirms the vital was stable, not in flux).
- IPW (Inverse Probability Weighting): Future work — noted in thesis.

Output: drug_ate_table.csv (61 drugs × 7 vitals with mean delta T+1h and T+2h)
"""

from google.cloud import bigquery
import pandas as pd
import json
import os

PROJECT_ID = "graduation-project-476214"
OUTPUT_FILE = r"e:\sedo\Graduction project\Digital Twin\drug_ate_table.csv"

# The 7 MIMIC-IV chartevents itemids for vital signs
# Glucose uses 3 itemids (finger stick, serum, whole blood) combined
VITAL_ITEMIDS = {
    "heart_rate":   [220045],
    "sbp":          [220179],
    "dbp":          [220180],
    "spo2":         [220277],
    "resp_rate":    [220210],
    "temperature":  [223762],  # Celsius
    "glucose":      [225664, 220621, 226537],  # finger stick + serum + whole blood
}

# CafeMed 61 drug names — as stored in inputevents.label / emar.medication
# We use LIKE matching to handle partial name variations
DRUG_PATTERNS = [
    "Allopurinol", "Amiodarone", "Amlodipine", "Apixaban",
    "Aspirin", "Atenolol", "Atorvastatin", "Carvedilol",
    "Calcitriol", "Calcium Carbonate", "Calcium Gluconate",
    "Clopidogrel", "Cyanocobalamin", "Dextrose 50",
    "Digoxin", "Diltiazem", "Enoxaparin", "Furosemide",
    "Gabapentin", "Glucagon", "Heparin", "Hydralazine",
    "Hydrochlorothiazide", "Insulin", "Lisinopril",
    "Losartan", "Metformin", "Metoprolol", "Nitroglycerin",
    "Potassium Chloride", "Potassium Phosphate", "Pravastatin",
    "Rosuvastatin", "Simvastatin", "Sodium Bicarbonate",
    "Spironolactone", "Torsemide", "Valsartan",
    "Vitamin D", "Warfarin", "Sevelamer", "Epoetin",
    "Ferrous Sulfate", "Folic Acid", "Pregabalin",
    "Sodium Phosphate",
]

def build_drug_pattern_sql(patterns):
    """Build a CASE WHEN expression to map drug label → canonical drug name."""
    cases = []
    for drug in patterns:
        cases.append(
            f"WHEN LOWER(label) LIKE '%{drug.lower()}%' THEN '{drug}'"
        )
    return "CASE " + " ".join(cases) + " ELSE NULL END"

def build_ate_query(vital_name, vital_itemids):
    """
    Constructs the BigQuery SQL for one vital sign.
    vital_itemids is a list (supports multi-itemid vitals like glucose)
    """   
    drug_case = build_drug_pattern_sql(DRUG_PATTERNS)
    itemid_list = ", ".join(str(i) for i in vital_itemids)
    
    return f"""
WITH 
-- Step A: Label all inputevents with canonical drug name
labeled_events AS (
  SELECT
    ie.subject_id,
    ie.stay_id,
    ie.starttime AS drug_start,
    {drug_case} AS drug_name
  FROM `physionet-data.mimiciv_3_1_icu.inputevents` ie
  JOIN `physionet-data.mimiciv_3_1_icu.d_items` di ON ie.itemid = di.itemid
  WHERE {drug_case} IS NOT NULL
),

-- Step B: Apply "newly started" filter
-- Keep only events where no prior dose of the same drug in the last 6 hours
newly_started AS (
  SELECT le.*
  FROM labeled_events le
  WHERE NOT EXISTS (
    SELECT 1 FROM labeled_events prior
    WHERE prior.subject_id = le.subject_id
      AND prior.drug_name = le.drug_name
      AND prior.drug_start < le.drug_start
      AND prior.drug_start >= TIMESTAMP_SUB(le.drug_start, INTERVAL 6 HOUR)
  )
),

-- Step C: No other new drug started in last 2 hours
-- (i.e. no concurrent new drug introduction that could contaminate the signal)
clean_starts AS (
  SELECT ns.*
  FROM newly_started ns
  WHERE NOT EXISTS (
    SELECT 1 FROM newly_started other
    WHERE other.subject_id = ns.subject_id
      AND other.drug_name != ns.drug_name
      AND other.drug_start < ns.drug_start
      AND other.drug_start >= TIMESTAMP_SUB(ns.drug_start, INTERVAL 2 HOUR)
  )
),

-- Step D: Get vital sign at T-2h and T=0 to check pre-stability (<10% change)
pre_vitals AS (
  SELECT
    c.stay_id,
    c.charttime,
    c.valuenum
  FROM `physionet-data.mimiciv_3_1_icu.chartevents` c
  WHERE c.itemid IN ({itemid_list})
    AND c.valuenum IS NOT NULL
    AND c.valuenum > 0
),

-- T-2h baseline reading
t_minus2 AS (
  SELECT
    cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name,
    AVG(pv.valuenum) AS vital_t_minus2
  FROM clean_starts cs
  JOIN pre_vitals pv ON pv.stay_id = cs.stay_id
    AND pv.charttime >= TIMESTAMP_SUB(cs.drug_start, INTERVAL 150 MINUTE)
    AND pv.charttime < TIMESTAMP_SUB(cs.drug_start, INTERVAL 90 MINUTE)
  GROUP BY cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name
),

-- T=0 baseline reading (within 30 min before drug)
t_zero AS (
  SELECT
    cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name,
    AVG(pv.valuenum) AS vital_t0
  FROM clean_starts cs
  JOIN pre_vitals pv ON pv.stay_id = cs.stay_id
    AND pv.charttime >= TIMESTAMP_SUB(cs.drug_start, INTERVAL 30 MINUTE)
    AND pv.charttime < TIMESTAMP_ADD(cs.drug_start, INTERVAL 15 MINUTE)
  GROUP BY cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name
),

-- Step E: Apply stable vitals filter — less than 10% change in 2 hours before drug
stable_events AS (
  SELECT t0.subject_id, t0.stay_id, t0.drug_start, t0.drug_name, t0.vital_t0
  FROM t_zero t0
  JOIN t_minus2 tm ON tm.subject_id = t0.subject_id
    AND tm.stay_id = t0.stay_id
    AND tm.drug_start = t0.drug_start
  WHERE tm.vital_t_minus2 > 0
    AND ABS(t0.vital_t0 - tm.vital_t_minus2) / tm.vital_t_minus2 < 0.10
),

-- Step F: Vital at T+1h (30 to 90 min after drug)
t_plus1 AS (
  SELECT
    se.subject_id, se.stay_id, se.drug_start, se.drug_name, se.vital_t0,
    AVG(pv.valuenum) AS vital_t1h
  FROM stable_events se
  JOIN pre_vitals pv ON pv.stay_id = se.stay_id
    AND pv.charttime >= TIMESTAMP_ADD(se.drug_start, INTERVAL 30 MINUTE)
    AND pv.charttime < TIMESTAMP_ADD(se.drug_start, INTERVAL 90 MINUTE)
  GROUP BY se.subject_id, se.stay_id, se.drug_start, se.drug_name, se.vital_t0
),

-- Step G: Vital at T+2h (90 to 150 min after drug)
t_plus2 AS (
  SELECT
    tp1.subject_id, tp1.stay_id, tp1.drug_start, tp1.drug_name,
    tp1.vital_t0, tp1.vital_t1h,
    AVG(pv.valuenum) AS vital_t2h
  FROM t_plus1 tp1
  JOIN pre_vitals pv ON pv.stay_id = tp1.stay_id
    AND pv.charttime >= TIMESTAMP_ADD(tp1.drug_start, INTERVAL 90 MINUTE)
    AND pv.charttime < TIMESTAMP_ADD(tp1.drug_start, INTERVAL 150 MINUTE)
  GROUP BY tp1.subject_id, tp1.stay_id, tp1.drug_start, tp1.drug_name,
           tp1.vital_t0, tp1.vital_t1h
)

-- Final: Compute ATE per drug (average delta at T+1h and T+2h)
SELECT
  drug_name,
  COUNT(*) AS n_events,
  ROUND(AVG(vital_t0), 3) AS mean_{vital_name}_t0,
  ROUND(AVG(vital_t1h - vital_t0), 3) AS mean_delta_{vital_name}_t1h,
  ROUND(AVG(vital_t2h - vital_t0), 3) AS mean_delta_{vital_name}_t2h,
  ROUND(STDDEV(vital_t1h - vital_t0), 3) AS std_delta_{vital_name}_t1h,
  ROUND(STDDEV(vital_t2h - vital_t0), 3) AS std_delta_{vital_name}_t2h
FROM t_plus2
GROUP BY drug_name
HAVING COUNT(*) >= 30  -- minimum 30 clean events per drug
ORDER BY drug_name
"""

def run_ate_extraction():
    print("Connecting to BigQuery...")
    client = bigquery.Client(project=PROJECT_ID)
    
    all_results = []

    for vital_name, vital_itemids in VITAL_ITEMIDS.items():
        print(f"\nExtracting ATE for: {vital_name} (itemids={vital_itemids})...")
        
        query = build_ate_query(vital_name, vital_itemids)
        
        try:
            job = client.query(query)
            df = job.result().to_dataframe()
            if df.empty:
                print(f"  -> 0 drugs with sufficient data for {vital_name} (skipping)")
                continue
            df["vital"] = vital_name
            all_results.append(df)
            print(f"  -> {len(df)} drugs with sufficient data for {vital_name}")
        except Exception as e:
            print(f"  ERROR for {vital_name}: {e}")
    
    if not all_results:
        print("\nNo results extracted. Check credentials or query.")
        return
    
    # Combine all vitals, pivot to single row per drug
    # Merge by drug_name across all vital dataframes
    print("\nCombining all vitals into drug_ate_table.csv...")
    
    combined = None
    for df in all_results:
        vital = df["vital"].iloc[0]
        subset = df[["drug_name", "n_events",
                     f"mean_delta_{vital}_t1h",
                     f"mean_delta_{vital}_t2h",
                     f"std_delta_{vital}_t1h",
                     f"std_delta_{vital}_t2h"]]
        if combined is None:
            combined = subset
        else:
            combined = combined.merge(subset.drop(columns=["n_events"]),
                                      on="drug_name", how="outer")
    
    combined.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved to: {OUTPUT_FILE}")
    print(f"Total drugs with ATE: {len(combined)}")
    print("\nSample output:")
    print(combined[["drug_name", "n_events",
                    "mean_delta_heart_rate_t2h",
                    "mean_delta_sbp_t2h",
                    "mean_delta_glucose_t2h"]].head(10).to_string())

if __name__ == "__main__":
    run_ate_extraction()
