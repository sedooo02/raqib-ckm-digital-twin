"""
Tier 2: Subgroup ATE Refinement
Stratifies the ATE by 3 binary patient characteristics:
  - has_ckd:      eGFR < 60 (CKD stage 3+), from ICD codes N18.x
  - has_diabetes: any diabetes diagnosis, from ICD codes E10.x / E11.x
  - age_ge65:     patient age >= 65

This gives 8 subgroup cells (2^3).
For each acute drug, computes the ATE within each cell.
If n < 50 in a cell, falls back to the Tier 1 ATE.

Output: drug_subgroup_ate.csv
"""

from google.cloud import bigquery
import pandas as pd
import numpy as np
import os, json

PROJECT  = "graduation-project-476214"
OUT_FILE = r"e:\sedo\Graduction project\Digital Twin\drug_subgroup_ate.csv"
TIER1    = r"e:\sedo\Graduction project\Digital Twin\final_drug_table.csv"
N_MIN    = 50   # minimum events per subgroup cell

VITALS = ["heart_rate","sbp","dbp","spo2","resp_rate","temperature","glucose"]

VITAL_ITEMIDS = {
    "heart_rate": [220045],
    "sbp":        [220179],
    "dbp":        [220180],
    "spo2":       [220277],
    "resp_rate":  [220210],
    "temperature":[223762],
    "glucose":    [225664, 220621, 226537],
}

# Only acute drugs that had real ATE events in Tier 1
ACUTE_DRUGS = [
    "Amiodarone", "Dextrose 50", "Digoxin", "Diltiazem",
    "Furosemide", "Heparin", "Hydralazine", "Insulin",
    "Metoprolol", "Nitroglycerin", "Sodium Bicarbonate",
    "Potassium Chloride", "Warfarin",
]

DRUG_PATTERN_SQL = " ".join([
    f"WHEN LOWER(di.label) LIKE '%{d.lower()}%' THEN '{d}'"
    for d in ACUTE_DRUGS
])

def get_patient_subgroups(client):
    """Build stay_id → subgroup cell mapping from diagnoses + demographics."""
    print("Step 1: Building patient subgroup labels...")
    q = """
    WITH
    -- Age from patients table
    ages AS (
      SELECT subject_id, anchor_age
      FROM `physionet-data.mimiciv_3_1_hosp.patients`
    ),
    -- ICU stays
    stays AS (
      SELECT stay_id, subject_id, hadm_id
      FROM `physionet-data.mimiciv_3_1_icu.icustays`
    ),
    -- Hospital admissions (to link stays to hadm_id)
    admissions AS (
      SELECT hadm_id, subject_id
      FROM `physionet-data.mimiciv_3_1_hosp.admissions`
    ),
    -- CKD: ICD-10 N18.x or ICD-9 585.x
    ckd AS (
      SELECT DISTINCT subject_id
      FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
      WHERE (icd_version = 10 AND STARTS_WITH(icd_code, 'N18'))
         OR (icd_version = 9  AND STARTS_WITH(icd_code, '585'))
    ),
    -- Diabetes: ICD-10 E10.x / E11.x or ICD-9 250.x
    dm AS (
      SELECT DISTINCT subject_id
      FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
      WHERE (icd_version = 10 AND (STARTS_WITH(icd_code, 'E10') OR STARTS_WITH(icd_code, 'E11')))
         OR (icd_version = 9  AND STARTS_WITH(icd_code, '250'))
    )
    SELECT
      s.stay_id,
      s.subject_id,
      a.anchor_age,
      CASE WHEN c.subject_id IS NOT NULL THEN 1 ELSE 0 END AS has_ckd,
      CASE WHEN d.subject_id IS NOT NULL THEN 1 ELSE 0 END AS has_diabetes,
      CASE WHEN a.anchor_age >= 65 THEN 1 ELSE 0 END AS age_ge65
    FROM stays s
    JOIN ages a USING (subject_id)
    LEFT JOIN ckd c USING (subject_id)
    LEFT JOIN dm  d USING (subject_id)
    """
    df = client.query(q).result().to_dataframe()
    print(f"  -> {len(df):,} stays labelled")
    print(f"  CKD: {df['has_ckd'].sum():,}  | DM: {df['has_diabetes'].sum():,}  | Age>=65: {df['age_ge65'].sum():,}")
    return df

def build_subgroup_ate_query(vital_name, vital_itemids):
    itemid_list = ", ".join(str(i) for i in vital_itemids)
    drug_case   = f"CASE {DRUG_PATTERN_SQL} ELSE NULL END"
    return f"""
WITH
labeled AS (
  SELECT ie.subject_id, ie.stay_id, ie.starttime AS drug_start,
         {drug_case} AS drug_name
  FROM `physionet-data.mimiciv_3_1_icu.inputevents` ie
  JOIN `physionet-data.mimiciv_3_1_icu.d_items` di ON ie.itemid = di.itemid
  WHERE {drug_case} IS NOT NULL
),
newly_started AS (
  SELECT l.* FROM labeled l
  WHERE NOT EXISTS (
    SELECT 1 FROM labeled p
    WHERE p.subject_id = l.subject_id AND p.drug_name = l.drug_name
      AND p.drug_start < l.drug_start
      AND p.drug_start >= TIMESTAMP_SUB(l.drug_start, INTERVAL 6 HOUR)
  )
),
clean_starts AS (
  SELECT ns.* FROM newly_started ns
  WHERE NOT EXISTS (
    SELECT 1 FROM newly_started o
    WHERE o.subject_id = ns.subject_id AND o.drug_name != ns.drug_name
      AND o.drug_start < ns.drug_start
      AND o.drug_start >= TIMESTAMP_SUB(ns.drug_start, INTERVAL 2 HOUR)
  )
),
pre_vitals AS (
  SELECT stay_id, charttime, AVG(valuenum) AS val
  FROM `physionet-data.mimiciv_3_1_icu.chartevents`
  WHERE itemid IN ({itemid_list}) AND valuenum IS NOT NULL AND valuenum > 0
  GROUP BY stay_id, charttime
),
t_minus2 AS (
  SELECT cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name,
         AVG(pv.val) AS vm2
  FROM clean_starts cs JOIN pre_vitals pv ON pv.stay_id = cs.stay_id
    AND pv.charttime >= TIMESTAMP_SUB(cs.drug_start, INTERVAL 150 MINUTE)
    AND pv.charttime <  TIMESTAMP_SUB(cs.drug_start, INTERVAL 90 MINUTE)
  GROUP BY cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name
),
t_zero AS (
  SELECT cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name,
         AVG(pv.val) AS v0
  FROM clean_starts cs JOIN pre_vitals pv ON pv.stay_id = cs.stay_id
    AND pv.charttime >= TIMESTAMP_SUB(cs.drug_start, INTERVAL 30 MINUTE)
    AND pv.charttime <  TIMESTAMP_ADD(cs.drug_start, INTERVAL 15 MINUTE)
  GROUP BY cs.subject_id, cs.stay_id, cs.drug_start, cs.drug_name
),
stable AS (
  SELECT t0.subject_id, t0.stay_id, t0.drug_start, t0.drug_name, t0.v0
  FROM t_zero t0 JOIN t_minus2 tm USING(subject_id, stay_id, drug_start, drug_name)
  WHERE tm.vm2 > 0 AND ABS(t0.v0 - tm.vm2)/tm.vm2 < 0.10
),
t1 AS (
  SELECT s.subject_id, s.stay_id, s.drug_start, s.drug_name, s.v0,
         AVG(pv.val) AS v1h
  FROM stable s JOIN pre_vitals pv ON pv.stay_id = s.stay_id
    AND pv.charttime >= TIMESTAMP_ADD(s.drug_start, INTERVAL 30 MINUTE)
    AND pv.charttime <  TIMESTAMP_ADD(s.drug_start, INTERVAL 90 MINUTE)
  GROUP BY s.subject_id, s.stay_id, s.drug_start, s.drug_name, s.v0
),
t2 AS (
  SELECT t.subject_id, t.stay_id, t.drug_start, t.drug_name, t.v0, t.v1h,
         AVG(pv.val) AS v2h
  FROM t1 t JOIN pre_vitals pv ON pv.stay_id = t.stay_id
    AND pv.charttime >= TIMESTAMP_ADD(t.drug_start, INTERVAL 90 MINUTE)
    AND pv.charttime <  TIMESTAMP_ADD(t.drug_start, INTERVAL 150 MINUTE)
  GROUP BY t.subject_id, t.stay_id, t.drug_start, t.drug_name, t.v0, t.v1h
),
-- Join with subgroup labels (stored as a VALUES table)
subgrp AS (
  SELECT s.stay_id,
         CASE WHEN ck.ckd   = 1 THEN 1 ELSE 0 END AS has_ckd,
         CASE WHEN dm.dm    = 1 THEN 1 ELSE 0 END AS has_diabetes,
         CASE WHEN ag.age65 = 1 THEN 1 ELSE 0 END AS age_ge65
  FROM (SELECT DISTINCT stay_id FROM t2) s
  LEFT JOIN (SELECT stay_id, MAX(has_ckd)      AS ckd  FROM `graduation-project-476214.project_dataset.patient_subgroups` GROUP BY stay_id) ck USING(stay_id)
  LEFT JOIN (SELECT stay_id, MAX(has_diabetes) AS dm   FROM `graduation-project-476214.project_dataset.patient_subgroups` GROUP BY stay_id) dm USING(stay_id)
  LEFT JOIN (SELECT stay_id, MAX(age_ge65)     AS age65 FROM `graduation-project-476214.project_dataset.patient_subgroups` GROUP BY stay_id) ag USING(stay_id)
)
SELECT
  t.drug_name,
  COALESCE(sg.has_ckd,     0) AS has_ckd,
  COALESCE(sg.has_diabetes,0) AS has_diabetes,
  COALESCE(sg.age_ge65,   0) AS age_ge65,
  COUNT(*) AS n_events,
  ROUND(AVG(t.v1h - t.v0), 3) AS mean_delta_{vital_name}_t1h,
  ROUND(AVG(t.v2h - t.v0), 3) AS mean_delta_{vital_name}_t2h,
  ROUND(STDDEV(t.v2h - t.v0),3) AS std_delta_{vital_name}_t2h
FROM t2 t
LEFT JOIN subgrp sg USING(stay_id)
GROUP BY t.drug_name, sg.has_ckd, sg.has_diabetes, sg.age_ge65
HAVING COUNT(*) >= {N_MIN}
ORDER BY t.drug_name, has_ckd, has_diabetes, age_ge65
"""

def upload_subgroups(client, subgroup_df):
    """Upload the patient subgroup table to BigQuery for use in the main query."""
    print("\nStep 2: Uploading patient subgroups to BigQuery...")
    table_id = "graduation-project-476214.project_dataset.patient_subgroups"
    job_config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    job = client.load_table_from_dataframe(subgroup_df, table_id, job_config=job_config)
    job.result()
    print(f"  -> Uploaded {len(subgroup_df):,} rows to {table_id}")

def run():
    client = bigquery.Client(project=PROJECT)

    # Step 1: Get patient subgroup labels
    subgroup_df = get_patient_subgroups(client)

    # Step 2: Upload subgroups to BigQuery
    upload_subgroups(client, subgroup_df)

    # Step 3: Run stratified ATE per vital
    all_results = []
    print("\nStep 3: Running subgroup-stratified ATE queries...")

    for vital, itemids in VITAL_ITEMIDS.items():
        print(f"  {vital}...")
        try:
            df = client.query(build_subgroup_ate_query(vital, itemids)).result().to_dataframe()
            if df.empty:
                print(f"    -> 0 results (skipping)")
                continue
            df["vital"] = vital
            all_results.append(df)
            print(f"    -> {len(df)} drug-subgroup combinations")
        except Exception as e:
            print(f"    ERROR: {e}")

    if not all_results:
        print("No subgroup ATE results extracted.")
        return

    # Step 4: Merge all vitals into one table
    print("\nStep 4: Merging vitals...")
    combined = None
    for df in all_results:
        v = df["vital"].iloc[0]
        keep = ["drug_name","has_ckd","has_diabetes","age_ge65","n_events",
                f"mean_delta_{v}_t1h", f"mean_delta_{v}_t2h", f"std_delta_{v}_t2h"]
        sub = df[keep]
        combined = sub if combined is None else combined.merge(
            sub.drop(columns=["n_events"]),
            on=["drug_name","has_ckd","has_diabetes","age_ge65"], how="outer"
        )

    # Step 5: Merge with Tier 1 fallback for missing cells
    print("Step 5: Applying Tier 1 fallback where n < 50...")
    tier1 = pd.read_csv(TIER1) if os.path.exists(TIER1) else None

    if tier1 is not None and combined is not None:
        for v in VITALS:
            t2h_col = f"mean_delta_{v}_t2h"
            if t2h_col not in combined.columns:
                combined[t2h_col] = np.nan
            # Fill NaN subgroup cells with Tier 1 value for that drug
            for drug in combined["drug_name"].unique():
                mask = (combined["drug_name"] == drug) & combined[t2h_col].isna()
                if mask.any():
                    t1_match = tier1[tier1["drug_name"].str.lower().str.contains(drug.lower(), na=False)]
                    if len(t1_match) > 0:
                        combined.loc[mask, t2h_col] = t1_match.iloc[0].get(f"delta_{v}_t2h", 0.0)

    combined.fillna(0.0, inplace=True)
    combined.to_csv(OUT_FILE, index=False)

    print(f"\nSaved: {OUT_FILE}")
    print(f"Total drug-subgroup rows: {len(combined)}")
    print("\nSample (Insulin across subgroups):")
    ins = combined[combined["drug_name"].str.contains("Insulin", na=False)]
    cols = ["drug_name","has_ckd","has_diabetes","age_ge65","n_events",
            "mean_delta_heart_rate_t2h","mean_delta_sbp_t2h","mean_delta_glucose_t2h"]
    available = [c for c in cols if c in ins.columns]
    print(ins[available].to_string(index=False))

if __name__ == "__main__":
    run()
