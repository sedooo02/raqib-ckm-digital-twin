-- ============================================================
-- Extract Mortality + LOS for Cox Regression
-- Pulls hospital_expire_flag and length of stay for the exact
-- 10,000 CKM patients already saved in mimic_digital_twin_cleaned.csv
-- 
-- HOW TO USE:
-- 1. Open BigQuery Console at console.cloud.google.com/bigquery
-- 2. Paste this entire query
-- 3. Click RUN
-- 4. Click SAVE RESULTS → Download as CSV
-- 5. Save the file as: cox_mortality_data.csv
--    in the same folder as your Python scripts
-- ============================================================

SELECT
    icu.subject_id,
    icu.hadm_id,
    icu.stay_id,

    -- Did the patient die in hospital? (1 = died, 0 = survived)
    a.hospital_expire_flag,

    -- How long was the ICU stay in days? (Survival Time for Cox Regression)
    ROUND(DATETIME_DIFF(icu.outtime, icu.intime, MINUTE) / 60.0 / 24.0, 2) AS icu_los_days,

    -- How long was the hospital stay overall?
    ROUND(DATE_DIFF(a.dischtime, a.admittime, DAY), 0) AS hospital_los_days,

    -- Comorbidity flags (predictors for Cox model)
    MAX(CASE WHEN LOWER(d.long_title) LIKE '%diabetes%' THEN 1 ELSE 0 END) AS has_diabetes,
    MAX(CASE WHEN LOWER(d.long_title) LIKE '%hypertension%' THEN 1 ELSE 0 END) AS has_hypertension,
    MAX(CASE WHEN LOWER(d.long_title) LIKE '%chronic kidney%' 
             OR LOWER(d.long_title) LIKE '%end stage renal%' THEN 1 ELSE 0 END) AS has_ckd,
    MAX(CASE WHEN LOWER(d.long_title) LIKE '%anemia%' THEN 1 ELSE 0 END) AS is_anemic,

    -- Dialysis (treatment intensity predictor)
    MAX(CASE WHEN LOWER(pr.long_title) LIKE '%dialysis%' 
             OR LOWER(pr.long_title) LIKE '%renal replacement%' THEN 1 ELSE 0 END) AS on_dialysis,

    -- Insulin (treatment intensity predictor)
    MAX(CASE WHEN LOWER(rx.drug) LIKE '%insulin%' 
             AND LOWER(rx.drug) NOT LIKE '%syringe%'
             AND LOWER(rx.drug) NOT LIKE '%pump%' THEN 1 ELSE 0 END) AS on_insulin

FROM `physionet-data.mimiciv_3_1_icu.icustays` icu

-- Join admissions to get hospital_expire_flag
JOIN `physionet-data.mimiciv_3_1_hosp.admissions` a
    ON icu.hadm_id = a.hadm_id

-- Join diagnoses for comorbidities
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` diag
    ON icu.subject_id = diag.subject_id
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses` d
    ON diag.icd_code = d.icd_code AND diag.icd_version = d.icd_version

-- Join procedures for dialysis
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.procedures_icd` proc
    ON icu.hadm_id = proc.hadm_id
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_procedures` pr
    ON proc.icd_code = pr.icd_code AND proc.icd_version = pr.icd_version

-- Join prescriptions for insulin
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.prescriptions` rx
    ON icu.hadm_id = rx.hadm_id

-- FILTER: Only the CKM patients (Diabetes OR Hypertension OR CKD)
WHERE icu.subject_id IN (
    SELECT DISTINCT diag2.subject_id
    FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` diag2
    JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses` d2
        ON diag2.icd_code = d2.icd_code AND diag2.icd_version = d2.icd_version
    WHERE LOWER(d2.long_title) LIKE '%diabetes%'
       OR LOWER(d2.long_title) LIKE '%hypertension%'
       OR LOWER(d2.long_title) LIKE '%chronic kidney%'
       OR LOWER(d2.long_title) LIKE '%end stage renal%'
)

-- Only ICU stays >= 48 hours (same filter as your original extraction)
AND DATETIME_DIFF(icu.outtime, icu.intime, HOUR) >= 48

-- Only valid discharge/death data
AND a.dischtime IS NOT NULL

GROUP BY
    icu.subject_id, icu.hadm_id, icu.stay_id,
    a.hospital_expire_flag, icu.outtime, icu.intime,
    a.dischtime, a.admittime

-- Cap at 15,000 rows (more than enough for 10k patients)
LIMIT 15000;
