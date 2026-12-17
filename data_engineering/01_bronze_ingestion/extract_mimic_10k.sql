-- Extract Comprehensive 10k Dataset V6
-- Changes: 
-- 1. Add patient_weight_kg (Last valid weight).
-- 2. Add weight_count (for analytics).
-- 3. Base Logic: V5 (HR>=20, BP > 0, Temp < 50 fixed).

BEGIN

-- 1. Create Temporary Table for the Target Cohort
CREATE TEMP TABLE ChosenCohort AS
WITH TargetDiagnoses AS (
    SELECT icd_code, icd_version, long_title
    FROM `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses`
    WHERE LOWER(long_title) LIKE '%diabetes%'
       OR LOWER(long_title) LIKE '%hypertension%'
       OR LOWER(long_title) LIKE '%chronic kidney%' 
       OR LOWER(long_title) LIKE '%end stage renal%'
),
ComorbidityCohort AS (
    SELECT DISTINCT icu.subject_id, icu.stay_id, icu.hadm_id, icu.outtime, icu.intime
    FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` diag
    JOIN TargetDiagnoses td ON diag.icd_code = td.icd_code AND diag.icd_version = td.icd_version
    JOIN `physionet-data.mimiciv_3_1_icu.icustays` icu ON diag.subject_id = icu.subject_id
    WHERE DATETIME_DIFF(icu.outtime, icu.intime, HOUR) >= 48 -- Stay Duration >= 48h
),
LatestStays AS (
    SELECT 
        subject_id, stay_id, hadm_id, outtime, intime,
        ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY outtime DESC) as stay_rn
    FROM ComorbidityCohort
),
UniqueCohort AS (
    SELECT subject_id, stay_id, hadm_id, outtime, intime
    FROM LatestStays 
    WHERE stay_rn = 1
),
VitalCounts AS (
    SELECT 
        ce.stay_id,
        COUNT(CASE WHEN itemid = 220045 THEN 1 END) as hr_count,
        COUNT(CASE WHEN itemid IN (220179, 220050) THEN 1 END) as sbp_count,
        COUNT(CASE WHEN itemid = 220210 THEN 1 END) as rr_count
    FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
    JOIN UniqueCohort uc ON ce.stay_id = uc.stay_id
    WHERE ce.itemid IN (220045, 220179, 220050, 220210)
    GROUP BY ce.stay_id
),
FilteredCohort AS (
    SELECT 
        uc.*,
        vc.hr_count, vc.sbp_count, vc.rr_count,
        DATETIME_DIFF(uc.outtime, uc.intime, HOUR) as stay_duration_hours
    FROM UniqueCohort uc
    JOIN VitalCounts vc ON uc.stay_id = vc.stay_id
    WHERE vc.hr_count >= 5 AND vc.sbp_count >= 5 AND vc.rr_count >= 5
),
OrderedVitals AS (
    SELECT 
        ce.stay_id, itemid, valuenum,
        ROW_NUMBER() OVER (PARTITION BY ce.stay_id, itemid ORDER BY charttime DESC) as rn
    FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
    JOIN FilteredCohort fc ON ce.stay_id = fc.stay_id
    WHERE ce.itemid IN (
        220210, 220277, 220179, 220050, 220045, 223762, 223761, 223900, 223901, 220739, 223834
    )
    AND ce.valuenum IS NOT NULL
),
NEWS_Components AS (
    SELECT
        stay_id,
        MAX(CASE WHEN itemid = 220210 THEN valuenum END) as rr,
        MAX(CASE WHEN itemid = 220277 THEN valuenum END) as spo2,
        MAX(CASE WHEN itemid IN (220179, 220050) THEN valuenum END) as sbp,
        MAX(CASE WHEN itemid = 220045 THEN valuenum END) as hr,
        MAX(CASE WHEN itemid = 223762 THEN valuenum WHEN itemid = 223761 THEN (valuenum - 32) * 5/9 END) as temp_c,
        COALESCE(MAX(CASE WHEN itemid = 223900 THEN valuenum END), 5) + 
        COALESCE(MAX(CASE WHEN itemid = 223901 THEN valuenum END), 6) + 
        COALESCE(MAX(CASE WHEN itemid = 220739 THEN valuenum END), 4) as gcs_total,
        MAX(CASE WHEN itemid = 223834 AND valuenum > 0 THEN 1 ELSE 0 END) as on_o2
    FROM OrderedVitals 
    WHERE rn = 1
    GROUP BY stay_id
),
NEWS_Scored AS (
    SELECT
        stay_id,
        (
            CASE WHEN rr <= 8 THEN 3 WHEN rr BETWEEN 9 AND 11 THEN 1 WHEN rr BETWEEN 12 AND 20 THEN 0 WHEN rr BETWEEN 21 AND 24 THEN 2 WHEN rr >= 25 THEN 3 ELSE 0 END +
            CASE WHEN spo2 <= 91 THEN 3 WHEN spo2 BETWEEN 92 AND 93 THEN 2 WHEN spo2 BETWEEN 94 AND 95 THEN 1 WHEN spo2 >= 96 THEN 0 ELSE 0 END +
            CASE WHEN on_o2 = 1 THEN 2 ELSE 0 END +
            CASE WHEN sbp <= 90 THEN 3 WHEN sbp BETWEEN 91 AND 100 THEN 2 WHEN sbp BETWEEN 101 AND 110 THEN 1 WHEN sbp BETWEEN 111 AND 219 THEN 0 WHEN sbp >= 220 THEN 3 ELSE 0 END +
            CASE WHEN hr <= 40 THEN 3 WHEN hr BETWEEN 41 AND 50 THEN 1 WHEN hr BETWEEN 51 AND 90 THEN 0 WHEN hr BETWEEN 91 AND 110 THEN 1 WHEN hr BETWEEN 111 AND 130 THEN 2 WHEN hr >= 131 THEN 3 ELSE 0 END +
            CASE WHEN gcs_total < 15 THEN 3 ELSE 0 END +
            CASE WHEN temp_c <= 35.0 THEN 3 WHEN temp_c BETWEEN 35.1 AND 36.0 THEN 1 WHEN temp_c BETWEEN 36.1 AND 38.0 THEN 0 WHEN temp_c BETWEEN 38.1 AND 39.0 THEN 1 WHEN temp_c >= 39.1 THEN 2 ELSE 0 END
        ) as final_news2_score
    FROM NEWS_Components
    WHERE rr IS NOT NULL AND spo2 IS NOT NULL AND sbp IS NOT NULL AND hr IS NOT NULL AND temp_c IS NOT NULL
),
RiskCategorized AS (
    SELECT 
        stay_id, final_news2_score,
        CASE 
            WHEN final_news2_score BETWEEN 0 AND 4 THEN 'Low Risk'
            WHEN final_news2_score BETWEEN 5 AND 6 THEN 'Medium Risk'
            WHEN final_news2_score >= 7 THEN 'High Risk'
        END as risk_level,
        CASE 
            WHEN final_news2_score BETWEEN 0 AND 4 THEN 0
            WHEN final_news2_score BETWEEN 5 AND 6 THEN 1
            WHEN final_news2_score >= 7 THEN 2
        END as risk_label
    FROM NEWS_Scored
),
StratifiedSelection AS (
    (SELECT stay_id, final_news2_score, risk_level, risk_label FROM RiskCategorized WHERE risk_label = 0 ORDER BY rand() LIMIT 5000)
    UNION ALL
    (SELECT stay_id, final_news2_score, risk_level, risk_label FROM RiskCategorized WHERE risk_label = 1 ORDER BY rand() LIMIT 2500)
    UNION ALL
    (SELECT stay_id, final_news2_score, risk_level, risk_label FROM RiskCategorized WHERE risk_label = 2 ORDER BY rand() LIMIT 2500)
)
SELECT 
    s.stay_id, s.final_news2_score, s.risk_level, s.risk_label, 
    c.subject_id, c.hadm_id, 
    c.hr_count, c.sbp_count, c.rr_count, c.stay_duration_hours,
    c.outtime
FROM StratifiedSelection s JOIN FilteredCohort c ON s.stay_id = c.stay_id;


-- 2. Final Selection
SELECT
    cs.subject_id, cs.hadm_id, cs.stay_id,
    a.gender, a.anchor_age as age, a.admittime, a.admission_type, a.admission_location, a.discharge_location,
    d.has_diabetes, d.has_hypertension, d.has_ckd, d.total_disease_count, d.diagnosed_diseases,
    
    -- Labs
    l.lab_creatinine, l.lab_bun, l.lab_potassium, l.lab_sodium, l.lab_hemoglobin, l.lab_albumin,
    
    -- eGFR
    CASE
        WHEN a.gender = 'F' THEN
            142 * POW(LEAST(GREATEST(l.lab_creatinine, 0.1)/0.7, 1), -0.241) * POW(GREATEST(GREATEST(l.lab_creatinine, 0.1)/0.7, 1), -1.200) * POW(0.9938, a.anchor_age) * 1.012
        ELSE -- Male
            142 * POW(LEAST(GREATEST(l.lab_creatinine, 0.1)/0.9, 1), -0.302) * POW(GREATEST(GREATEST(l.lab_creatinine, 0.1)/0.9, 1), -1.200) * POW(0.9938, a.anchor_age)
    END as calc_egfr,

    -- History Labs
    hl.lab_hba1c, hl.lab_ldl, hl.lab_hdl,

    -- Vitals (Cleaned > 0, HR >= 20)
    v.vital_heart_rate, v.vital_respiratory_rate, v.vital_sbp, v.vital_dbp, v.vital_temperature_c, 
    v.vital_spo2,
    v.vital_blood_glucose,
    v.patient_weight_kg, -- ADDED
    v.weight_count, -- ADDED (Meta)
    
    -- Meds
    COALESCE(m.on_insulin, 0) as on_insulin,
    COALESCE(m.on_oral_hypoglycemic, 0) as on_oral_hypoglycemic,
    COALESCE(m.on_ace_arb, 0) as on_ace_arb,
    COALESCE(m.on_beta_blocker, 0) as on_beta_blocker,
    COALESCE(m.on_diuretic, 0) as on_diuretic,
    COALESCE(m.on_statin, 0) as on_statin,
    COALESCE(m.on_anticoagulant, 0) as on_anticoagulant,
    COALESCE(dia.on_dialysis, 0) as on_dialysis,
    
    -- Risk
    cs.final_news2_score,
    cs.risk_level,
    cs.risk_label

FROM ChosenCohort cs
LEFT JOIN (
    SELECT 
        p.subject_id, a.hadm_id, 
        p.gender, p.anchor_age, 
        a.admittime, a.admission_type, a.admission_location, a.discharge_location
    FROM `physionet-data.mimiciv_3_1_hosp.patients` p
    JOIN `physionet-data.mimiciv_3_1_hosp.admissions` a ON p.subject_id = a.subject_id
) a ON cs.hadm_id = a.hadm_id
LEFT JOIN (
    SELECT 
        diag.subject_id,
        MAX(CASE WHEN LOWER(td.long_title) LIKE '%diabetes%' THEN 1 ELSE 0 END) as has_diabetes,
        MAX(CASE WHEN LOWER(td.long_title) LIKE '%hypertension%' THEN 1 ELSE 0 END) as has_hypertension,
        MAX(CASE WHEN LOWER(td.long_title) LIKE '%chronic kidney%' OR LOWER(td.long_title) LIKE '%end stage renal%' THEN 1 ELSE 0 END) as has_ckd,
        COUNT(DISTINCT diag.icd_code) as total_disease_count,
        STRING_AGG(DISTINCT td.long_title, '; ') as diagnosed_diseases 
    FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` diag
    JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses` td ON diag.icd_code = td.icd_code AND diag.icd_version = td.icd_version
    WHERE LOWER(td.long_title) LIKE '%diabetes%' 
       OR LOWER(td.long_title) LIKE '%hypertension%' 
       OR LOWER(td.long_title) LIKE '%chronic kidney%' 
       OR LOWER(td.long_title) LIKE '%end stage renal%'
    GROUP BY diag.subject_id
) d ON cs.subject_id = d.subject_id
LEFT JOIN (
    WITH LastLabs AS (
    SELECT 
        le.hadm_id, itemid, valuenum,
        ROW_NUMBER() OVER (PARTITION BY le.hadm_id, itemid ORDER BY le.charttime DESC) as rn
    FROM `physionet-data.mimiciv_3_1_hosp.labevents` le
    WHERE le.itemid IN (51006, 50912, 50971, 50983, 51222, 50862)
    )
    SELECT
        hadm_id,
        MAX(CASE WHEN itemid = 51006 THEN valuenum END) as lab_bun,
        MAX(CASE WHEN itemid = 50912 THEN valuenum END) as lab_creatinine,
        MAX(CASE WHEN itemid = 50971 THEN valuenum END) as lab_potassium,
        MAX(CASE WHEN itemid = 50983 THEN valuenum END) as lab_sodium,
        MAX(CASE WHEN itemid = 51222 THEN valuenum END) as lab_hemoglobin,
        MAX(CASE WHEN itemid = 50862 THEN valuenum END) as lab_albumin
    FROM LastLabs WHERE rn = 1 GROUP BY hadm_id
) l ON cs.hadm_id = l.hadm_id
LEFT JOIN (
    WITH RankedLabs AS (
    SELECT
        le.subject_id,
        le.itemid,
        le.valuenum,
        ROW_NUMBER() OVER (PARTITION BY le.subject_id, le.itemid ORDER BY le.charttime DESC) as rn
    FROM `physionet-data.mimiciv_3_1_hosp.labevents` le
    JOIN ChosenCohort cc ON le.subject_id = cc.subject_id
    WHERE le.itemid IN (50852, 52638, 50904)
      AND le.charttime <= cc.outtime
      AND le.valuenum IS NOT NULL
    )
    SELECT
        subject_id,
        MAX(CASE WHEN itemid = 50852 THEN valuenum END) as lab_hba1c,
        MAX(CASE WHEN itemid = 52638 THEN valuenum END) as lab_ldl,
        MAX(CASE WHEN itemid = 50904 THEN valuenum END) as lab_hdl
    FROM RankedLabs WHERE rn = 1 GROUP BY subject_id
) hl ON cs.subject_id = hl.subject_id
LEFT JOIN (
    -- LastVitals with V5 CLEANING (HR>=20, BP > 0) + WEIGHT
    WITH LastVitals AS (
    SELECT 
        ce.stay_id, ce.itemid, ce.valuenum,
        ROW_NUMBER() OVER (PARTITION BY ce.stay_id, ce.itemid ORDER BY ce.charttime DESC) as rn
    FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
    WHERE ce.itemid IN (220045, 220210, 220179, 220050, 220180, 220051, 223762, 223761, 220621, 225664, 226537, 220277, 224639, 226512)
    ),
    WeightStats AS (
         SELECT stay_id, COUNT(*) as w_count 
         FROM `physionet-data.mimiciv_3_1_icu.chartevents`
         WHERE itemid IN (224639, 226512)
         GROUP BY stay_id
    )
    SELECT
        lv.stay_id,
        -- HR: Filter >= 20
        MAX(CASE WHEN itemid = 220045 AND valuenum >= 20 THEN valuenum END) as vital_heart_rate,
        MAX(CASE WHEN itemid = 220210 THEN valuenum END) as vital_respiratory_rate,
        -- SBP/DBP: Filter > 0 (V5)
        MAX(CASE WHEN itemid IN (220179, 220050) AND valuenum > 0 THEN valuenum END) as vital_sbp,
        MAX(CASE WHEN itemid IN (220180, 220051) AND valuenum > 0 THEN valuenum END) as vital_dbp,
        
        MAX(CASE WHEN itemid = 220277 THEN valuenum END) as vital_spo2, 

        -- Temp Fix
        MAX(CASE 
            WHEN itemid = 223762 THEN (CASE WHEN valuenum > 50 THEN (valuenum - 32) * 5/9 ELSE valuenum END)
            WHEN itemid = 223761 THEN (valuenum - 32) * 5/9 
            END) as vital_temperature_c,
        MAX(CASE WHEN itemid IN (220621, 225664, 226537) THEN valuenum END) as vital_blood_glucose,
        
        -- Weight (Use standard or admission)
        MAX(CASE WHEN itemid IN (224639, 226512) THEN valuenum END) as patient_weight_kg,
        MAX(ws.w_count) as weight_count

    FROM LastVitals lv
    LEFT JOIN WeightStats ws ON lv.stay_id = ws.stay_id
    WHERE rn = 1 
    GROUP BY lv.stay_id
) v ON cs.stay_id = v.stay_id
LEFT JOIN (
    SELECT
        p.hadm_id,
        MAX(CASE 
            WHEN (LOWER(drug) LIKE '%insulin%' OR LOWER(drug) LIKE '%humalog%' OR LOWER(drug) LIKE '%lantus%' OR LOWER(drug) LIKE '%novolog%')
              AND LOWER(drug) NOT LIKE '%syringe%'
              AND LOWER(drug) NOT LIKE '%pump%'
              AND LOWER(drug) NOT LIKE '%needle%'
            THEN 1 ELSE 0 END) as on_insulin,
        MAX(CASE WHEN LOWER(drug) LIKE '%metformin%' OR LOWER(drug) LIKE '%glipizide%' OR LOWER(drug) LIKE '%glyburide%' THEN 1 ELSE 0 END) as on_oral_hypoglycemic,
        MAX(CASE WHEN LOWER(drug) LIKE '%lisinopril%' OR LOWER(drug) LIKE '%losartan%' OR LOWER(drug) LIKE '%valsartan%' OR LOWER(drug) LIKE '%enalapril%' THEN 1 ELSE 0 END) as on_ace_arb,
        MAX(CASE WHEN LOWER(drug) LIKE '%metoprolol%' OR LOWER(drug) LIKE '%atenolol%' OR LOWER(drug) LIKE '%carvedilol%' OR LOWER(drug) LIKE '%labetalol%' THEN 1 ELSE 0 END) as on_beta_blocker,
        MAX(CASE WHEN LOWER(drug) LIKE '%furosemide%' OR LOWER(drug) LIKE '%lasix%' OR LOWER(drug) LIKE '%hydrochlorothiazide%' THEN 1 ELSE 0 END) as on_diuretic,
        MAX(CASE WHEN LOWER(drug) LIKE '%atorvastatin%' OR LOWER(drug) LIKE '%simvastatin%' OR LOWER(drug) LIKE '%rosuvastatin%' THEN 1 ELSE 0 END) as on_statin,
        MAX(CASE WHEN LOWER(drug) LIKE '%heparin%' OR LOWER(drug) LIKE '%warfarin%' OR LOWER(drug) LIKE '%enoxaparin%' THEN 1 ELSE 0 END) as on_anticoagulant
    FROM `physionet-data.mimiciv_3_1_hosp.prescriptions` p
    GROUP BY p.hadm_id
) m ON cs.hadm_id = m.hadm_id
LEFT JOIN (
    SELECT
        p.hadm_id,
        1 as on_dialysis
    FROM `physionet-data.mimiciv_3_1_hosp.procedures_icd` p
    JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_procedures` dp ON p.icd_code = dp.icd_code AND p.icd_version = dp.icd_version
    WHERE LOWER(dp.long_title) LIKE '%dialysis%' OR LOWER(dp.long_title) LIKE '%renal replacement%'
    GROUP BY p.hadm_id
) dia ON cs.hadm_id = dia.hadm_id;

END;
