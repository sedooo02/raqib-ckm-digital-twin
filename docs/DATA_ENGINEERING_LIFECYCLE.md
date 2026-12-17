# Data Engineering Lifecycle & Medallion Architecture (RAQIB CKM Digital Twin)

This document maps the clinical data workflows in `data_engineering/` to **Joe Reis & Matt Housley's Data Engineering Lifecycle** (*Fundamentals of Data Engineering*) and the **Bronze → Silver → Gold Medallion Architecture**.

---

## 1. Medallion Layer Mapping

| Layer | Folder | Core Engineering Operations |
|---|---|---|
| **Bronze (Raw / Source-Aligned)** | `data_engineering/01_bronze_ingestion/` | SQL pushdown extraction from **MIMIC-IV v3.1 on Google BigQuery** (`hosp.*` & `icu.*`), batched `500`/`2,000`-ID API ingestion to prevent query limits, and raw ingestion of external pharmacological files (`TWOSIDES.csv` 4.3 GB, `drug-DDI.csv` 4.5M rows). |
| **Silver (Cleaned & Conformed)** | `data_engineering/02_silver_cleaning_ontology/` | Physiological range clamping (catching extreme chart typos like glucose `999,999` → `[30, 600]` and SpO2 `9.9M` → `[50, 100]`), °F→°C harmonization, deduplication via `ROW_NUMBER()`, comorbidity-stratified & `ffill`/`bfill` imputation, and entity resolution (free-text drugs → **RxNorm / PubChem CID → STITCH** IDs via chunked `50k`/`500k` streaming). |
| **Gold (Curated Feature & Label Marts)** | `data_engineering/03_gold_feature_marts/` & `04_clinical_risk_crs_cox/` | 42-feature anti-leakage static matrix (`MAP`, `pulse_pressure`, `shock_index`, `egfr_stage`, `ckm_stage`, `renal_composite`), 480K-row 48h temporal feature grids (`4h` rolling mean/max/std, velocity `delta`, `lag_1`), **Cox + Youden CRS** labels, causal priors (`GES` + `DoWhy`), and 8-cell stratified subgroup ATE tables. |
| **Data Quality & Governance** | `data_engineering/05_data_quality/` | Vocabulary coverage checks, outlier audits, collinearity diagnostics, patient-synchronized train/val/test splitting, and explicit per-target anti-leakage feature exclusion contracts. |

---

## 2. Joe Reis Data Engineering Lifecycle

1. **Generation:** MIMIC-IV v3.1 relational EHR & ICU telemetry tables (`chartevents`, `labevents`, `inputevents`, `prescriptions`, `diagnoses_icd`, `procedures_icd`, `emar`), TWOSIDES/drug-DDI databases, PubChem REST API, and live IoT streams (ESP32/MAX30102 & FreeStyle Libre 2 CGM via xDrip+).
2. **Storage:** Google BigQuery (`physionet-data.mimiciv_3_1_*` + custom staging dataset `project_dataset`), local/cloud analytical files, and Firebase Realtime Database + Redis cache for low-latency clinical serving.
3. **Ingestion:**
   - **ELT SQL Pushdown:** Multi-CTE BigQuery SQL handling `ROW_NUMBER()` deduplication, `UNNEST(GENERATE_ARRAY(1, 48))` hourly grid generation, and temporal anti-joins (`NOT EXISTS`) server-side.
   - **Batched API Extraction & Out-of-Core Streaming:** Chunked BigQuery fetches (`500`/`2,000` IDs) and Pandas chunked disk readers (`chunksize=50,000` / `500,000`) to process 4.3 GB files within tight RAM budgets.
   - **Bi-Directional Cloud Write-Back:** Uploading subgroup labels back into BigQuery (`load_table_from_dataframe`, `WRITE_TRUNCATE`) for server-side stratified ATE joins.
4. **Transformation:** Physiological validation, modality-aware imputation, drug entity resolution, clinical feature engineering, survival analysis labeling (Cox regression on `n = 8,650` survivors), and causal matrix estimation (`joblib` multiprocessing + `int8` downcasting).
5. **Serving:** Unified `DigitalTwinPredictor` inference layer (`serving_and_simulation/inference.py`) and 3-Tier PK/PD treatment simulator (`simulation_engine.py`) deployed behind Dockerized FastAPI + Redis + Nginx on Microsoft Azure, synced with Firebase to a Flutter CDSS app.
