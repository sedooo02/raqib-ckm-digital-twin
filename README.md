<div align="center">

# RAQIB — Clinical AI & Digital Twin Platform for Cardio-Kidney-Metabolic (CKM) Syndrome

**End-to-End Healthcare Data Engineering, Survival-Derived Risk Stratification, Multi-Modal Deep Learning, Causal Medication Safety, and Personalized "What-If" Treatment Simulation**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiLSTM%20%7C%20GRU%20%7C%20CafeMed-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost & CatBoost](https://img.shields.io/badge/XGBoost%20%7C%20CatBoost-0.958--0.991%20AUC-189AB4?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![BigQuery](https://img.shields.io/badge/Google%20BigQuery-Bronze--Silver--Gold%20ELT-4285F4?style=for-the-badge&logo=googlebigquery&logoColor=white)](https://cloud.google.com/bigquery)
[![Azure & FastAPI](https://img.shields.io/badge/FastAPI%20%7C%20Docker-Azure%20%26%20Firebase-0078D4?style=for-the-badge&logo=microsoftazure&logoColor=white)](https://fastapi.tiangolo.com/)
[![Grade](https://img.shields.io/badge/Graduation%20Project-A%2B%20(Excellent)-2EA44F?style=for-the-badge)](#)

*Built on **MIMIC-IV v3.1** (**10,000 ICU CKM stays / 480,000 hourly vital records**, **65,056 multi-visit patients**, and **4.3 GB TWOSIDES** drug-interaction data)*

**Lead AI / Data Engineer & Team Leader:** [Muhammad Sayed](https://www.linkedin.com/in/muhammad-sayed2002) ([@sedooo02](https://github.com/sedooo02))  
B.Sc. Communication & Electronics Engineering (GPA 3.5 / 4.0) — Canadian International College (CIC)

</div>

---

## Key Highlights at a Glance

| Snapshot Risk (XGBoost) | Cross-Organ CKM Diagnosis (CatBoost) | Early Trajectory (PyTorch BiLSTM) | Causal Drug Safety (CafeMed) |
| :---: | :---: | :---: | :---: |
| **`0.958` Test AUC**<br>`91.1%` Acc · `0.803` F1<br>Overfitting gap `0.0001` | **`0.991` DM · `0.955` HTN · `0.987` CKD**<br>Strict direct-biomarker ablation<br>`98.9–99.7%` Complication AUPRC | **`92.1%` Accuracy (48h)**<br>**`90.7%`** at just **12h** (GRU)<br>`92%` Critical Recall | **`< 0.0035` DDI Rate**<br>**`>20×` safer** than baseline<br>**`98.6%` Zero-DDI** on 10K bridge |

---

## System Architecture (End-to-End Clinical AI & Data Lifecycle)

```mermaid
flowchart LR
    subgraph Sources["1. Clinical & IoT Sources"]
        BQ[("MIMIC-IV v3.1<br/>Google BigQuery<br/>hosp.* & icu.*")]
        DDI[("TWOSIDES 4.3 GB<br/>drug-DDI 4.5M rows<br/>PubChem REST & DrugBank")]
        IOT["Live IoT Telemetry<br/>ESP32/MAX30102 +<br/>Libre 2 CGM (xDrip+)"]
    end

    subgraph DE["2. Medallion Data Engineering"]
        B["Bronze<br/>BigQuery ELT SQL Pushdown<br/>& Batched API Ingestion"]
        S["Silver<br/>Physiological Clamping,<br/>ffill/Groupwise Imputation,<br/>RxNorm/STITCH Resolution"]
        G["Gold Feature & Label Marts<br/>42 Anti-Leakage Features,<br/>480K Hourly Grids, Cox/Youden CRS,<br/>Causal Priors & Subgroup ATE"]
    end

    subgraph AI["3. Multi-Modal Clinical AI Engine"]
        M1["Snapshot Risk & XAI<br/>XGBoost + SMOTE (0.958 AUC)<br/>SHAP Organ Attribution"]
        M2["Cross-Organ Diagnosis<br/>CatBoost Ablation (0.95–0.99 AUC)<br/>DKD & Adv-CKD (99% AUPRC)"]
        M3["PyTorch Temporal Suite<br/>BiLSTM Trajectory (92.1%)<br/>Multi-Head GRU Anomaly (82.7%)<br/>Seq2Seq GRU 6h Forecast + MC-Dropout"]
        M4["Treatment Intelligence<br/>Causal CafeMed (98.6% DDI-Safe)<br/>3-Tier PK/PD 'What-If' Simulator"]
    end

    subgraph Serving["4. Production Cloud Serving"]
        API["DigitalTwinPredictor API<br/>Dockerized FastAPI + Redis + Nginx<br/>Microsoft Azure & Firebase → Flutter CDSS"]
    end

    BQ --> B
    DDI --> B
    B --> S --> G
    G --> M1 & M2 & M3 & M4
    IOT --> API
    M1 & M2 & M3 & M4 --> API
```

---

## Complete AI & Modeling Architecture (7 Clinical Modules)

### 1. Evidence-Based Composite Risk Score (Cox Regression + Youden ROC)
Instead of arbitrary heuristic risk scores, ground-truth risk labels were statistically derived and externally validated (full mathematical walkthrough in [docs/crs_methodology_walkthrough.md](docs/crs_methodology_walkthrough.md)):

$$\text{CRS} = 0.714 \times S_{\text{NEWS2}} + 0.286 \times S_{\text{CKM\_Stage}}$$

- **Orthogonal Clinical Signals (`r = 0.0052`):** Combines acute bedside physiology (`S_NEWS2`, Royal College of Physicians 2017) with chronic multi-organ CKM burden (`S_CKM_Stage`, AHA JACC 2023 Stages 0–4).
- **Competing-Risks-Corrected Cox Regression (`n = 8,650` survivors):** Fitted multivariate Cox proportional hazards on ICU Length of Stay after excluding 1,350 deaths (so rapid death is never mistaken for rapid recovery). Both components achieved `p < 0.0001` (`HR = 0.9848` for NEWS2, `HR = 0.9939` for CKM Stage; 4,325 events per predictor → zero overfitting).
- **Sensitivity Check:** Rounding weights from `71.4 / 28.6` to `70 / 30` produced **100% identical labels** across all 10,000 patients (`60 / 40` retained `98.5%` agreement).
- **Independent Mortality Threshold (`CRS ≥ 39.3`):** Derived via **Youden Index** on in-hospital mortality (`80/20` stratified split). Held-out test validation (`n = 2,000`): **`AUC = 0.9047`**, Sensitivity `81.1%`, Specificity `84.9%`, separating Critical (`45.4%` mortality) from Stable (`3.7%`) by **`12.4×`**.

---

### 2. Snapshot Risk Classification (5-Model Benchmark + Anti-Leakage + SMOTE)
- **Strict Anti-Leakage Governance:** Uses **42 raw clinical features** (5 raw vitals, 7 haemodynamics including MAP, pulse pressure, and Allgöwer shock index, 9 labs, CKM/eGFR stages, 8 medication/dialysis flags, demographics). Explicitly **excludes `final_news2_score`** and window-aggregated vital trends so models learn clinical physiology instead of memorizing the CRS formula.
- **Benchmark Results (`80/20` split, 5-fold CV — [`ai_models/train_risk_snapshot_v3.py`](ai_models/train_risk_snapshot_v3.py)):**

| Model | 5-Fold CV AUC | Test AUC | Accuracy | F1 Score | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9080 | 0.9038 | 84.7% | 0.707 | 78.2% | 86.7% |
| Random Forest | 0.9388 | 0.9395 | 87.0% | 0.746 | 80.9% | 88.9% |
| LightGBM | 0.9573 | 0.9572 | 89.9% | 0.795 | 83.3% | 91.9% |
| CatBoost | 0.9601 | 0.9581 | 88.6% | 0.777 | 84.5% | 89.8% |
| **XGBoost (Baseline)** | **0.9582** | **0.9583** | **89.6%** | **0.789** | **82.6%** | **91.7%** |
| **XGBoost + SMOTE (thr = 0.50)** | — | **0.9577** | **91.1%** | **0.803** | **76.7%** | **95.6%** |

---

### 3. Cross-Organ CKM Triad & Complications Diagnosis (Feature Ablation — CatBoost)
To prove the models learn genuine **cross-system CKM pathophysiology** rather than trivial lab lookups, all direct diagnostic biomarkers were stripped per target ([`ai_models/train_diagnosis_snapshot_v2.py`](ai_models/train_diagnosis_snapshot_v2.py), Youden-optimal thresholds):

| Target Condition | Direct Features Excluded (Ablation) | Features Used | AUC-ROC | AUPRC | Accuracy | Sensitivity | Specificity | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Diabetes** | Glucose, HbA1c, insulin, oral hypoglycemics | 59 | **0.9906** | **98.9%** | **94.8%** | 95.9% | 93.8% | 92.9% | **0.944** |
| **Hypertension** | SBP, DBP, MAP, pulse pressure, ACE/ARB | 50 | **0.9547** | **98.7%** | **86.6%** | 85.6% | 90.6% | **97.2%** | **0.910** |
| **Chronic Kidney Disease** | eGFR, creatinine, BUN, dialysis, renal composite | 55 | **0.9872** | **97.6%** | **94.6%** | 94.6% | 94.6% | 90.1% | **0.923** |

**CKM Multi-Organ Complications (ICD-verified):**
- **Diabetic Kidney Disease:** **`99.7%` AUPRC** (`0.992` F1)
- **Advanced CKD (Stage 4–5 / ESRD):** **`98.9%` AUPRC** (`0.975` F1)

---

### 4. Explainable AI — SHAP Subsystem Driver Attribution
Per-patient SHAP values (`n = 3,000`, [`ai_models/compute_drivers.py`](ai_models/compute_drivers.py)) are aggregated into clinical organ subsystems so physicians immediately see *which organ* is driving risk:
- **Cardiovascular:** `34.2%` average share — **primary driver in `65.4%` of patients**
- **Renal:** `28.0%` average share — primary driver in `20.3%`
- **Metabolic:** `27.6%` average share — primary driver in `14.4%`
- **General:** `10.2%` average share
- **Top XGBoost Predictors:** `egfr_stage` (`38.4%`) + `ckm_stage` (`17.6%`) = **`56%` chronic signal**, combined with acute vitals (`SpO2` `6.4%`, `Resp Rate` `5.2%`, `on_dialysis` `2.1%`, `SBP` `2.1%`, `shock_index` `2.0%`).

| Global Risk SHAP Drivers | Organ Subsystem Attribution (`n = 3,000`) |
| :---: | :---: |
| ![Risk SHAP](assets/fig4_2_risk_shap.png) | ![Driver Analysis](assets/fig4_3_driver_analysis.png) |

| Diabetes Ablation SHAP | Hypertension Ablation SHAP | CKD Ablation SHAP |
| :---: | :---: | :---: |
| ![Diabetes SHAP](assets/fig4_4_diabetes_shap.png) | ![Hypertension SHAP](assets/fig4_5_hypertension_shap.png) | ![CKD SHAP](assets/fig4_6_ckd_shap.png) |

---

### 5. PyTorch Deep Learning Time-Series Suite (48-Hour ICU Vitals)

#### A. Multi-Modal Risk Trajectory (`BiLSTM / GRU + Static MLP Fusion`)
Fuses temporal vital-sign encoders with a static patient-context MLP ([`ai_models/train_risk_trajectory_v2.py`](ai_models/train_risk_trajectory_v2.py)):
- **12-Hour Early Warning (`GRU`):** **`90.7%` Accuracy** (`0.881` Macro F1) — detects critical deterioration 36 hours early with only a `1.4%` drop vs. 48h.
- **24-Hour Window (`BiLSTM`):** **`91.1%` Accuracy** (`0.887` Macro F1).
- **48-Hour Full Window (`BiLSTM` — Best):** **`92.1%` Accuracy** (`0.898` Macro F1, **`92%` Critical Recall**, **`97%` Stable Precision**).

#### B. Real-Time Vital Anomaly Detection (`Multi-Head GRU`, 12h Window)
Shared GRU backbone branching into **7 simultaneous binary heads** ([`ai_models/train_diagnosis_realtime_v2.py`](ai_models/train_diagnosis_realtime_v2.py)) achieving **`82.7%` average accuracy** (`0.723` F1):
- Temperature `91.7%` · Glucose `89.5%` · SpO2 `86.9%` · Heart Rate `84.3%` · SBP `80.7%` · DBP `76.2%` · Resp Rate `69.9%`.

#### C. 6-Hour Vital Sign Prognosis Forecaster (`Seq2Seq GRU + MC Dropout Uncertainty`)
Encoder-Decoder Seq2Seq GRU with teacher forcing forecasts the next **6 hours** from a 12-hour vital window and runs **Monte Carlo Dropout** at inference for uncertainty bands ([`ai_models/train_prognosis_forecaster.py`](ai_models/train_prognosis_forecaster.py)):

| Vital Sign | Test MAE | Test RMSE | MC-Dropout Uncertainty (`±std`) |
|---|---:|---:|---:|
| **Temperature** | **`0.20°C`** | `0.30°C` | `±0.07°C` |
| **SpO2** | **`1.78%`** | `2.90%` | `±0.31%` |
| **Respiratory Rate** | **`3.17 /min`** | `4.31 /min` | `±0.65 /min` |
| **Heart Rate** | **`6.83 bpm`** | `9.75 bpm` | `±2.47 bpm` |
| **DBP** | **`7.89 mmHg`** | `10.98 mmHg` | `±2.03 mmHg` |
| **SBP** | **`10.82 mmHg`** | `14.40 mmHg` | `±2.70 mmHg` |
| **Blood Glucose** | **`17.81 mg/dL`** | `30.19 mg/dL` | `±5.22 mg/dL` |

---

### 6. Causal & DDI-Constrained Medication Recommendation (`CafeMed` — PyTorch)
Trained on **65,056 multi-visit CKM patients** across a standardized **61-drug CKM vocabulary** ([`ai_models/train_cafemed.py`](ai_models/train_cafemed.py)):
- **Multi-Branch Sequence Encoders:** 3 parallel GRU streams for `Diagnoses`, `Procedures`, and shifted previous-visit `Medication History` (preventing label leakage), filtered via learned **Clinical Weight Gates (CWG)**.
- **Causal Prior Injection:** Precomputed `Diag → Med` and `Proc → Med` causal effect matrices using **GES causal discovery (`cdt`) + DoWhy Binomial GLMs** ([`build_causal_graph.py`](data_engineering/03_gold_feature_marts/build_causal_graph.py)).
- **Channel Attention Refinement Module (CHARM):** Compresses and re-weights the fused `314`-dim representation before projecting to `61` medication logits.
- **DDI Safety Tensor Constraint Loss:** Custom `Binary Cross-Entropy + β · DDI Penalty` (`β = 0.0005`) backed by a `61×61` Drug-Drug Interaction adjacency matrix built from TWOSIDES/drug-DDI + PubChem REST API ([`build_ddi_matrix.py`](data_engineering/02_silver_cleaning_ontology/build_ddi_matrix.py)).

| Metric | Original CafeMed Paper (MIMIC-IV) | Our Trained CKM Model | Clinical Impact |
|---|---:|---:|---|
| **DDI Rate** | `0.0697` | **`< 0.0035`** | **`>20×` reduction** in dangerous drug interactions |
| **Avg Meds / Patient** | `14.38` | **`7.51`** | Eliminates over-prescription; matches ICU clinical reality |
| **Jaccard Score** | `0.4946` | **`0.450`** | Balanced accuracy vs. strict clinical safety |
| **10K ICU Bridge (`n = 6,271`)** | — | **`98.6%` Zero-DDI** | Safe multi-drug combinations at calibrated threshold `0.80` |

---

### 7. 3-Tier Personalized "What-If" Treatment Simulation Engine
Before prescribing, clinicians preview simulated **T+1h and T+2h** physiological trajectories for every CafeMed-recommended drug ([`serving_and_simulation/simulation_engine.py`](serving_and_simulation/simulation_engine.py), [docs/simulation_plan.md](docs/simulation_plan.md)):
- **Tier 1 (Confounder-Filtered Population ATE + DrugBank PK/PD):** Extracts real pre/post-drug vital deltas from MIMIC-IV `inputevents`/`emar` + `chartevents` requiring *newly started ≥6h*, *no concurrent new drug within 2h*, and *pre-drug vital stability `<10%`*, scaled by DrugBank onset/duration curves (`results/drug_pkpd_full.csv`).
- **Tier 2 (8-Cell Stratified Subgroup ATE):** Stratifies acute drug deltas across `CKD × Diabetes × Age ≥ 65` ([`build_subgroup_ate.py`](data_engineering/03_gold_feature_marts/build_subgroup_ate.py)), falling back to Tier 1 if `n < 50`.
- **Tier 3 (Live Guideline Modulation + Uncertainty):** Applies **10 static clinical guideline rules** (KDIGO 2022, ADA 2023, FDA lactic-acidosis contraindication, Beers Criteria) + **4 dynamic vital-trend velocity rules**, attaching **95% Prediction Intervals** ($\pm 1.96\sqrt{\sigma_{\text{ATE}}^2 + \sigma_{\text{GRU}}^2}$) and `HIGH / MEDIUM / LOW` confidence labels.

---

## Visual Summary (Data Engineering & Results)

| Data Engineering Pipeline | Overall AI Pipeline Benchmarks |
| :---: | :---: |
| ![Data Pipeline Flowchart](assets/data_pipeline_flowchart.png) | ![Pipeline Results](assets/pipeline_results.png) |

| Cohort Dataset Statistics | CafeMed Safety & Calibration |
| :---: | :---: |
| ![Dataset Statistics](assets/Table1_Dataset_Statistics.png) | ![CafeMed Results](assets/Table2_CafeMed_Results.png) |

---

## Data Engineering Phase (Joe Reis Lifecycle & Bronze → Silver → Gold)

Full architecture breakdown in [docs/DATA_ENGINEERING_LIFECYCLE.md](docs/DATA_ENGINEERING_LIFECYCLE.md):
- **Bronze Ingestion (`01_bronze_ingestion/`):** Multi-CTE **Google BigQuery** SQL pushdown (`ROW_NUMBER()`, `LAST_VALUE IGNORE NULLS`, `UNNEST(GENERATE_ARRAY(1,48))`, temporal anti-joins) + batched `500`/`2,000`-ID extraction across `chartevents`, `labevents`, `inputevents`, and `prescriptions`.
- **Silver Cleaning & Ontology (`02_silver_cleaning_ontology/`):** Physiological clamping (e.g., glucose `999,999` → `[30, 600]`, SpO2 `9.9M` → `[50, 100]`), °F→°C harmonization, comorbidity-grouped & `ffill`/`bfill` imputation, and out-of-core chunked streaming (`50k`/`500k` rows) of the **4.3 GB TWOSIDES** file + **PubChem REST API** to map free-text prescriptions to **RxNorm / STITCH**.
- **Gold Feature Marts & Quality (`03_gold_feature_marts/`, `04_clinical_risk_crs_cox/`, `05_data_quality/`):** 42-feature anti-leakage static matrix, 480K-row rolling temporal feature store, bi-directional BigQuery subgroup staging (`load_table_from_dataframe`), Cox/Youden CRS labels, and automated outlier/collinearity/vocabulary QA scripts.

---

## Production Serving & Quickstart Demo

### Unified Inference & Cloud Stack
- [`serving_and_simulation/inference.py`](serving_and_simulation/inference.py) exposes `DigitalTwinPredictor` bundling all 6 models with saved z-score scalers (preventing training-serving skew).
- Packaged in **Dockerized Python 3.11 FastAPI/Uvicorn + Redis cache + Nginx** on **Microsoft Azure**, synced with **Firebase Realtime Database** (ESP32/MAX30102 + FreeStyle Libre 2 CGM via xDrip+) to drive the **Flutter CDSS** mobile/web app.

### Run the Synthetic Patient Demo Locally (No MIMIC-IV Credentials Needed)
```bash
python demo_synthetic_patient.py
```
Computes the evidence-based CRS (`0.714 × S_NEWS2 + 0.286 × S_CKM_Stage`) and runs Tier-3 KDIGO/ADA/FDA/Beers drug simulation rules with 95% prediction intervals on synthetic CKM patient profiles.

---

## Repository Map

```text
raqib-ckm-digital-twin/
├── data_engineering/
│   ├── 01_bronze_ingestion/          # BigQuery SQL pushdown & batched API extractors
│   ├── 02_silver_cleaning_ontology/  # Range clamping, imputation, RxNorm/PubChem DDI mapping
│   ├── 03_gold_feature_marts/        # Clinical composites, 4h rolling windows, causal & ATE marts
│   ├── 04_clinical_risk_crs_cox/     # Cox regression, Youden ROC, CRS validation & SMOTE tuning
│   └── 05_data_quality/              # Outlier, collinearity, vocab & fidelity QA scripts
├── ai_models/                        # XGBoost, CatBoost, PyTorch BiLSTM/GRU/Seq2Seq, CafeMed, SHAP
├── serving_and_simulation/           # DigitalTwinPredictor, 3-Tier PK/PD Simulator, Azure runner
├── results/                          # Verified benchmark JSONs & DrugBank PK/PD reference CSVs
├── assets/                           # Pipeline diagrams, 5 SHAP plots, and benchmark tables
├── docs/                             # Data Engineering Lifecycle, CRS Walkthrough & Deployment Guides
├── demo_synthetic_patient.py         # Runnable zero-MIMIC demo
└── requirements.txt
```

---

## Data Governance & PhysioNet Compliance
In strict compliance with the **PhysioNet Credentialed Health Data License (MIMIC-IV v3.1 Data Use Agreement)**, **no patient-level MIMIC-IV records or serialized patient `.pkl` files are stored in this repository**. Credentialed researchers with BigQuery access to `physionet-data.mimiciv_3_1_*` can reproduce the full pipeline by running `01_bronze_ingestion` through `ai_models/`.

---

## Documentation
- [Data Engineering Lifecycle & Medallion Architecture](docs/DATA_ENGINEERING_LIFECYCLE.md)
- [Full AI Pipeline Results Report v2](docs/AI_Pipeline_Results_Report_v2.md)
- [CRS & Cox Regression Methodology Walkthrough](docs/crs_methodology_walkthrough.md)
- [3-Tier Treatment Simulation Engine Specification](docs/simulation_plan.md)
- [Azure ML Deployment Guide](docs/AZURE_DEPLOYMENT_GUIDE.md)
