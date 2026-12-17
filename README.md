# RAQIB — Digital Twin Platform for Cardio-Kidney-Metabolic (CKM) Healthcare

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![BigQuery](https://img.shields.io/badge/Google%20BigQuery-ELT%20Warehouse-4285F4?logo=googlebigquery&logoColor=white)](https://cloud.google.com/bigquery)
[![XGBoost](https://img.shields.io/badge/XGBoost%20%7C%20CatBoost-0.958--0.991%20AUC-189AB4)](https://xgboost.readthedocs.io/)
[![Azure & FastAPI](https://img.shields.io/badge/Serving-FastAPI%20%7C%20Docker%20%7C%20Azure-0078D4?logo=microsoftazure&logoColor=white)](https://fastapi.tiangolo.com/)
[![Grade](https://img.shields.io/badge/Graduation%20Project-A%2B%20(Excellent)-2EA44F)](#)

An end-to-end **Clinical Data Engineering & Multi-Modal AI Digital Twin** platform for **Cardio-Kidney-Metabolic (CKM) Syndrome** (Diabetes, Hypertension, and Chronic Kidney Disease), built on **MIMIC-IV v3.1** (**10,000 ICU patients / 480,000 hourly vital records** + **65,056 multi-visit CKM patients** + **4.3 GB TWOSIDES** drug interaction records).

> **Author & Team Leader:** [Muhammad Sayed](https://www.linkedin.com/in/muhammad-sayed2002) ([@sedooo02](https://github.com/sedooo02)) — B.Sc. Communication & Electronics Engineering (GPA 3.5/4.0), Canadian International College (CIC).

---

## System & Data Architecture (Bronze → Silver → Gold → Serving)

```mermaid
flowchart LR
    subgraph Sources["1. Generation (Sources)"]
        BQ[("MIMIC-IV v3.1<br/>Google BigQuery<br/>hosp.* & icu.*")]
        DDI[("TWOSIDES 4.3 GB<br/>drug-DDI 4.5M rows<br/>PubChem REST API")]
        IOT["Live IoT Sensors<br/>ESP32/MAX30102 + CGM"]
    end

    subgraph Medallion["2. Data Engineering Pipeline"]
        B["Bronze Layer<br/>SQL Pushdown & Batched<br/>BigQuery Ingestion"]
        S["Silver Layer<br/>Physiological Clamping,<br/>ffill/Groupwise Imputation,<br/>RxNorm/STITCH Resolution"]
        G["Gold Feature & Label Marts<br/>42 Anti-Leakage Features,<br/>48h Rolling Grids,<br/>Cox/Youden CRS Labels,<br/>Subgroup ATE & Causal Priors"]
    end

    subgraph AI["3. Multi-Modal AI & Simulation"]
        M1["XGBoost + SMOTE<br/>Snapshot Risk (0.958 AUC)<br/>+ SHAP Organ Drivers"]
        M2["CatBoost Ablation<br/>CKM Triad (0.95–0.99 AUC)<br/>& Complications (99% AUPRC)"]
        M3["PyTorch Sequence Suite<br/>BiLSTM Trajectory (92.1%)<br/>Multi-Head GRU (82.7%)<br/>Seq2Seq GRU 6h Forecast"]
        M4["CafeMed + 3-Tier Simulator<br/>Causal DDI-Safe Meds (98.6%)<br/>PK/PD + Clinical Rules + 95% PI"]
    end

    subgraph Serving["4. Cloud Serving"]
        API["Dockerized FastAPI + Redis<br/>Microsoft Azure & Firebase<br/>→ Flutter CDSS App"]
    end

    BQ --> B
    DDI --> B
    B --> S --> G
    G --> M1 & M2 & M3 & M4
    IOT --> API
    M1 & M2 & M3 & M4 --> API
```

---

## Model Performance Benchmarks

All evaluation metrics are reproducible from the scripts in `ai_models/` and archived in `results/`:

| Module | Clinical Task | Best Model | Key Verified Metrics |
|---|---|---|---|
| **Risk Snapshot** | Stable vs. Critical (42 raw features, anti-leakage) | **XGBoost + SMOTE** | **Test AUC `0.958`** (CV `0.958`, gap `0.0001`), **Acc `91.1%`**, **F1 `0.803`**, Spec `95.6%` |
| **Risk Trajectory** | Early deterioration detection (12h → 48h vitals + static) | **PyTorch BiLSTM + MLP** | **`92.1%` Accuracy** (48h, `92%` Critical Recall); **`90.7%`** at just **12h** (GRU) |
| **CKM Triad — Diabetes** | Cross-organ detection *(glucose/HbA1c/insulin excluded)* | **CatBoost** | **AUC-ROC `0.9906`**, AUPRC `98.9%`, Acc `94.8%`, Sens `95.9%`, F1 `0.944` |
| **CKM Triad — Hypertension** | Cross-organ detection *(SBP/DBP/MAP/ACE/ARB excluded)* | **CatBoost** | **AUC-ROC `0.9547`**, AUPRC `98.7%`, Acc `86.6%`, Prec `97.2%`, F1 `0.910` |
| **CKM Triad — CKD** | Cross-organ detection *(eGFR/Cr/BUN/dialysis excluded)* | **CatBoost** | **AUC-ROC `0.9872`**, AUPRC `97.6%`, Acc `94.6%`, Sens `94.6%`, F1 `0.923` |
| **CKM Complications** | Diabetic Kidney Disease & Advanced CKD (Stage 4–5/ESRD) | **CatBoost** | **`99.7%` AUPRC** (`0.992` F1) and **`98.9%` AUPRC** (`0.975` F1) |
| **Real-Time Anomalies** | Simultaneous 7-vital anomaly detection (12h window) | **Multi-Head GRU** | **`82.7%` Avg Accuracy** (Temp `91.7%`, Glucose `89.5%`, SpO2 `86.9%`, HR `84.3%`) |
| **6-Hour Prognosis** | 12h → 6h vital forecasting + MC Dropout uncertainty | **Seq2Seq GRU** | MAE: **Temp `±0.20°C`**, **SpO2 `±1.78%`**, **RR `±3.17/min`**, **HR `±6.83 bpm`** |
| **Safe Meds (CafeMed)** | Multi-visit drug recommendation (65,056 CKM patients) | **Causal GRU + CHARM + DDI Loss** | **DDI Rate `< 0.0035`** (**`>20×` safer** than baseline `0.0697`), **`98.6%` zero-DDI** on 10K bridge |

---

## Evidence-Based Composite Risk Score (Cox Regression + Youden ROC)

Rather than relying on arbitrary heuristic risk weights, the ground-truth risk score was statistically derived and independently validated (full math in [docs/crs_methodology_walkthrough.md](docs/crs_methodology_walkthrough.md)):

$$\text{CRS} = 0.714 \times S_{\text{NEWS2}} + 0.286 \times S_{\text{CKM\_Stage}}$$

- **Orthogonality Verified:** Correlation between acute physiology (`S_NEWS2`, RCP 2017) and chronic burden (`S_CKM_Stage`, AHA JACC 2023) is `r = 0.0052`.
- **Cox Proportional Hazards Weights (`71.4% / 28.6%`):** Derived on ICU Length of Stay using **survivors only (`n = 8,650`, excluding 1,350 deaths for competing-risks correction)** — both `p < 0.0001`. Rounding to `70/30` retains **100% identical labels** across all 10,000 patients.
- **Youden Index Threshold (`CRS ≥ 39.3`):** Derived on an independent outcome (**in-hospital mortality**, 80/20 split). Held-out test validation (`n = 2,000`): **`AUC = 0.9047`**, Sensitivity `81.1%`, Specificity `84.9%`, achieving **`12.4×` mortality separation** (`45.4%` Critical vs. `3.7%` Stable).

---

## Visual Highlights

| Data Engineering Pipeline | Multi-Model Pipeline Results |
| :---: | :---: |
| ![Data Pipeline Flowchart](assets/data_pipeline_flowchart.png) | ![Pipeline Results](assets/pipeline_results.png) |

| SHAP Global Risk Drivers | Organ Subsystem Attribution (`n = 3,000`) |
| :---: | :---: |
| ![Risk SHAP](assets/fig4_2_risk_shap.png) | ![Driver Analysis](assets/fig4_3_driver_analysis.png) |

| Cohort Dataset Statistics | CafeMed DDI Safety vs. Baseline |
| :---: | :---: |
| ![Dataset Statistics](assets/Table1_Dataset_Statistics.png) | ![CafeMed Results](assets/Table2_CafeMed_Results.png) |

---

## Repository Structure

```text
raqib-ckm-digital-twin/
├── data_engineering/
│   ├── 01_bronze_ingestion/          # BigQuery ELT SQL pushdown & batched API extractors
│   ├── 02_silver_cleaning_ontology/  # Range clamping, imputation, RxNorm/PubChem REST mapping
│   ├── 03_gold_feature_marts/        # Clinical composites, 4h rolling windows, causal & ATE marts
│   ├── 04_clinical_risk_crs_cox/     # Multivariate Cox regression, Youden ROC & SMOTE optimization
│   └── 05_data_quality/              # Schema, vocab, outlier & collinearity validation scripts
├── ai_models/                        # XGBoost, CatBoost, PyTorch BiLSTM/GRU/Seq2Seq, CafeMed, SHAP
├── serving_and_simulation/           # DigitalTwinPredictor API, 3-Tier PK/PD Simulator, Azure runner
├── results/                          # Verified benchmark JSONs & non-patient PK/PD lookup tables
├── assets/                           # Pipeline flowcharts, SHAP plots, and benchmark tables
├── docs/                             # Data Engineering Lifecycle, CRS Walkthrough & Deployment Guides
├── demo_synthetic_patient.py         # Runnable zero-MIMIC demo (CRS + Tier-3 clinical simulation)
└── requirements.txt
```

For a deep dive into the **Joe Reis Data Engineering Lifecycle** and **Bronze–Silver–Gold** architecture behind these scripts, see [docs/DATA_ENGINEERING_LIFECYCLE.md](docs/DATA_ENGINEERING_LIFECYCLE.md).

---

## Quickstart Demo (Synthetic Patient — No PhysioNet Credentials Required)

Run the self-contained demo script to test the evidence-based CRS calculation (`0.714 × S_NEWS2 + 0.286 × S_CKM_Stage`) and the Tier-3 clinical guideline modulation engine on synthetic patient profiles:

```bash
python demo_synthetic_patient.py
```

---

## Data Governance & PhysioNet Compliance

In strict compliance with the **PhysioNet Credentialed Health Data License (MIMIC-IV v3.1 Data Use Agreement)**, **no patient-level MIMIC-IV rows, `.csv` cohorts, or serialized patient `.pkl` files are included in this repository**.

Credentialed researchers can reproduce the full pipeline end-to-end:
1. Obtain PhysioNet credentialed access to `physionet-data.mimiciv_3_1_hosp` and `physionet-data.mimiciv_3_1_icu` on Google BigQuery.
2. Install dependencies: `pip install -r requirements.txt` and authenticate via `gcloud auth application-default login`.
3. Run stages `01_bronze_ingestion` → `02_silver_cleaning_ontology` → `03_gold_feature_marts` → `04_clinical_risk_crs_cox` → `ai_models/`.

---

## Documentation
- [Data Engineering Lifecycle & Medallion Architecture](docs/DATA_ENGINEERING_LIFECYCLE.md)
- [AI Pipeline Results Report v2](docs/AI_Pipeline_Results_Report_v2.md)
- [CRS & Cox Regression Methodology Walkthrough](docs/crs_methodology_walkthrough.md)
- [3-Tier Personalized Treatment Simulation Plan](docs/simulation_plan.md)
- [Azure ML Deployment Guide](docs/AZURE_DEPLOYMENT_GUIDE.md)
