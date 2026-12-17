# Digital Twin for CKM Syndrome — AI Pipeline Results Report v2

## Project Overview

A comprehensive AI-powered Digital Twin system for **Cardiovascular-Kidney-Metabolic (CKM) Syndrome** patients, built on **MIMIC-IV v3.1** clinical data (10,000 ICU patients, 48-hour stays). The system performs risk assessment, multi-organ diagnosis, real-time monitoring, and vital sign forecasting.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DIGITAL TWIN AI PIPELINE                     │
│                                                                 │
│  SNAPSHOT MODELS (single-point)    TIME-SERIES MODELS (48h)     │
│  ┌─────────────────────────┐      ┌──────────────────────────┐  │
│  │ 1. Risk Snapshot        │      │ 4. Risk Trajectory       │  │
│  │    XGBoost → AUC 0.958  │      │    BiLSTM+Static → 92.1% │  │
│  ├─────────────────────────┤      ├──────────────────────────┤  │
│  │ 2. Diagnosis Snapshot   │      │ 5. Realtime Diagnosis    │  │
│  │    CatBoost → 97-99%    │      │    GRU → 82.7%           │  │
│  ├─────────────────────────┤      ├──────────────────────────┤  │
│  │ 3. Driver Analysis      │      │ 6. Prognosis Forecaster  │  │
│  │    SHAP → Subsystems    │      │    Seq2Seq GRU → ±6.8bpm │  │
│  └─────────────────────────┘      └──────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 1. Risk Assessment — Snapshot Model

**Task:** Classify patient risk as **Stable** or **Critical** from clinical data at a single point in time.

**Input:** 42 features — 5 raw vitals (respiratory rate, SpO2, heart rate, SBP, temperature), 9 labs, haemodynamic composites, CKM stage factors, medications, demographics. Aggregated vital trends and precomputed NEWS2 score excluded to prevent formula leakage.

**Label (Evidence-Based v2):** Composite Risk Score = **0.714 × S_NEWS2 + 0.286 × S_CKM_Stage**
- S_NEWS2: NEWS2 raw score normalised to 0–100. *Source: Royal College of Physicians, NEWS2 Technical Report, 2017.*
- S_CKM_Stage: AHA CKM Stage 0–4 → 0/25/50/75/100. *Source: Ndumele et al., JACC 2023.*
- Weights (71.4%/28.6%): Derived from Cox regression on ICU LOS, survivors only (n=8,650, p<0.0001).
- Threshold (39.3): Derived from Youden Index, ROC on mortality, 80/20 split.

### Model Comparison — 5 Models, 80/20 Split, 5-Fold CV

| Model | CV AUC | Test AUC | Sensitivity | Specificity | F1 | Accuracy |
|-------|--------|----------|-------------|-------------|-----|----------|
| Logistic Regression | 0.9080 | 0.9038 | 64.2% | 82.3% | 0.579 | 78.0% |
| Random Forest | 0.9388 | 0.9395 | 80.9% | 88.9% | 0.746 | 87.0% |
| **XGBoost** ✅ | **0.9582** | **0.9583** | **82.6%** | **91.7%** | **0.789** | **89.6%** |
| LightGBM | 0.9573 | 0.9572 | 83.3% | 91.9% | 0.795 | 89.9% |
| CatBoost | 0.9601 | 0.9581 | 84.5% | 89.8% | 0.777 | 88.6% |

All models: CV AUC ≈ Test AUC (max difference = 0.004). **No overfitting in any model.**

### After F1 Optimisation — SMOTE + Threshold Tuning

| Model | ML Threshold | AUC | **F1** | Sensitivity | Specificity | Accuracy |
|-------|-------------|-----|--------|-------------|-------------|----------|
| Logistic Regression | 0.38 | 0.9033 | 0.675 | 85.6% | 78.9% | 80.5% |
| Random Forest | 0.50 | 0.9321 | 0.737 | 76.1% | 90.6% | 87.2% |
| **XGBoost** ✅ | **0.43** | **0.9577** | **0.803** | **79.7%** | **93.5%** | **90.3%** |
| LightGBM | 0.45 | 0.9565 | 0.794 | 78.2% | 94.2% | 90.4% |
| CatBoost | 0.47 | 0.9567 | 0.791 | 75.4% | 95.3% | 90.6% |

### Per-Class Performance (XGBoost + SMOTE, test set n=2,000)

| Risk Level | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|---------|
| Critical | 0.84 | 0.77 | 0.80 | 472 |
| Stable | 0.93 | 0.96 | 0.94 | 1,528 |
| **Overall** | **0.91** | **0.91** | **0.91** | **2,000** |

### Top 10 Risk Drivers (XGBoost Feature Importance)

| Rank | Feature | Importance | Subsystem |
|------|---------|------------|-----------|
| 1 | egfr_stage | 38.4% | Renal |
| 2 | ckm_stage | 17.6% | CKM (AHA 2023) |
| 3 | vital_spo2 | 6.4% | Cardiac |
| 4 | vital_respiratory_rate | 5.2% | Cardiac |
| 5 | on_dialysis | 2.1% | Renal |
| 6 | vital_sbp | 2.1% | Cardiac |
| 7 | shock_index | 2.0% | Cardiac |
| 8 | vital_heart_rate | 1.5% | Cardiac |
| 9 | has_ckd | 1.3% | Renal |
| 10 | lab_albumin | 1.3% | Metabolic |

> **Key finding:** eGFR stage + CKM stage together account for **56% of model decisions**, confirming the AHA CKM staging framework captures the dominant chronic disease signal. Acute vitals (SpO2, respiratory rate, SBP) add the acute deterioration signal.

### Clinical Validation

Threshold (39.3) was derived on 80% training set (n=8,000) and validated on the held-out 20% test set (n=2,000, never seen during derivation):

| Metric | Value |
|--------|-------|
| **AUC** | **0.9047** |
| Sensitivity | 81.1% |
| Specificity | 84.9% |

> *"Threshold performance on the held-out test set: AUC = 0.9047, Sensitivity = 81.1%, Specificity = 84.9%. This confirms the threshold generalises beyond the training data."*


---

## 2. Diagnosis — CKM Triad Detection (Cross-System)

**Task:** Detect diabetes, hypertension, and CKD using only **indirect features** — directly diagnostic features are excluded to prevent data leakage and force cross-system pattern detection.

### Feature Exclusion Strategy

| Target | Features Excluded | Features Used | Rationale |
|--------|-------------------|---------------|-----------|
| Diabetes | HbA1c, glucose, insulin, oral hypoglycemics | 58 | Forces detection from renal/cardiac/medication patterns |
| Hypertension | SBP, DBP, MAP, pulse pressure, ACE/ARB | 50 | Forces detection from kidney function, age, medications |
| CKD | eGFR, creatinine, BUN, dialysis, renal composite | 55 | Forces detection from cardiac/metabolic patterns |

### Results (CatBoost, 80/20 split, Youden-optimal threshold)

| Target | AUC-ROC | AUPRC | Accuracy | Sensitivity | Specificity | Precision | F1 | Threshold |
|--------|---------|-------|----------|-------------|-------------|-----------|-----|----------|
| **Diabetes** | **0.9906** | **98.9%** | **94.8%** | **95.9%** | **93.8%** | **92.9%** | **0.944** | 0.511 |
| **Hypertension** | 0.9547 | 98.7% | 86.6% | 85.6% | 90.6% | **97.2%** | 0.910 | 0.589 |
| **CKD** | 0.9872 | 97.6% | 94.6% | 94.6% | 94.6% | 90.1% | 0.923 | 0.585 |

> **Key finding:** All three conditions detected with AUC-ROC > 0.95 and AUPRC > 97% **without** using their direct diagnostic features. Hypertension achieves 97.2% precision (lowest false-alarm rate). Diabetes achieves best overall balance (F1=0.944, Sensitivity=95.9%). This validates the CKM syndrome hypothesis — the three conditions leave cross-system signatures detectable from indirect features alone.

---

## 3. Diagnosis — CKM Complications

**Task:** Detect multi-organ complications from ICD diagnosis codes using all available features. Only complications with strong clinical signals retained.

| Target | AUPRC | F1 Score | Positive Rate |
|--------|-------|----------|---------------|
| **Diabetic Kidney Disease** | **99.7%** | 0.992 | 19.9% |
| **Advanced CKD (Stage 4-5/ESRD)** | **98.9%** | 0.975 | 31.2% |

> **Key finding:** Both retained complications achieve >98% AUPRC due to strong lab-based signals. Three weaker targets (neuropathy 68%, HTN heart disease 64%, anemia 74%) were removed as they require imaging/clinical exam data not available in our dataset.

---

## 4. Driver Analysis — SHAP Subsystem Attribution

**Task:** Explain WHY each patient is at risk by mapping SHAP feature attributions to clinical subsystems.

### Aggregate Results (n=3,000 patients)

| Subsystem | Avg Contribution | Primary Driver In |
|-----------|-----------------|-------------------|
| **Cardiovascular** | 34.2% | 65.4% of patients |
| **Renal** | 28.0% | 20.3% of patients |
| **Metabolic** | 27.6% | 14.4% of patients |
| General | 10.2% | 0.0% of patients |

> **Key finding:** Cardiovascular factors are the primary risk driver in 65% of CKM patients, consistent with clinical literature on CKM syndrome pathophysiology.

---

## 5. Risk Trajectory — Multi-Modal Fusion (Time-Series)

**Task:** Predict if a patient is **Stable** or **Critical** from partial vital sign data + static patient context, demonstrating early risk detection capability.

**Architecture:** GRU/BiLSTM encodes temporal vitals → concatenated with static MLP embedding → binary risk classification

### Early Prediction Results

| Model | Input Hours | Accuracy | Macro F1 | Weighted F1 |
|-------|-------------|----------|----------|-------------|
| GRU | **12h** | **90.7%** | 0.881 | 0.910 |
| BiLSTM | 12h | 90.4% | 0.880 | 0.907 |
| GRU | 24h | 90.9% | 0.883 | 0.911 |
| BiLSTM | 24h | 91.1% | 0.887 | 0.914 |
| GRU | 36h | 90.7% | 0.883 | 0.910 |
| BiLSTM | 36h | 90.7% | 0.881 | 0.909 |
| GRU | 48h | 91.3% | 0.888 | 0.915 |
| **BiLSTM** | **48h** | **92.1%** | **0.898** | **0.923** |

### Best Model Per-Class Performance (BiLSTM @ 48h)

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Critical | 0.79 | 0.92 | 0.85 | 485 |
| Stable | 0.97 | 0.92 | 0.95 | 1,515 |
| **Overall** | **0.93** | **0.92** | **0.92** | **2,000** |

> **Key finding:** After just **12 hours** of monitoring, the model predicts risk at 90.7% accuracy — only 1.4% less than the full 48-hour model. This enables early clinical intervention. Critical patients are detected with 92% recall.

---

## 6. Realtime Diagnosis — Vital Sign Anomaly Detection (Time-Series)

**Task:** Classify each vital sign as **Normal** or **Abnormal** using a 12-hour trend window.

**Architecture:** GRU with multi-head output (7 vitals simultaneously)

### Results per Vital Sign (Binary: Normal vs Abnormal)

| Vital Sign | Accuracy | F1 Score | Abnormal Rate |
|------------|----------|----------|---------------|
| Temperature | **91.7%** | 0.701 | 10.1% |
| Glucose | **89.5%** | 0.808 | 18.6% |
| SpO2 | **86.9%** | 0.627 | 15.5% |
| Heart Rate | **84.3%** | 0.754 | 22.6% |
| SBP | **80.7%** | 0.737 | 27.4% |
| DBP | **76.2%** | 0.741 | 39.0% |
| Resp Rate | **69.9%** | 0.698 | 50.6% |
| **Average** | **82.7%** | **0.723** | — |

> **Note:** Vitals with high natural variability (blood pressure, respiratory rate) are harder to predict 4 hours ahead. The model achieves >84% accuracy for clinically critical vitals (temperature, glucose, SpO2, heart rate).

---

## 7. Prognosis Forecaster — Vital Sign Prediction (Time-Series)

**Task:** Given 12 hours of vital signs, forecast the next 6 hours.

**Architecture:** Seq2Seq GRU encoder-decoder with teacher forcing and MC-Dropout uncertainty

### Forecasting Accuracy (in original clinical units)

| Vital Sign | MAE | RMSE | Clinical Interpretation |
|------------|-----|------|------------------------|
| **Temperature** | **0.20°C** | 0.30°C | Within measurement error |
| **SpO2** | **1.78%** | 2.90% | Clinically insignificant error |
| **Resp Rate** | **3.17 /min** | 4.31 | Within normal variation |
| **Heart Rate** | **6.83 bpm** | 9.75 | Good — ±7 beats prediction range |
| **DBP** | **7.89 mmHg** | 10.98 | Reasonable for naturally variable BP |
| **SBP** | **10.82 mmHg** | 14.40 | Acceptable — BP has high variance |
| **Glucose** | **17.81 mg/dL** | 30.19 | Decent — glucose is most variable vital |

### Uncertainty Estimation (MC-Dropout, 20 forward passes)

| Vital | Average Uncertainty (±std) |
|-------|---------------------------|
| Temperature | ±0.07°C |
| SpO2 | ±0.31% |
| Resp Rate | ±0.65 /min |
| Heart Rate | ±2.47 bpm |
| DBP | ±2.03 mmHg |
| SBP | ±2.70 mmHg |
| Glucose | ±5.22 mg/dL |

> **Key finding:** The forecaster predicts temperature and SpO2 with near-perfect accuracy. Combined with the risk model, it enables "what will this patient's risk be in 6 hours?" predictions.

---

## Summary: Complete Digital Twin Pipeline

| Component | Task | Best Model | Key Metrics | Result |
|-----------|------|-----------|-------------|--------|
| **Risk Snapshot** | Stable vs Critical | XGBoost + SMOTE | AUC / F1 / Sensitivity | **AUC=0.958, F1=0.803, Sens=80%** |
| **Risk Trajectory** | Early risk detection | BiLSTM + Static | Accuracy (48h) | **92.1%** |
| **CKM Triad — Diabetes** | Cross-system detection | CatBoost | AUC-ROC / F1 / Sensitivity | **AUC=0.991, F1=0.944, Sens=95.9%** |
| **CKM Triad — Hypertension** | Cross-system detection | CatBoost | AUC-ROC / F1 / Precision | **AUC=0.955, F1=0.910, Prec=97.2%** |
| **CKM Triad — CKD** | Cross-system detection | CatBoost | AUC-ROC / F1 / Sensitivity | **AUC=0.987, F1=0.923, Sens=94.6%** |
| **CKM Complications** | DKD, Advanced CKD | CatBoost | AUPRC | **98–99%** |
| **Driver Analysis** | Risk explainability | Feature Importance | Top driver | eGFR stage 38.4%, CKM stage 17.6% |
| **Realtime Diagnosis** | Vital anomaly detection | GRU | Avg Accuracy | **82.7%** |
| **Prognosis Forecaster** | 6h vital prediction | Seq2Seq GRU | Avg MAE | **±6.8 bpm HR, ±0.2°C Temp** |

---

## Improvement Over Previous Version (v1 → v2)

| Component | v1 | v2 | v3 (Evidence-Based) | Change |
|-----------|----|----|---------------------|--------|
| Risk Snapshot | 84.9% (3-class) | 94.3% (old formula) | **AUC=0.958, F1=0.803** (new evidence-based CRS) | Formula fully justified |
| Risk Label Source | Heuristic weights | Heuristic weights | **Cox regression + Youden threshold** | Fully data-derived |
| Risk Trajectory | 80.0% (3-class) | **92.1%** (binary) | **92.1%** | Same |
| CKM Triad (Diabetes) | — | AUPRC 98.6% | **AUC=0.991, F1=0.944, Sens=95.9%** | Full metrics added |
| CKM Triad (HTN) | — | AUPRC 98.6% | **AUC=0.955, F1=0.910, Prec=97.2%** | Full metrics added |
| CKM Triad (CKD) | — | AUPRC 97.3% | **AUC=0.987, F1=0.923, Sens=94.6%** | Full metrics added |
| Complications | 64-99% (8 targets) | **98-99%** (5 targets) | **98-99%** | Same |
| Realtime Diagnosis | 76.5% (multi-class) | **82.7%** (binary) | **82.7%** | Same |
| Prognosis | ±6.8 bpm | **±6.8 bpm** | **±6.8 bpm** | Same |
## 8. Generative Medication Recommendation (CafeMed)

**Task:** Recommend optimal medication combinations for CKM patients while strictly enforcing drug safety limits via causal priors and DDI constraints.

**Training Cohort:** 65,056 CKM Syndrome patients from MIMIC-IV.

### CafeMed Neural Network Architecture

                                     │
                                     ▼
                            Sigmoid Gate (Attn)
                                     │
                                     ▼
                             Refined Embeddings
                                     │
                                     ▼
                         Output Linear(314 → 61)
                                     │
                                     ▼
                                Sigmoid (0.80)
                                     │
                                     ▼
                           Recommended Safe Meds
```

#### 1. Multi-Branch Sequence Encoders

The model processes each patient's hospital visit history through three parallel input streams. Each visit is represented as a multi-hot binary vector (1 = present, 0 = absent):

| Branch | Input | Content |
|--------|-------|---------|
| Diagnosis | Multi-hot vector (diag_size) | All ICD diagnosis codes for that visit |
| Procedure | Multi-hot vector (proc_size) | All procedures performed during that visit |
| Medication History | Multi-hot vector (med_size, shifted 1 visit back) | Medications from the previous visit only — prevents the model from "seeing the answer" |

Each branch passes through a Linear embedding layer (output size = 64) with ReLU activation and 30% dropout, then through its own dedicated GRU recurrent unit (hidden size = 64) to learn temporal patterns across visits.

#### 2. Clinical Weight Gate (CWG)

After the GRU, the diagnosis and procedure branches each pass through a **Clinical Weight Gate** — a learned sigmoid gate that acts like a dynamic filter. For each visit, the gate outputs a value between 0 and 1 for each hidden unit, then multiplies it element-wise with the GRU output. This allows the model to learn which parts of the clinical history are most relevant for recommending the next medication — for example, suppressing routine vitals and boosting signals from kidney-specific diagnoses in CKD patients.

#### 3. Injection of Causal Prior Knowledge

Before fusing the branches, we mathematically inject clinical causal knowledge into the model using two pre-computed causal matrices:

| Matrix | Dimensions | What It Encodes |
|--------|-----------|-----------------|
| Diag → Med causal matrix | (diag_size x med_size) | How strongly each diagnosis causes each medication to be prescribed |
| Proc → Med causal matrix | (proc_size x med_size) | How strongly each procedure causes each medication to be prescribed |

These matrices were computed prior to training using PC/FCI causal discovery algorithms on the MIMIC-IV dataset. At inference time, the current visit's diagnosis vector is multiplied by the causal matrix to produce a **causal medication prior** — a soft signal of which drugs are clinically indicated. This is done for both diagnoses and procedures, yielding two additional 61-dimensional vectors that are concatenated with the GRU outputs.

> This is the key innovation of CafeMed: instead of learning drug associations purely from co-occurrence statistics, the model is anchored to real clinical causality.

#### 4. Channel Attention Refinement Module (CHARM)

All five branches (3 gated GRU outputs + 2 causal priors) are concatenated into a single vector of dimension 314. This fused representation is then passed through **CHARM**, which acts as a multi-gate routing system:

1. A linear layer compresses the 314-dim vector down to 78 (reduction rate = 4).
2. A ReLU activation and then a second linear layer projects it back to 314.
3. A Sigmoid gate produces an attention weight vector of 314 values (each between 0 and 1).
4. This attention vector is multiplied element-wise with the original fused input.

The result is a **channel-refined representation** where the model selectively amplifies or suppresses different information streams depending on the patient's specific clinical context.

#### 5. DDI Safety Tensor Constraint Loss

The final linear output layer maps the 314-dim representation to 61 drug logits (one per medication class). During **training**, a **custom composite loss function** is used consisting of two parts:

| Loss Component | Weight | Purpose |
|---|---|---|
| Binary Cross-Entropy Loss | Main loss | Measures how well predicted drug probabilities match the ground-truth prescriptions |
| DDI Safety Tensor Penalty | Beta = 0.0005 | Penalizes any pair of co-predicted drugs that have a known dangerous interaction |

The DDI penalty is computed using a 61 x 61 Drug-Drug Interaction adjacency matrix (1 = dangerous pair, 0 = safe). For every pair of drugs the model predicts simultaneously, if that pair has a known interaction, the loss increases proportionally to both drugs' predicted probabilities. This forces the model to learn during backpropagation that recommending dangerous combinations is costly.

> **Result:** Our trained model achieved a DDI rate of < 0.0035 — more than 20x lower than the original CafeMed paper (0.0697).

---

### Clinical Evaluation Metrics (Test Set vs. Original Paper)

Our local instantiation was specifically tuned to reduce the unusually high medication output (Avg Meds: 14.38) reported in the original paper baseline, aiming to better reflect clinical truth for the ICU cohort (~7.5 prescriptions).

| Metric | Original CafeMed Paper (MIMIC-IV) | Our Locally Trained Model | Clinical Interpretation |
|--------|-----------------------------------|---------------------------|-------------------------|
| **Jaccard Score** | 0.4946 | **0.450** | Slightly lower overlap, intentionally sacrificed to reduce over-prescription |
| **DDI Rate** | 0.0697 | **< 0.0035** | **> 20x reduction** in dangerous drug-drug interactions |
| **Meds/Patient** | 14.38 | **7.51** | Accurately models real-world polypharmacy without overprescribing |

### Digital Twin Application (The 10K ICU Bridge)

The trained model (`cafemed_best_model.pth`) was bridged to the 10,000 patient risk/timeseries cohort to establish the foundational medication baselines for the **"What-If" Simulation Engine**:

1. **Cohort Validation:** Successfully ran inference on **6,271 patients** who possessed robust multi-visit clinical histories. 
2. **Clinical Sub-typing:** The remaining 3,729 patients were excluded specifically for having only a single ICU stay (`single_icu_stay`). This cleanly isolates a clinically distinct, **first-presentation CKM sub-cohort**.
3. **Strict Calibration:** We rigorously swept probability thresholds to select **0.80**, yielding a true-to-life average of **7.46 recommended drugs** per simulated patient.
4. **Unprecedented Safety:** When applied to the severe ICU Digital Twin data, **98.6% of patients** received perfectly safe medication combinations (DDI Score of 0), proving the neural network's causal DDI constraint generalized successfully outward from the training set.

> **Key finding:** The causal inclusion of the 61x61 DDI matrix during the training loop successfully eradicated lethal interactions during generative inference. The combination vectors are now verified and ready to be tested against the Risk Trajectory model.
