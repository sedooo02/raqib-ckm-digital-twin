# Phase 4: 3-Tier Personalized Simulation Engine

## Goal
For each patient, produce **per-drug scenarios** showing simulated vital signs at T+1h and T+2h, so the clinician can select the most suitable medication from the CafeMed recommendations.

---

## Tier 1 — Base Drug Effect (Population ATE + PK/PD + Class Embedding)

### 1a. ATE from MIMIC
- Source: `physionet-data.mimiciv_3_1_icu.inputevents` + `chartevents` (IV drugs)
- Source: `physionet-data.mimiciv_3_1_hosp.emar` + `chartevents` (oral drugs)  
- Output: 61-row table of average ΔHR, ΔSBP, ΔDBP, ΔSpO2, ΔRespRate, ΔTemp, ΔGlucose

### 1b. PK/PD Features (Literature, DrugBank)
For each drug, annotate:
| Feature | Example |
|---|---|
| `onset_hrs` | Furosemide=0.5h, Lisinopril=24h |
| `duration_hrs` | Furosemide=6h, Atorvastatin=chronic |
| `renal_clearance` | High / Medium / Low |
| `t1h_fraction` | 0.5 at 1h, 1.0 at 2h (how much of full effect has occurred) |

→ Used to correctly scale deltas at T+1h vs T+2h instead of applying full delta at both.

### 1c. Drug Class Embedding (reduces sparse drug problem)
Predefined class → vital-direction mapping (not trained, rule-based):
| Drug Class | Primary Effect |
|---|---|
| Beta-blockers | ↓ HR, ↓ SBP |
| Diuretics | ↓ SBP, ↓ fluid |
| Insulins | ↓ Glucose |
| Vasodilators | ↓ SBP, ↓ DBP |
| Statins / ACE inhibitors / ARBs | Δ ≈ 0 (no acute vital effect) |

→ Rare drugs inherit class direction if their own ATE sample size < 200 patients

---

## Tier 2 — Subgroup ATE Refinement

**Problem Tier 1 solves:** "Average CKD patient" response
**Problem Tier 2 solves:** "This specific CKD patient" response

### Subgroup Matrix (3 binary dimensions → 8 cells):
- `has_ckd` (eGFR < 60) × `has_diabetes` × `age ≥ 65`

For each drug, compute the ATE separately within each of the 8 subgroup cells.

**Example for Furosemide:**
| CKD | Diabetes | Age ≥ 65 | ΔBP | Confidence |
|---|---|---|---|---|
| No | No | No | -18 mmHg | High |
| Yes | No | No | -11 mmHg | Medium |
| Yes | Yes | No | -9 mmHg | Medium |
| Yes | Yes | Yes | -6 mmHg | Low → fallback to Tier 1 |

→ Patient is matched to their subgroup cell at inference time.
→ If n < 50 in a cell, fall back to Tier 1 ATE.

---

## Tier 3 — Live Lab and Trend Modulation (Real-time, Rule-based)

Applied at inference time using the patient's **current lab values** and **12-hour vital sign trends**.
Rules are sourced from DrugBank, KDIGO 2022, ADA 2023, and Beers Criteria clinical guidelines.

### Static Physiology Rules (10 Rules)

| Rule # | Condition | Modulation Rule | Clinical Rationale / Source |
|---|---|---|---|
| **Rule 1** | Creatinine > 2.0 | Attenuate Δ by `2.0 / creatinine` | Renal attenuation for highly cleared drugs (KDIGO 2022) |
| **Rule 2** | Glucose > 250 | Amplify insulin Δ by `1.4 × (glucose / 180)` | Increased insulin requirement in hyperglycemia (ADA 2023) |
| **Rule 2b** | Glucose < 80 | Attenuate insulin Δ by `0.3` | Hypoglycemia safety guard to prevent clinical crash |
| **Rule 3** | eGFR < 30 | Set Metformin Δ = 0 | Contraindicated due to lactic acidosis risk (FDA label) |
| **Rule 4** | Potassium < 3.5 | Amplify Potassium Chloride Δ by `1.0 + (3.5 - K⁺) * 0.4` | Depletion increases response magnitude (UpToDate) |
| **Rule 5** | HR > 100 | Amplify Beta-blocker Δ by `1.0 + (HR - 100) / 100.0` | Sympathetic overdrive increases beta-blockade (Goodman & Gilman) |
| **Rule 6** | SBP < 100 | Attenuate SBP/DBP lowering by `0.3` | Safety guard to prevent severe hypotension |
| **Rule 7** | eGFR < 30 | Attenuate Loop Diuretic Δ by `0.4` | Resistance to diuretics in advanced CKD (KDIGO) |
| **Rule 8** | Creatinine > 1.5 | Attenuate Digoxin Δ by `max(1.5 / creatinine, 0.3)` | Narrow therapeutic window renal safety (UpToDate) |
| **Rule 9** | HR > 100 | Amplify Calcium Channel Blocker (CCB) HR Δ | HR-based CCB response scaling |
| **Rule 10** | Age ≥ 75 | Amplify BP/HR lowering Δ by `1.2` | Increased drug sensitivity in elderly (Beers Criteria) |

### Trend-Aware Dynamic Rules (4 Rules)

| Rule # | Trend Condition | Modulation Rule | Clinical Rationale / Source |
|---|---|---|---|
| **Rule T1** | Rising Glucose (>5.0 mg/dL/hr) | Amplify insulin Δ by `1.0 + min(trend / 20.0, 0.5)` | Glucose velocity predicts insulin insufficiency (ADA 2023) |
| **Rule T2** | Falling SBP (<-2.0 mmHg/hr) | Attenuate antihypertensive Δ by `max(1.0 - abs(trend)/20.0, 0.3)` | Preventing clinical crash/hypotension (ACC/AHA 2017) |
| **Rule T3** | Rising SBP (>2.0 mmHg/hr) | Amplify antihypertensive Δ by `1.0 + min(trend / 20.0, 0.4)` | Aggressive management for rising trend (ESC 2018) |
| **Rule T4** | Rising HR (>3.0 bpm/hr) | Amplify rate-control (BB/CCB) Δ by `1.0 + min(trend / 30.0, 0.4)` | Tachycardia rate control acceleration (ESC 2019) |

---

## Step 8 — Uncertainty Quantification (95% Prediction Intervals)

For every simulated vital sign at T+2h, we compute a **±95% Prediction Interval** that combines two sources of uncertainty:

| Uncertainty Source | Formula | Meaning |
|---|---|---|
| ATE uncertainty | `σ_ATE = |Δ| / sqrt(n_events)` | How reliable is the drug delta? Larger cohort = smaller error |
| GRU forecast error | `σ_GRU` = validated MAE per vital | How accurate is the Seq2Seq prognosis model itself? |
| **Combined** | `σ_total = sqrt(σ_ATE² + σ_GRU²)` | Total prediction uncertainty |
| **Final PI** | `PI_95 = ±1.96 × σ_total` | 95% confidence range around the simulated vital |

### Validated GRU MAE values (from AI_Pipeline_Results_Report_v2):
| Vital | GRU MAE (σ_GRU) |
|---|---|
| Heart Rate | ±6.83 bpm |
| SBP | ±10.82 mmHg |
| DBP | ±7.89 mmHg |
| SpO2 | ±1.78 % |
| Resp Rate | ±3.17 breaths/min |
| Temperature | ±0.20 °C |
| Glucose | ±17.81 mg/dL |

**Output columns added:** `pi95_t2h_heart_rate`, `pi95_t2h_sbp`, `pi95_t2h_glucose`, etc.

**Example:** Simulated HR = 82 bpm, n_events = 150, Δ = -8 bpm
- σ_ATE = 8 / √150 = 0.65 bpm
- σ_GRU = 6.83 bpm
- σ_total = √(0.65² + 6.83²) = 6.86 bpm
- PI_95 = ±1.96 × 6.86 = **±13.4 bpm** → Clinician sees: `82 ± 13 bpm`

---

## Step 9 — Confidence Scoring (HIGH / MEDIUM / LOW)

Each drug recommendation scenario is assigned a **categorical confidence label** based on the quality of the evidence behind the predicted delta.

### Scoring System:

| Factor | Condition | Points |
|---|---|---|
| Cohort size | n_events ≥ 200 | +2 |
| Cohort size | 50 ≤ n_events < 200 | +1 |
| Cohort size | n_events < 50 | -1 |
| ATE source | Tier 2 subgroup match used | +1 |
| ATE source | Fell back to Tier 1 population ATE | -1 |

### Label thresholds:
| Score | Label |
|---|---|
| ≥ 2 | **HIGH** — large matched cohort + subgroup ATE |
| ≥ 0 | **MEDIUM** — moderate evidence |
| < 0 | **LOW** — sparse data, used population fallback |

**Output column added:** `confidence` (HIGH / MEDIUM / LOW)

**Clinical meaning:** Clinician can prioritise HIGH-confidence drug scenarios and treat LOW-confidence ones as indicative only.

---

## Final Output: Per-Drug Scenario CSV

For Patient X with CafeMed recommending [Insulin, Metoprolol, Furosemide]:

| scenario | drug | hr_t0 | hr_t1h | hr_t2h | sbp_t0 | sbp_t1h | sbp_t2h | glucose_t0 | glucose_t1h | glucose_t2h | ... |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Insulin only | 95 | 93 | 92 | 148 | 147 | 146 | 230 | 198 | 170 | ... |
| B | Metoprolol only | 95 | 82 | 78 | 148 | 138 | 132 | 230 | 230 | 230 | ... |
| C | Furosemide only | 95 | 93 | 92 | 148 | 136 | 128 | 230 | 230 | 230 | ... |
| D | All three | 95 | 80 | 75 | 148 | 125 | 115 | 230 | 198 | 170 | ... |

→ Clinician sees all simulated trajectories and selects the safest/most effective scenario.

---

## What is Out of Scope (deliberately excluded)
- **BiLSTM retraining** with drug embeddings: BiLSTM is already trained and validated at 92.1%. Not touched.
- **Full 20-NN nearest-neighbor Tier 2**: Computationally expensive index. Subgroup cells achieve 90% of the benefit with 5% of the work. Full NN = stated as future extension in thesis.
- **G-Net / CRN counterfactual models**: Not applicable to observational data without dose variation sequences.

---

## Implementation Order
1. Extract MIMIC ATE table (Step 1a) — BigQuery script
2. Build PK/PD annotation table (Step 1b) — Python dict from literature
3. Build Subgroup ATE table (Tier 2) — BigQuery stratified query
4. Write modulation rules (Tier 3) — Python rule engine
5. Write simulation loop — apply per patient, per drug, output scenarios CSV
