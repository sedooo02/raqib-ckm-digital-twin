# Digital Twin — Azure Deployment Guide
## Simulation + CafeMed Recommendation Layer

### For: Menna (Azure ML Deployment Team)
### Companion to: AZURE_DEPLOYMENT_GUIDE.md (already deployed)

---

## What This Layer Does

> The existing `inference.py` answers: **"What is wrong with this patient?"**
> This new layer answers: **"What drug should the doctor give — and what will happen?"**

**Flow:**
```
Patient app (real-time vitals) → Azure → CafeMed: "which drugs are appropriate?"
                                       → Simulation: "what happens if we give each drug?"
                                       → Doctor app: drug table with predicted vitals
```

---

## Files to Get (New — Not in the Original Zip)

### Code Files

| File | Why You Need It |
|------|----------------|
| `inference_simulation.py` | **THE MAIN FILE** — `SimulationPredictor` class, same pattern as `inference.py` |
| `tier3_modulation.py` | Clinical modulation rules — dependency of `inference_simulation.py` |

### Data Files (place in the same `/app/` root folder — next to `inference_simulation.py`)

| File | Description |
|------|-------------|
| `final_drug_table.csv` | 62 drugs with ATE deltas, PK/PD onset/duration, drug class |
| `drug_subgroup_ate.csv` | Personalised ATE per patient subgroup (CKD × Diabetes × Age) |
| `cafemed_bridge_output.csv` | Pre-computed CafeMed recommendations for 6,271 MIMIC patients |

### CafeMed Model Files (place in `cafemed_data/` subfolder)

| File | Description |
|------|-------------|
| `cafemed_best_model.pth` | CafeMed model weights (PyTorch) |
| `cafemed_data/vocabs.json` | Diagnosis + procedure + medication vocabularies |
| `cafemed_data/med_index_to_name.json` | Drug index → drug name mapping |
| `cafemed_data/dataset_summary.json` | Vocabulary sizes (required to build model) |
| `cafemed_data/ddi_A_final.npy` | Drug-Drug Interaction adjacency matrix |

> **Note:** `Diag_Med_causal_effect.pkl` and `Proc_Med_causal_effect.pkl` are causal prior matrices
> generated during training in Colab. They are **not required** for deployment — the model
> automatically falls back to zero matrices if not present. This has no effect on the demo
> because `cafemed_bridge_output.csv` was already computed with them in Colab.

### From the Original Zip (already deployed — no need to re-copy)

| File | Used For |
|------|---------|
| `digital_twin_models/prognosis_results/forecaster_seq2seq_gru_model.pt` | GRU vital baseline (no-drug forecast) |
| `digital_twin_models/prognosis_results/forecast_means.npy` | GRU normalization stats |
| `digital_twin_models/prognosis_results/forecast_stds.npy` | GRU normalization stats |

---

## Expected Folder Structure on Azure

```
/app/
├── inference_simulation.py         ← new main file
├── tier3_modulation.py             ← dependency
├── final_drug_table.csv
├── drug_subgroup_ate.csv
├── cafemed_bridge_output.csv
├── cafemed_best_model.pth
├── cafemed_data/
│   ├── vocabs.json
│   ├── med_index_to_name.json
│   ├── dataset_summary.json
│   └── ddi_A_final.npy
└── digital_twin_models/
    └── prognosis_results/
        ├── forecaster_seq2seq_gru_model.pt
        ├── forecast_means.npy
        └── forecast_stds.npy
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install torch numpy pandas scikit-learn
```

### 2. Set Environment Variable (instead of hardcoded path)

```bash
export DIGITAL_TWIN_DIR=/app
```

### 3. Import and Initialise

```python
import os
from inference_simulation import SimulationPredictor

BASE = os.environ.get("DIGITAL_TWIN_DIR", "./")

sim = SimulationPredictor(
    models_dir      = os.path.join(BASE, "digital_twin_models"),
    drug_tables_dir = BASE,
    cafemed_csv     = os.path.join(BASE, "cafemed_bridge_output.csv"),
    mimic_id_map    = {}   # optional: {patient_id -> stay_id} for MIMIC demo patients
)
```

### 4. Run Prediction

```python
import numpy as np

# 12 sequential vital readings from the patient app
# Columns: [HR, SBP, DBP, SpO2, RR, Temp(°C), Glucose(mg/dL)]
vitals_12h = np.array([
    [72, 118, 78, 98, 16, 36.7, 105],
    [74, 122, 80, 97, 17, 36.8, 108],
    [76, 126, 82, 97, 18, 36.9, 112],
    [78, 130, 84, 96, 18, 37.0, 118],
    [80, 134, 86, 96, 19, 37.1, 124],
    [82, 138, 88, 95, 20, 37.2, 130],
    [84, 140, 89, 95, 20, 37.2, 134],
    [86, 142, 90, 94, 21, 37.3, 138],
    [88, 144, 91, 94, 22, 37.4, 142],
    [90, 146, 92, 93, 22, 37.4, 146],
    [92, 148, 93, 93, 23, 37.5, 150],
    [95, 150, 95, 92, 24, 37.6, 155],
])

patient_static = {
    "age":             68,
    "has_diabetes":    1,
    "has_hypertension":1,
    "has_ckd":         1,
    "on_dialysis":     0,
    "creatinine":      2.1,
    "egfr":            28.0,
    "potassium":       4.8,
}

result = sim.predict(
    vitals_12h     = vitals_12h,
    patient_static = patient_static,
    patient_id     = "P12345",   # internal patient ID
    cafemed_drugs  = None        # None = auto-resolve CafeMed
)
```

---

## Understanding the Output

```python
print(result["cafemed_source"])
# → "mimic_lookup"        patient found in pre-computed MIMIC recommendations
# → "condition_shortlist" new patient — filtered by conditions (has_ckd, has_diabetes, ...)
# → "caller_override"     cafemed_drugs list was passed directly by caller

print(result["cafemed"]["recommended_drugs"])
# → ["Insulin", "Furosemide", "Lisinopril", "Heparin"]

for drug in result["simulation"]:
    print(drug["drug"], drug["display_mode"], drug["sim_sbp_t2h"])
```

### Full JSON Response Structure

```json
{
  "cafemed_source": "mimic_lookup",
  "cafemed": {
    "recommended_drugs": ["Insulin", "Furosemide", "Lisinopril"],
    "ddi_safe": true,
    "ddi_pairs": 0,
    "n_visits": 4,
    "single_visit_warning": false,
    "top5": "Insulin(0.98);Furosemide(0.91);Lisinopril(0.82);..."
  },
  "simulation": [
    {
      "drug": "Furosemide",
      "drug_class": "Loop Diuretic",
      "confidence": "HIGH",
      "acute_effect": true,
      "display_mode": "trajectory",
      "safety_note": "",
      "modulation_notes": "Renal attenuation x0.4 (eGFR=28 < 30)",
      "t0_sbp": 150.0,
      "baseline_sbp_t2h": 152.3,
      "sim_sbp_t1h": 146.1,
      "sim_sbp_t2h": 139.8,
      "pi95_sbp": 21.2,
      "t0_heart_rate": 95.0,
      "baseline_heart_rate_t2h": 93.1,
      "sim_heart_rate_t2h": 91.4,
      "pi95_heart_rate": 13.4,
      "t0_glucose": 155.0,
      "baseline_glucose_t2h": 158.2,
      "sim_glucose_t2h": 155.1,
      "pi95_glucose": 34.9
    },
    {
      "drug": "Lisinopril",
      "drug_class": "ACE Inhibitor",
      "confidence": "LOW",
      "acute_effect": false,
      "display_mode": "safety_card",
      "safety_note": "No acute vital effect expected. Full BP effect in 2-4 weeks.",
      "modulation_notes": "Trend T2 (ACC/AHA 2017): falling SBP → antihypertensive attenuated",
      "sim_sbp_t2h": 152.1,
      "pi95_sbp": 21.2
    }
  ]
}
```

---

## UI Rendering Rules (for the App Team)

| `display_mode` | What to Render |
|---|---|
| `"trajectory"` | Line graph: T0 → T+1h → T+2h for SBP, HR, Glucose + shaded ±PI band |
| `"safety_card"` | Card with drug name, `safety_note`, DDI status. No graph. |

> **Do not render a trajectory graph for `display_mode: "safety_card"` drugs.**
> They will show flat lines and look like bugs.

---

## Azure ML Deployment

### score.py (Azure ML Online Endpoint)

```python
import os, json
import numpy as np
from inference_simulation import SimulationPredictor

sim = None

def init():
    global sim
    BASE = os.environ.get("DIGITAL_TWIN_DIR",
                          os.getenv("AZUREML_MODEL_DIR", "./"))
    sim = SimulationPredictor(
        models_dir      = os.path.join(BASE, "digital_twin_models"),
        drug_tables_dir = BASE,
        cafemed_csv     = os.path.join(BASE, "cafemed_bridge_output.csv"),
    )

def run(raw_data):
    data           = json.loads(raw_data)
    vitals_12h     = np.array(data["vitals_12h"])     # (12, 7)
    patient_static = data["patient_static"]            # dict
    patient_id     = data.get("patient_id", None)
    cafemed_drugs  = data.get("cafemed_drugs", None)   # None or list

    result = sim.predict(
        vitals_12h     = vitals_12h,
        patient_static = patient_static,
        patient_id     = patient_id,
        cafemed_drugs  = cafemed_drugs,
    )
    return json.dumps(result)
```

### Azure Functions (serverless)

```python
import azure.functions as func
import json, numpy as np, os
from inference_simulation import SimulationPredictor

BASE = os.environ.get("DIGITAL_TWIN_DIR", "./")
sim  = SimulationPredictor(
    models_dir      = os.path.join(BASE, "digital_twin_models"),
    drug_tables_dir = BASE,
    cafemed_csv     = os.path.join(BASE, "cafemed_bridge_output.csv"),
)

def main(req: func.HttpRequest) -> func.HttpResponse:
    data   = req.get_json()
    result = sim.predict(
        vitals_12h     = np.array(data["vitals_12h"]),
        patient_static = data["patient_static"],
        patient_id     = data.get("patient_id"),
        cafemed_drugs  = data.get("cafemed_drugs"),
    )
    return func.HttpResponse(json.dumps(result), mimetype="application/json")
```

---

## API Endpoint to Create

| Endpoint | Method | Input | Output |
|----------|--------|-------|--------|
| `/api/simulate` | POST | `vitals_12h (12×7)` + `patient_static` + `patient_id` | Full simulation JSON |

### Request Body Example

```json
{
  "patient_id": "P12345",
  "vitals_12h": [
    [72, 118, 78, 98, 16, 36.7, 105],
    [74, 122, 80, 97, 17, 36.8, 108],
    "... 10 more rows ..."
  ],
  "patient_static": {
    "age": 68,
    "has_diabetes": 1,
    "has_hypertension": 1,
    "has_ckd": 1,
    "on_dialysis": 0,
    "creatinine": 2.1,
    "egfr": 28.0,
    "potassium": 4.8
  },
  "cafemed_drugs": null
}
```

---

## Vital Sign Column Order (SAME as inference.py — IMPORTANT)

| Index | Vital | Unit | Normal Range |
|-------|-------|------|-------------|
| 0 | heart_rate | bpm | 60–100 |
| 1 | sbp | mmHg | 90–140 |
| 2 | dbp | mmHg | 60–90 |
| 3 | spo2 | % | 94–100 |
| 4 | resp_rate | /min | 12–20 |
| 5 | temp_c | °C | 36.0–37.5 |
| 6 | glucose | mg/dL | 70–180 |

---

## CafeMed Source — What It Means

| `cafemed_source` value | Meaning | Trust Level |
|---|---|---|
| `"mimic_lookup"` | Patient found in pre-computed MIMIC data (6,271 patients) | Highest |
| `"condition_shortlist"` | New patient — drugs filtered by conditions | Good enough for demo |
| `"caller_override"` | Caller passed `cafemed_drugs` list directly | Caller's responsibility |

> For the thesis demo, `"mimic_lookup"` is the primary mode.
> For new patients, `"condition_shortlist"` always returns 5–8 clinically relevant drugs.

---

## Confidence Score — What It Means

| Value | Meaning | Recommended UI |
|---|---|---|
| `HIGH` | Large matched cohort (≥200 events) + personalised subgroup ATE | Show prominently |
| `MEDIUM` | Moderate cohort (50–199 events) | Show with note |
| `LOW` | Small cohort or population fallback | Show with caution label |
