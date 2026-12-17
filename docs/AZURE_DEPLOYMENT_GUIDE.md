# Digital Twin — Azure Deployment Guide

## For: Your Colleague Working on Azure ML

---

## What You Need

### Files to Get from Colab (the zip file)

```
digital_twin_models.zip
├── risk_models_v2/
│   ├── risk_model_v2.pkl           ← Risk: Stable/Critical (CatBoost, 94.3%)
│   ├── feature_importance.csv      ← SHAP feature rankings
│   └── training_summary.json       ← Model metadata
├── diagnosis_results_v2/
│   ├── diagnosis_*.pkl (5 files)   ← CKM Triad + Complications (97-99%)
│   └── diagnosis_summary.json
├── risk_results_v2/
│   ├── trajectory_BiLSTM_48h.pt    ← Risk from vitals (BiLSTM, 92.1%)
│   └── trajectory_GRU_*.pt         ← Alternative GRU models
├── diagnosis_realtime_v2/
│   ├── realtime_gru_model.pt       ← Vital anomaly detection (GRU, 82.7%)
│   ├── realtime_means.npy          ← Normalization: mean per vital
│   └── realtime_stds.npy           ← Normalization: std per vital
├── prognosis_results/
│   ├── prognosis_Simple_GRU.pt     ← 6h vital forecast (Seq2Seq GRU)
│   └── prognosis_Seq2Seq_GRU.pt
├── driver_analysis/
│   └── patient_driver_reports.json ← SHAP subsystem breakdowns
└── diagnosis_feature_sets.json     ← Feature exclusion lists per target
```

### Files from Local Machine (not in zip)

| File | Why She Needs It |
|------|-----------------|
| `inference.py` | **THE MAIN FILE** — contains all model classes + `DigitalTwinPredictor` class |
| `AI_Pipeline_Results_Report_v2.md` | Understand what each model does |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install torch numpy scikit-learn catboost xgboost lightgbm
```

### 2. Use the Inference Module

```python
from inference import DigitalTwinPredictor

# Point to extracted zip folder
predictor = DigitalTwinPredictor('./digital_twin_models')
```

### 3. Make Predictions

#### From Sensor Data (12 readings from MAX/CGM sensors)

```python
import numpy as np

# 12 sequential readings: [HR, SBP, DBP, SpO2, RR, Temp, Glucose]
sensor_readings = np.array([
    [72, 118, 78, 98, 16, 36.7, 105],
    [74, 120, 80, 97, 17, 36.8, 108],
    [73, 119, 79, 98, 16, 36.7, 106],
    [75, 122, 81, 97, 18, 36.9, 110],
    [78, 125, 83, 96, 19, 37.0, 115],
    [80, 128, 85, 96, 20, 37.1, 120],
    [82, 130, 87, 95, 21, 37.2, 125],
    [85, 132, 88, 95, 22, 37.3, 130],
    [88, 135, 90, 94, 23, 37.4, 135],
    [90, 138, 92, 94, 24, 37.5, 140],
    [92, 140, 93, 93, 25, 37.6, 145],
    [95, 142, 95, 93, 26, 37.7, 150],
])

# Detect anomalies per vital
anomalies = predictor.predict_realtime_diagnosis(sensor_readings)
# Returns: {'heart_rate': {'status': 'Normal', 'confidence': 0.92}, ...}

# Forecast next 6 hours
forecast = predictor.predict_prognosis(sensor_readings)
# Returns: {'heart_rate': [96, 97, 98, 99, 100, 101], ...}
```

#### From Patient Record (static features)

```python
# Patient's lab/medication/demographic data (63 features)
patient = {
    'age': 65,
    'gender': 1,
    'has_diabetes': 1,
    'has_hypertension': 1,
    'has_ckd': 0,
    'lab_creatinine': 1.8,
    'lab_hba1c': 7.2,
    'vital_heart_rate': 88,
    'vital_sbp': 142,
    # ... (all 63 features)
}

# Risk assessment
risk = predictor.predict_risk_snapshot(patient)
# Returns: {'label': 'Critical', 'probability': {'Critical': 0.82, 'Stable': 0.18}}

# CKM detection
diagnosis = predictor.predict_diagnosis(patient)
# Returns: {'has_diabetes': {'detected': True, 'probability': 0.95}, ...}
```

---

## Azure ML Deployment Steps

### Option A: Azure ML Online Endpoint

```python
# score.py (Azure ML scoring script)
import json
from inference import DigitalTwinPredictor

predictor = None

def init():
    global predictor
    model_dir = os.getenv('AZUREML_MODEL_DIR', './digital_twin_models')
    predictor = DigitalTwinPredictor(model_dir)

def run(raw_data):
    data = json.loads(raw_data)
    sensor_readings = data.get('vitals')       # shape (12, 7)
    patient_record = data.get('static', None)   # dict of 63 features

    result = {}
    if sensor_readings:
        result['anomalies'] = predictor.predict_realtime_diagnosis(sensor_readings)
        result['forecast'] = predictor.predict_prognosis(sensor_readings)
    if patient_record:
        result['risk'] = predictor.predict_risk_snapshot(patient_record)
        result['diagnosis'] = predictor.predict_diagnosis(patient_record)

    return json.dumps(result)
```

### Option B: Azure Functions (serverless)

```python
import azure.functions as func
from inference import DigitalTwinPredictor

predictor = DigitalTwinPredictor('./models')

def main(req: func.HttpRequest) -> func.HttpResponse:
    data = req.get_json()
    result = predictor.predict_realtime_diagnosis(data['vitals'])
    return func.HttpResponse(json.dumps(result), mimetype='application/json')
```

---

## API Endpoints to Create

| Endpoint | Method | Input | Output |
|----------|--------|-------|--------|
| `/api/risk` | POST | 63 static features | `{label, probability}` |
| `/api/diagnosis` | POST | 63 static features | `{target: {detected, probability}}` |
| `/api/realtime` | POST | 12×7 vitals array | `{vital: {status, confidence}}` |
| `/api/forecast` | POST | 12×7 vitals array | `{vital: [6 values]}` |
| `/api/predict_all` | POST | static + vitals | All of the above |

---

## Vital Sign Column Order (IMPORTANT!)

The sensor data must be in this exact order:

| Index | Vital | Unit | Normal Range |
|-------|-------|------|-------------|
| 0 | heart_rate | bpm | 60-100 |
| 1 | sbp | mmHg | 90-140 |
| 2 | dbp | mmHg | 60-90 |
| 3 | spo2 | % | 94-100 |
| 4 | resp_rate | /min | 12-20 |
| 5 | temp_c | °C | 36.0-37.5 |
| 6 | glucose | mg/dL | 70-180 |
