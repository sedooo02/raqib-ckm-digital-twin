"""
Digital Twin Inference Module
=============================
Ready-to-use functions for Azure ML deployment.
Load trained models and make predictions for a single patient.

Usage:
    from inference import DigitalTwinPredictor
    predictor = DigitalTwinPredictor(models_dir='./digital_twin_models')
    result = predictor.predict_all(patient_static, patient_vitals)
"""

import pickle
import json
import numpy as np
import os

# PyTorch (required for time-series models)
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# MODEL ARCHITECTURE DEFINITIONS (required to load .pt files)
# =============================================================================

class GRUContext(nn.Module):
    """Risk trajectory model: GRU for vitals + static feature fusion."""
    def __init__(self, n_vitals=7, n_static=63, hidden_size=64,
                 static_embed=32, n_classes=2, dropout=0.3, bidirectional=False):
        super().__init__()
        self.bidirectional = bidirectional
        direction_mult = 2 if bidirectional else 1
        self.gru = nn.GRU(n_vitals, hidden_size, num_layers=2,
                          batch_first=True, dropout=dropout, bidirectional=bidirectional)
        self.static_encoder = nn.Sequential(
            nn.Linear(n_static, static_embed * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(static_embed * 2, static_embed), nn.ReLU(), nn.Dropout(dropout),
        )
        fusion_size = hidden_size * direction_mult + static_embed
        self.classifier = nn.Sequential(
            nn.Linear(fusion_size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )

    def forward(self, vitals, static):
        gru_out, _ = self.gru(vitals)
        temporal_repr = gru_out[:, -1, :]
        static_repr = self.static_encoder(static)
        combined = torch.cat([temporal_repr, static_repr], dim=1)
        return self.classifier(combined)


class MultiHeadClassifier(nn.Module):
    """Base class for realtime diagnosis with 7 per-vital classification heads."""
    VITAL_COLS = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']
    N_CLASSES = {v: 2 for v in VITAL_COLS}  # Binary: Normal vs Abnormal

    def __init__(self, shared_dim):
        super().__init__()
        self.shared_fc = nn.Sequential(
            nn.Linear(shared_dim, 128), nn.ReLU(), nn.Dropout(0.2)
        )
        self.heads = nn.ModuleDict()
        for vital in self.VITAL_COLS:
            self.heads[vital] = nn.Linear(128, self.N_CLASSES[vital])

    def classify(self, shared_features):
        h = self.shared_fc(shared_features)
        return {vital: self.heads[vital](h) for vital in self.VITAL_COLS}


class GRUClassifier(MultiHeadClassifier):
    """GRU encoder + 7 binary classification heads for realtime diagnosis."""
    def __init__(self, n_features=7, hidden=64):
        super().__init__(shared_dim=hidden)
        self.gru1 = nn.GRU(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, return_attention=False):
        out, _ = self.gru1(x)
        out = self.dropout(out[:, -1, :])
        return self.classify(out)


class Seq2SeqGRU(nn.Module):
    """Prognosis forecaster: Seq2Seq GRU encoder-decoder."""
    def __init__(self, n_features=7, hidden=64, forecast_steps=6):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.n_features = n_features
        self.encoder = nn.GRU(n_features, hidden, batch_first=True, num_layers=2, dropout=0.2)
        self.decoder = nn.GRU(n_features, hidden, batch_first=True, num_layers=2, dropout=0.2)
        self.output = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_features)
        )

    def forward(self, x, target=None, teacher_forcing_ratio=0.0):
        _, hidden = self.encoder(x)
        predictions = []
        decoder_input = x[:, -1:, :]
        for t in range(self.forecast_steps):
            out, hidden = self.decoder(decoder_input, hidden)
            pred = self.output(out)
            predictions.append(pred)
            if target is not None and np.random.random() < teacher_forcing_ratio:
                decoder_input = target[:, t:t+1, :]
            else:
                decoder_input = pred
        return torch.cat(predictions, dim=1)


# =============================================================================
# MAIN PREDICTOR CLASS
# =============================================================================

class DigitalTwinPredictor:
    """
    Complete Digital Twin prediction interface.

    Args:
        models_dir: path to the extracted digital_twin_models/ folder

    Example:
        predictor = DigitalTwinPredictor('./digital_twin_models')

        # Snapshot predictions (from lab/med/vitals data)
        risk = predictor.predict_risk_snapshot(patient_features_dict)
        diagnosis = predictor.predict_diagnosis(patient_features_dict)

        # Time-series predictions (from sensor readings)
        trajectory = predictor.predict_risk_trajectory(vitals_12h, static_features)
        anomalies = predictor.predict_realtime_diagnosis(vitals_12_readings)
        forecast = predictor.predict_prognosis(vitals_12_readings)
    """

    def __init__(self, models_dir):
        self.models_dir = models_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_models()

    def _load_models(self):
        """Load all trained models."""
        print("Loading Digital Twin models...")

        # 1. Risk Snapshot (CatBoost pickle)
        risk_path = os.path.join(self.models_dir, 'risk_models_v2', 'risk_model_v2.pkl')
        if os.path.exists(risk_path):
            with open(risk_path, 'rb') as f:
                risk_artifacts = pickle.load(f)
            self.risk_model = risk_artifacts['model']
            self.risk_features = risk_artifacts['feature_names']
            self.risk_classes = risk_artifacts['classes']
            self.risk_imputer = risk_artifacts['imputer']
            self.risk_le = risk_artifacts['label_encoder']
            print(f"  ✅ Risk Snapshot: {risk_artifacts['model_name']} ({risk_artifacts['accuracy']:.1%})")
        else:
            self.risk_model = None
            print("  ❌ Risk Snapshot: not found")

        # 2. Diagnosis Snapshot (per-target CatBoost pickles)
        diag_dir = os.path.join(self.models_dir, 'diagnosis_results_v2')
        self.diagnosis_models = {}
        if os.path.exists(diag_dir):
            for f in os.listdir(diag_dir):
                if f.startswith('target_') and f.endswith('_model.pkl'):
                    target_name = f.replace('target_', '').replace('_model.pkl', '')
                    artifacts = {}
                    
                    with open(os.path.join(diag_dir, f), 'rb') as fp:
                        artifacts['model'] = pickle.load(fp)
                    
                    feature_file = os.path.join(diag_dir, f.replace('_model.pkl', '_features.json'))
                    if os.path.exists(feature_file):
                        with open(feature_file, 'r') as fp:
                            artifacts['feature_names'] = json.load(fp)
                    else:
                        artifacts['feature_names'] = self.risk_features if hasattr(self, 'risk_features') and self.risk_features else None
                        
                    artifacts['optimal_threshold'] = 0.5  # default if not found
                    
                    self.diagnosis_models[target_name] = artifacts
            print(f"  ✅ Diagnosis Snapshot: {len(self.diagnosis_models)} targets loaded")
        else:
            print("  ❌ Diagnosis Snapshot: not found")

        # 3. Risk Trajectory (PyTorch BiLSTM)
        traj_path = os.path.join(self.models_dir, 'risk_results_v2', 'trajectory_BiLSTM_48h.pt')
        if os.path.exists(traj_path):
            self.trajectory_model = GRUContext(
                n_vitals=7, n_static=63, hidden_size=64,
                static_embed=32, n_classes=2, dropout=0.3, bidirectional=True
            )
            self.trajectory_model.load_state_dict(
                torch.load(traj_path, map_location=self.device, weights_only=True)
            )
            self.trajectory_model.eval().to(self.device)
            print("  ✅ Risk Trajectory: BiLSTM @ 48h")
        else:
            self.trajectory_model = None
            print("  ❌ Risk Trajectory: not found")

        # 4. Realtime Diagnosis (PyTorch GRU)
        rt_dir = os.path.join(self.models_dir, 'diagnosis_realtime_v2')
        rt_path = os.path.join(rt_dir, 'realtime_gru_model.pt')
        if os.path.exists(rt_path):
            self.realtime_model = GRUClassifier(n_features=7, hidden=64)
            self.realtime_model.load_state_dict(
                torch.load(rt_path, map_location=self.device, weights_only=True)
            )
            self.realtime_model.eval().to(self.device)
            self.rt_means = np.load(os.path.join(rt_dir, 'realtime_means.npy'))
            self.rt_stds = np.load(os.path.join(rt_dir, 'realtime_stds.npy'))
            print("  ✅ Realtime Diagnosis: GRU (Normal/Abnormal)")
        else:
            self.realtime_model = None
            print("  ❌ Realtime Diagnosis: not found")

        # 5. Prognosis Forecaster (PyTorch Seq2Seq)
        prog_dir = os.path.join(self.models_dir, 'prognosis_results')
        prog_path = os.path.join(prog_dir, 'forecaster_seq2seq_gru_model.pt')
        if not os.path.exists(prog_path):
            prog_path = os.path.join(prog_dir, 'prognosis_Seq2Seq_GRU.pt')
        if os.path.exists(prog_path):
            self.prognosis_model = Seq2SeqGRU(n_features=7, hidden=64, forecast_steps=6)
            self.prognosis_model.load_state_dict(
                torch.load(prog_path, map_location=self.device, weights_only=True)
            )
            self.prognosis_model.eval().to(self.device)
            # Load normalization stats
            self.prog_means = np.load(os.path.join(prog_dir, 'forecast_means.npy'))
            self.prog_stds = np.load(os.path.join(prog_dir, 'forecast_stds.npy'))
            print("  ✅ Prognosis Forecaster: Seq2Seq GRU (6h ahead)")
        else:
            self.prognosis_model = None
            print("  ❌ Prognosis Forecaster: not found")

        print("Models loaded!\n")

    # ----- PREDICTION METHODS -----

    def predict_risk_snapshot(self, patient_features):
        """
        Predict risk from static patient data.

        Args:
            patient_features: dict or array of 63 features
                              (same order as self.risk_features)
        Returns:
            dict with: label ('Stable'/'Critical'), probability, confidence
        """
        if self.risk_model is None:
            return {'error': 'Risk model not loaded'}

        if isinstance(patient_features, dict):
            X = np.array([[patient_features.get(f, 0) for f in self.risk_features]])
        else:
            X = np.array(patient_features).reshape(1, -1)

        try:
            X = self.risk_imputer.transform(X)
        except Exception as e:
            # Graceful fallback if scikit-learn version mismatch on unpickled SimpleImputer
            import pandas as pd
            X = np.nan_to_num(X, nan=0.0)
        proba = self.risk_model.predict_proba(X)[0]
        pred_idx = np.argmax(proba)
        label = self.risk_classes[pred_idx]

        return {
            'label': str(label),
            'probability': {str(c): round(float(p), 4) for c, p in zip(self.risk_classes, proba)},
            'confidence': round(float(max(proba)), 4),
        }

    def predict_diagnosis(self, patient_features):
        """
        Detect CKM conditions from static patient data.

        Returns:
            dict per target: {target_name: {detected: bool, probability: float}}
        """
        if not self.diagnosis_models:
            return {'error': 'Diagnosis models not loaded'}

        results = {}
        for target_name, artifacts in self.diagnosis_models.items():
            if isinstance(artifacts, dict):
                model = artifacts['model']
                features = artifacts.get('feature_names', self.risk_features)
                threshold = artifacts.get('optimal_threshold', 0.5)
            else:
                model = artifacts
                features = self.risk_features if hasattr(self, 'risk_features') and self.risk_features else None
                threshold = 0.5
            
            if features is None:
                # If we still don't have feature names, gracefully skip or rely on dict indexing if possible
                continue

            if isinstance(patient_features, dict):
                X = np.array([[patient_features.get(f, 0) for f in features]])
            else:
                X = np.array(patient_features).reshape(1, -1)

            proba = model.predict_proba(X)[0][1]  # probability of positive class
            results[target_name] = {
                'detected': bool(proba >= threshold),
                'probability': round(float(proba), 4),
                'threshold': round(float(threshold), 4),
            }

        return results

    def predict_risk_trajectory(self, vitals_sequence, static_features):
        """
        Predict risk from vital sign time-series + static features.

        Args:
            vitals_sequence: array shape (T, 7) — T hourly readings,
                             columns: [HR, SBP, DBP, SpO2, RR, Temp, Glucose]
            static_features: array shape (63,) — static patient features

        Returns:
            dict with: label, probability, confidence
        """
        if self.trajectory_model is None:
            return {'error': 'Trajectory model not loaded'}

        vitals = torch.FloatTensor(vitals_sequence).unsqueeze(0).to(self.device)
        static = torch.FloatTensor(static_features).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.trajectory_model(vitals, static)
            proba = F.softmax(logits, dim=1).cpu().numpy()[0]

        classes = ['Critical', 'Stable']
        pred_idx = np.argmax(proba)

        return {
            'label': classes[pred_idx],
            'probability': {c: round(float(p), 4) for c, p in zip(classes, proba)},
            'confidence': round(float(max(proba)), 4),
        }

    def predict_realtime_diagnosis(self, vitals_12_readings):
        """
        Detect vital sign anomalies from 12 sequential readings.

        Args:
            vitals_12_readings: array shape (12, 7)
                columns: [HR, SBP, DBP, SpO2, RR, Temp, Glucose]

        Returns:
            dict per vital: {vital_name: {status: 'Normal'/'Abnormal', confidence}}
        """
        if self.realtime_model is None:
            return {'error': 'Realtime model not loaded'}

        X = (np.array(vitals_12_readings) - self.rt_means) / self.rt_stds
        X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)

        vitals = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']
        classes = ['Abnormal', 'Normal']

        with torch.no_grad():
            outputs = self.realtime_model(X_tensor)

        results = {}
        for vital in vitals:
            proba = F.softmax(outputs[vital], dim=1).cpu().numpy()[0]
            pred_idx = np.argmax(proba)
            results[vital] = {
                'status': classes[pred_idx],
                'confidence': round(float(max(proba)), 4),
                'abnormal_probability': round(float(proba[0]), 4),
            }

        return results

    def predict_prognosis(self, vitals_12_readings):
        """
        Forecast next 6 hours of vital signs.

        Args:
            vitals_12_readings: array shape (12, 7)

        Returns:
            dict with forecasted values per vital for next 6 hours
        """
        if self.prognosis_model is None:
            return {'error': 'Prognosis model not loaded'}

        # Normalize input
        X = (np.array(vitals_12_readings) - self.prog_means) / self.prog_stds
        X = torch.FloatTensor(X).unsqueeze(0).to(self.device)

        with torch.no_grad():
            forecast = self.prognosis_model(X).cpu().numpy()[0]  # (6, 7)
            
        # Denormalize output
        forecast = forecast * self.prog_stds + self.prog_means

        vitals = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']
        results = {}
        for i, vital in enumerate(vitals):
            results[vital] = [round(float(v), 2) for v in forecast[:, i]]

        return results

    def predict_all(self, patient_static_dict, vitals_12_readings):
        """
        Run ALL predictions for one patient.

        Args:
            patient_static_dict: dict of 63 static features
            vitals_12_readings: array (12, 7) of recent vital readings

        Returns:
            Complete patient assessment dict
        """
        return {
            'risk_snapshot': self.predict_risk_snapshot(patient_static_dict),
            'diagnosis': self.predict_diagnosis(patient_static_dict),
            'realtime_diagnosis': self.predict_realtime_diagnosis(vitals_12_readings),
            'prognosis_6h': self.predict_prognosis(vitals_12_readings),
        }


# =============================================================================
# QUICK TEST
# =============================================================================

if __name__ == '__main__':
    # Test with dummy data
    predictor = DigitalTwinPredictor('./digital_twin_models')

    # Dummy 12 sensor readings: [HR, SBP, DBP, SpO2, RR, Temp, Glucose]
    dummy_vitals = np.random.normal(
        loc=[75, 120, 80, 97, 16, 36.8, 110],
        scale=[5, 10, 5, 1, 2, 0.3, 15],
        size=(12, 7)
    )

    result = predictor.predict_realtime_diagnosis(dummy_vitals)
    print("Realtime Diagnosis:")
    for vital, info in result.items():
        print(f"  {vital}: {info['status']} (confidence: {info['confidence']})")

    forecast = predictor.predict_prognosis(dummy_vitals)
    print("\nPrognosis (next 6 hours):")
    for vital, values in forecast.items():
        print(f"  {vital}: {values}")
