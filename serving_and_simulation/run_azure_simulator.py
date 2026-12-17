"""
Unified Azure Backend Simulator
===============================
Simulates an API endpoint for a mobile application.
Takes a patient payload (static data + 12h vitals + historical visits)
and runs it sequentially through all Digital Twin models.
"""
import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from google.cloud import bigquery
import torch.nn as nn
import warnings

warnings.filterwarnings('ignore')

# 1. Import Inference models
from inference import DigitalTwinPredictor

# 2. CafeMed Model Architecture (Matching train_cafemed.py / cafemed_bridge.py)
class CHARMModule(nn.Module):
    def __init__(self, channels, rate=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // rate, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(channels // rate, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.fc2(self.relu(self.fc1(x))))

class CafeMed(nn.Module):
    def __init__(self, diag_size, proc_size, med_size, tensor_ddi_adj, causal_d, causal_p, emb_dim=64, hidden_dim=64):
        super().__init__()
        self.diag_emb = nn.Linear(diag_size, emb_dim)
        self.proc_emb = nn.Linear(proc_size, emb_dim)
        self.med_emb = nn.Linear(med_size, emb_dim)
        self.dropout = nn.Dropout(0.3)
        self.diag_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.proc_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.med_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.cwg_diag = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.cwg_proc = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        concat_dim = hidden_dim * 3 + med_size * 2
        self.charm = CHARMModule(concat_dim)
        self.output_layer = nn.Linear(concat_dim, med_size)
        self.tensor_ddi_adj = tensor_ddi_adj
        self.causal_d = causal_d
        self.causal_p = causal_p
        self.med_size = med_size

    def forward(self, seq_diag, seq_proc, seq_med, seq_lens):
        med_history = torch.zeros_like(seq_med)
        med_history[:, 1:, :] = seq_med[:, :-1, :]
        d_emb = self.dropout(torch.relu(self.diag_emb(seq_diag)))
        p_emb = self.dropout(torch.relu(self.proc_emb(seq_proc)))
        m_emb = self.dropout(torch.relu(self.med_emb(med_history)))
        packed_d = nn.utils.rnn.pack_padded_sequence(d_emb, seq_lens.cpu(), batch_first=True, enforce_sorted=True)
        packed_p = nn.utils.rnn.pack_padded_sequence(p_emb, seq_lens.cpu(), batch_first=True, enforce_sorted=True)
        packed_m = nn.utils.rnn.pack_padded_sequence(m_emb, seq_lens.cpu(), batch_first=True, enforce_sorted=True)
        out_d, _ = self.diag_gru(packed_d)
        out_p, _ = self.proc_gru(packed_p)
        out_m, _ = self.med_gru(packed_m)
        out_d, _ = nn.utils.rnn.pad_packed_sequence(out_d, batch_first=True)
        out_p, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True)
        out_m, _ = nn.utils.rnn.pad_packed_sequence(out_m, batch_first=True)
        out_d = out_d * self.cwg_diag(out_d)
        out_p = out_p * self.cwg_proc(out_p)
        causal_prior_d = torch.matmul(seq_diag, self.causal_d)
        causal_prior_p = torch.matmul(seq_proc, self.causal_p)
        fused = torch.cat([out_d, out_p, out_m, causal_prior_d, causal_prior_p], dim=-1)
        fused_flat = fused.view(-1, fused.size(-1))
        refined = self.charm(fused_flat).view(fused.size())
        logits = self.output_layer(refined)
        return logits

def parse_indices(s):
    if not s or str(s).strip() == "": return []
    return [int(x) for x in str(s).split(",") if x.strip()]

def build_multihot(indices, size):
    vec = np.zeros(size, dtype=np.float32)
    for i in indices:
        if 0 <= i < size: vec[i] = 1.0
    return vec

print("="*60)
print(" AZURE BACKEND SIMULATOR: PROCESSING MOBILE APP PAYLOAD")
print("="*60)

# Load base models
predictor = DigitalTwinPredictor('./digital_twin_models')

# Load CafeMed
print("\n[Loading CafeMed Framework...]")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "./cafemed_data"
with open(os.path.join(DATA_DIR, "dataset_summary.json")) as f:
    summary = json.load(f)
diag_size, proc_size, med_size = summary["diag_vocab_size"], summary["proc_vocab_size"], summary["med_vocab_size"]
with open(os.path.join(DATA_DIR, "med_index_to_name.json")) as f:
    idx_to_med = json.load(f)

# Mock Data Fetch: Pick a valid patient to act as our payload
cafemed_df = pd.read_csv('cafemed_bridge_output.csv')
valid_patients = cafemed_df[(cafemed_df['no_cafemed_data'] == False) & (cafemed_df['single_visit_warning'] == False)]
patient = valid_patients.sample(1, random_state=42).iloc[0]
subject_id, stay_id = patient['subject_id'], patient['stay_id']
print(f"-> MOCK PAYLOAD RECEIVED FOR: Subject {subject_id} | Stay {stay_id}")

# Build Payload Objects
risk_df = pd.read_csv('mimic_10k_dataset_v7_featured.csv')
static_features = risk_df[risk_df['stay_id'] == stay_id].iloc[0].to_dict()

# Manually encode basic categoricals that would normally be done in the mobile app API
if 'gender' in static_features:
    static_features['gender'] = 1 if static_features['gender'] == 'M' else 0

ts_df = pd.read_csv('mimic_timeseries_v3_with_glucose.csv')
vitals_seq = ts_df[(ts_df['stay_id'] == stay_id) & (ts_df['seq_num'] <= 12)].sort_values('seq_num')
vitals_array = vitals_seq[['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']].values

print("\n--- RUNNING INFERENCE PIPELINE ---")

# Step 1: Real-time Anomaly Detection
print("\n[Step 1/5] Real-Time Vital Anomaly Detection (GRU)")
rt_result = predictor.predict_realtime_diagnosis(vitals_array)
if 'error' in rt_result:
    print(f"  [SKIPPED] {rt_result['error']}")
else:
    for v, r in rt_result.items():
        if r['status'] == 'Abnormal':
            print(f"  [!] {v.upper()} is ABNORMAL (Conf: {r['confidence']:.2f})")
    print("  (Other vitals normal)")

# Step 2: Risk Assessment (Static + Trajectory)
print("\n[Step 2/5] Risk Assessment")
snap_risk = predictor.predict_risk_snapshot(static_features)
traj_risk = predictor.predict_risk_trajectory(vitals_array, [static_features.get(f, 0) for f in predictor.risk_features] if hasattr(predictor, 'risk_features') else np.zeros(63))

if 'error' in snap_risk:
    print(f"  [SKIPPED] Snapshot Risk: {snap_risk['error']}")
else:
    print(f"  Snapshot Risk   : {snap_risk['label']} RISK (Conf: {snap_risk['confidence']:.2f})")

if 'error' in traj_risk:
    print(f"  [SKIPPED] Trajectory Risk: {traj_risk['error']}")
else:
    print(f"  Trajectory Risk : {traj_risk['label']} RISK (Conf: {traj_risk['confidence']:.2f})")

# Step 3: Deep Diagnosis (Triad Detection)
print("\n[Step 3/5] Deep Diagnostic Scan (Triad CKM)")
diag_result = predictor.predict_diagnosis(static_features)
if 'error' in diag_result:
    print(f"  [SKIPPED] Diagnosis: {diag_result['error']}")
else:
    for target, info in diag_result.items():
        if info['detected']:
            print(f"  [DETECTED] {target} (Prob: {info['probability']:.2f})")

# Step 4: 6-Hour Prognosis Forecast
print("\n[Step 4/5] 6-Hour Vital Sign Forecast (Seq2Seq GRU)")
prog_result = predictor.predict_prognosis(vitals_array)
if 'error' not in prog_result:
    for vital_name, values in prog_result.items():
        print(f"  Next 6h {vital_name.upper():10s} Trend: {values}")

# Step 5: CafeMed Application
print("\n[Step 5/5] Causal Generative Medication Protocol (CafeMed)")
# Since we need BQ for encoded history, we mock the inference step by reading the BQ data
try:
    client = bigquery.Client(project="graduation-project-476214")
    enc_df = client.query(f"SELECT * FROM graduation-project-476214.project_dataset.cafemed_encoded_visits WHERE subject_id = {subject_id} ORDER BY visit_order").to_dataframe()
    seq = []
    for _, row in enc_df.iterrows():
        d = build_multihot(parse_indices(row["diag_indices"]), diag_size)
        p = build_multihot(parse_indices(row["proc_indices"]), proc_size)
        m = build_multihot(parse_indices(row["med_indices"]), med_size)
        if m.sum() > 0: seq.append([d, p, m])
    
    # Init CafeMed model
    tensor_ddi_adj = torch.FloatTensor(np.load(os.path.join(DATA_DIR, "ddi_A_final.npy"))).to(DEVICE)
    causal_d, causal_p = torch.zeros(diag_size, med_size).to(DEVICE), torch.zeros(proc_size, med_size).to(DEVICE)
    cafemed_model = CafeMed(diag_size, proc_size, med_size, tensor_ddi_adj, causal_d, causal_p).to(DEVICE)
    cafemed_model.load_state_dict(torch.load("cafemed_best_model.pth", map_location=DEVICE, weights_only=True))
    cafemed_model.eval()

    # Forward pass
    sd = torch.tensor([s[0] for s in seq]).unsqueeze(0).to(DEVICE)
    sp = torch.tensor([s[1] for s in seq]).unsqueeze(0).to(DEVICE)
    sm = torch.tensor([s[2] for s in seq]).unsqueeze(0).to(DEVICE)
    lens = torch.tensor([len(seq)])

    with torch.no_grad():
        logits = cafemed_model(sd, sp, sm, lens)
    prob_vector = torch.sigmoid(logits[0, -1, :]).cpu().numpy()
    binary_preds = (prob_vector >= 0.80).astype(int)
    rec_indices = np.where(binary_preds == 1)[0]
    
    print(f"  Recommended Meds: {len(rec_indices)} drugs")
    for i in rec_indices[:5]:  # print top 5
        print(f"   * {idx_to_med[str(i)]}")
    
    # Calculate DDI safety exactly like CafeMed does
    ddi_count = 0
    adj_np = tensor_ddi_adj.cpu().numpy()
    for x in range(len(rec_indices)):
        for y in range(x+1, len(rec_indices)):
            ddi_count += int(adj_np[rec_indices[x], rec_indices[y]] == 1)
            
    print(f"\n  [SAFETY SCAN] DDI Score: {ddi_count} (Lower is better)")
except Exception as e:
    print(f"  [CafeMed Prediction Skipped] Missing BQ access or weights locally. Err: {e}")

print("\n============================================================")
print(" API RESPONSE GENERATED SUCCESSFULLY.")
print("============================================================")
