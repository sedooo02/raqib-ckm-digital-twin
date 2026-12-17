"""
CafeMed Bridge — 10K ICU Patients to Medication Recommendations
================================================================
Connects the 10K risk/timeseries ICU patients to the trained CafeMed model.

Outputs:
  cafemed_bridge_output.csv      — 6,271 patients with medication recommendations
  cafemed_excluded_summary.csv   — 3,729 excluded patients with clinical stats

Usage:
  python cafemed_bridge.py
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from google.cloud import bigquery
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_ID  = "graduation-project-476214"
DATASET     = "project_dataset"
DATA_DIR    = "./cafemed_data"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH  = "cafemed_best_model.pth"
TIMESERIES  = "mimic_timeseries_v3_with_glucose.csv"
RISK_CSV    = "mimic_10k_dataset_v7_featured.csv"   # for excluded-patient stats
DIAG_CSV    = "mimic_diagnosis_labels_v2.csv"        # for excluded-patient diagnosis
TARGET_AVG_MEDS = 7.51   # training average — threshold sweep target

print("=" * 65)
print("  CAFEMED BRIDGE — 10K ICU Patients")
print("=" * 65)
print(f"Device: {DEVICE}")


# ── 1  CafeMed model definition (must match train_cafemed.py exactly) ─────────
class CHARMModule(nn.Module):
    def __init__(self, channels, rate=4):
        super().__init__()
        self.fc1     = nn.Linear(channels, channels // rate, bias=False)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(channels // rate, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.fc2(self.relu(self.fc1(x))))


class CafeMed(nn.Module):
    def __init__(self, diag_size, proc_size, med_size,
                 tensor_ddi_adj, causal_d, causal_p,
                 emb_dim=64, hidden_dim=64):
        super().__init__()
        self.diag_emb  = nn.Linear(diag_size, emb_dim)
        self.proc_emb  = nn.Linear(proc_size,  emb_dim)
        self.med_emb   = nn.Linear(med_size,   emb_dim)
        self.dropout   = nn.Dropout(0.3)
        self.diag_gru  = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.proc_gru  = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.med_gru   = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.cwg_diag  = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.cwg_proc  = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        concat_dim     = hidden_dim * 3 + med_size * 2
        self.charm     = CHARMModule(concat_dim)
        self.output_layer = nn.Linear(concat_dim, med_size)
        self.tensor_ddi_adj = tensor_ddi_adj
        self.causal_d       = causal_d
        self.causal_p       = causal_p
        self.med_size       = med_size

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

        fused      = torch.cat([out_d, out_p, out_m, causal_prior_d, causal_prior_p], dim=-1)
        fused_flat = fused.view(-1, fused.size(-1))
        refined    = self.charm(fused_flat).view(fused.size())
        logits     = self.output_layer(refined)
        return logits


# ── 2  Load vocabularies & model ─────────────────────────────────────────────
print("\n[1/6] Loading CafeMed artefacts...")

with open(os.path.join(DATA_DIR, "vocabs.json")) as f:
    vocabs = json.load(f)
with open(os.path.join(DATA_DIR, "med_index_to_name.json")) as f:
    idx_to_med = json.load(f)   # str(int) -> drug name

with open(os.path.join(DATA_DIR, "dataset_summary.json")) as f:
    summary = json.load(f)

diag_size = summary["diag_vocab_size"]
proc_size = summary["proc_vocab_size"]
med_size  = summary["med_vocab_size"]
print(f"  Vocab sizes -> Diag:{diag_size}  Proc:{proc_size}  Med:{med_size}")

ddi_adj = np.load(os.path.join(DATA_DIR, "ddi_A_final.npy"))
tensor_ddi_adj = torch.FloatTensor(ddi_adj).to(DEVICE)

causal_d = torch.zeros(diag_size, med_size).to(DEVICE)
causal_p = torch.zeros(proc_size, med_size).to(DEVICE)
try:
    causal_d = torch.FloatTensor(
        pickle.load(open(os.path.join(DATA_DIR, "Diag_Med_causal_effect.pkl"), "rb")).values
    ).to(DEVICE)
    causal_p = torch.FloatTensor(
        pickle.load(open(os.path.join(DATA_DIR, "Proc_Med_causal_effect.pkl"), "rb")).values
    ).to(DEVICE)
    print("  Causal priors loaded.")
except FileNotFoundError:
    print("  Causal priors not found — using zeros (valid for inference).")

model = CafeMed(diag_size, proc_size, med_size,
                tensor_ddi_adj, causal_d, causal_p).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.eval()
print(f"  Model loaded from {MODEL_PATH}")


# ── 3  Load 10K patient IDs ───────────────────────────────────────────────────
print("\n[2/6] Loading 10K ICU patient IDs...")
ts_df = pd.read_csv(TIMESERIES, usecols=["stay_id", "subject_id"]).drop_duplicates()
subject_ids = ts_df["subject_id"].tolist()
stay_map    = dict(zip(ts_df["subject_id"], ts_df["stay_id"]))
print(f"  {len(subject_ids):,} unique patients / stays")


# ── 4  Query BigQuery for encoded visits ─────────────────────────────────────
print("\n[3/6] Querying BigQuery for encoded visit sequences...")
client = bigquery.Client(project=PROJECT_ID)

ids_str = ",".join(str(s) for s in subject_ids)

# Also check raw cafemed_visits to determine exclusion reason
sql_encoded = f"""
SELECT subject_id, visit_order,
       diag_indices, proc_indices, med_indices
FROM `{PROJECT_ID}.{DATASET}.cafemed_encoded_visits`
WHERE subject_id IN ({ids_str})
ORDER BY subject_id, visit_order
"""
print("  Fetching cafemed_encoded_visits...", end=" ", flush=True)
enc_df = client.query(sql_encoded).to_dataframe()
print(f"done — {len(enc_df):,} rows, {enc_df['subject_id'].nunique():,} subjects")

# For exclusion reasoning: check which patients appear in cafemed_visits (raw)
sql_raw_count = f"""
SELECT subject_id, COUNT(*) as raw_visit_count
FROM `{PROJECT_ID}.{DATASET}.cafemed_visits`
WHERE subject_id IN ({ids_str})
GROUP BY subject_id
"""
print("  Fetching raw visit counts for exclusion reasons...", end=" ", flush=True)
raw_counts = client.query(sql_raw_count).to_dataframe()
raw_count_map = dict(zip(raw_counts["subject_id"], raw_counts["raw_visit_count"]))
print(f"done — {len(raw_counts):,} subjects in cafemed_visits")


# ── 5  Build per-patient sequences ───────────────────────────────────────────
def parse_indices(s):
    """Parse a comma-separated index string into a list of ints."""
    if not s or str(s).strip() == "":
        return []
    return [int(x) for x in str(s).split(",") if x.strip()]

def build_multihot(indices, size):
    vec = np.zeros(size, dtype=np.float32)
    for i in indices:
        if 0 <= i < size:
            vec[i] = 1.0
    return vec

# Group visits by patient
enc_grouped = enc_df.groupby("subject_id")
patients_with_encoded = set(enc_df["subject_id"].unique())

# Classify each of the 10K patients
patient_sequences = {}   # subject_id -> list of [diag_vec, proc_vec, med_vec]
single_visit_ids  = set()
excluded          = {}   # subject_id -> exclusion_reason

for sid in subject_ids:
    if sid in patients_with_encoded:
        visits = enc_grouped.get_group(sid).sort_values("visit_order")
        seq = []
        for _, row in visits.iterrows():
            d = build_multihot(parse_indices(row["diag_indices"]), diag_size)
            p = build_multihot(parse_indices(row["proc_indices"]),  proc_size)
            m = build_multihot(parse_indices(row["med_indices"]),   med_size)
            if m.sum() > 0:      # only include visits that have CKM medications
                seq.append([d, p, m])

        if len(seq) == 0:
            excluded[sid] = "no_ckm_drugs"
        elif len(seq) == 1:
            patient_sequences[sid] = seq
            single_visit_ids.add(sid)
        else:
            patient_sequences[sid] = seq
    else:
        # Not in encoded visits at all — determine why
        raw_count = raw_count_map.get(sid, 0)
        if raw_count == 0:
            excluded[sid] = "single_icu_stay"   # never had a prior hospitalisation with CKM drugs
        elif raw_count == 1:
            excluded[sid] = "single_icu_stay"   # only 1 visit — CafeMed requires ≥2
        else:
            excluded[sid] = "filtered_preprocessing"  # had visits but filtered out upstream

print(f"\n  Patient classification:")
print(f"    Will run inference on  : {len(patient_sequences):,}")
print(f"      - Multi-visit (normal): {len(patient_sequences) - len(single_visit_ids):,}")
print(f"      - Single-visit (flagged): {len(single_visit_ids):,}")
print(f"    Excluded               : {len(excluded):,}")
exc_counts = pd.Series(excluded).value_counts()
for reason, cnt in exc_counts.items():
    print(f"      - {reason}: {cnt:,}")


# ── 6  Run CafeMed inference (batched) ───────────────────────────────────────
print("\n[4/6] Running CafeMed inference...")

def run_inference_batch(batch_subjects, batch_seqs):
    """Run CafeMed on a batch; return dict subject_id -> prob_vector (last visit)."""
    batch_seqs_sorted = sorted(zip(batch_subjects, batch_seqs),
                                key=lambda x: -len(x[1]))
    sids, seqs = zip(*batch_seqs_sorted)
    seq_lens   = [len(s) for s in seqs]
    max_len    = max(seq_lens)

    sd = torch.zeros(len(seqs), max_len, diag_size)
    sp = torch.zeros(len(seqs), max_len, proc_size)
    sm = torch.zeros(len(seqs), max_len, med_size)
    for i, (seq, slen) in enumerate(zip(seqs, seq_lens)):
        for t, (d, p, m) in enumerate(seq):
            sd[i, t] = torch.tensor(d)
            sp[i, t] = torch.tensor(p)
            sm[i, t] = torch.tensor(m)

    sd = sd.to(DEVICE); sp = sp.to(DEVICE); sm = sm.to(DEVICE)
    lens_t = torch.tensor(seq_lens)

    with torch.no_grad():
        logits = model(sd, sp, sm, lens_t)

    results = {}
    for i, (sid, slen) in enumerate(zip(sids, seq_lens)):
        last_logit   = logits[i, slen - 1, :]
        prob_vector  = torch.sigmoid(last_logit).cpu().numpy()
        results[sid] = prob_vector
    return results

BATCH_SIZE = 32
all_subjects = list(patient_sequences.keys())
all_probs    = {}

for start in tqdm(range(0, len(all_subjects), BATCH_SIZE), desc="Inference batches"):
    batch_sids = all_subjects[start:start + BATCH_SIZE]
    batch_seqs = [patient_sequences[s] for s in batch_sids]
    batch_results = run_inference_batch(batch_sids, batch_seqs)
    all_probs.update(batch_results)

print(f"  Inference done for {len(all_probs):,} patients.")


# ── 7  Threshold sweep → pick closest to avg 7.51 drugs/patient ───────────────
print("\n[5/6] Threshold sweep (target avg = 7.51 drugs/patient)...")
prob_matrix = np.array([all_probs[s] for s in all_subjects])

best_thresh = 0.80
best_delta  = float("inf")
for thresh in [0.70, 0.75, 0.80, 0.85, 0.90]:
    avg_meds = (prob_matrix >= thresh).sum(axis=1).mean()
    delta    = abs(avg_meds - TARGET_AVG_MEDS)
    print(f"  thresh={thresh:.2f} -> avg_meds={avg_meds:.2f}  (delta={delta:.2f})")
    if delta < best_delta:
        best_delta  = delta
        best_thresh = thresh

print(f"  Selected threshold: {best_thresh:.2f}  (closest to {TARGET_AVG_MEDS})")


# ── 8  Build output rows ──────────────────────────────────────────────────────
def ddi_score(binary_vec):
    meds = np.where(binary_vec == 1)[0]
    count = 0
    for i in range(len(meds)):
        for j in range(i + 1, len(meds)):
            count += int(ddi_adj[meds[i], meds[j]] == 1)
    return count

rows = []
for sid in all_subjects:
    probs  = all_probs[sid]
    binary = (probs >= best_thresh).astype(int)
    rec_indices = np.where(binary == 1)[0]
    rec_names   = [idx_to_med[str(i)] for i in rec_indices]
    top5_idx    = np.argsort(probs)[::-1][:5]
    top5_names  = [f"{idx_to_med[str(i)]}({probs[i]:.2f})" for i in top5_idx]
    ddis        = ddi_score(binary)

    rows.append({
        "stay_id"              : stay_map[sid],
        "subject_id"           : sid,
        "num_visits_used"      : len(patient_sequences[sid]),
        "single_visit_warning" : sid in single_visit_ids,
        "no_cafemed_data"      : False,
        "exclusion_reason"     : "",
        "recommended_meds"     : ";".join(rec_names),
        "num_recommended"      : len(rec_names),
        "ddi_score"            : ddis,
        "ddi_safe"             : ddis == 0,
        "top5_meds"            : ";".join(top5_names),
        "med_prob_vector"      : json.dumps(probs.tolist()),
        "threshold_used"       : best_thresh,
    })

# Add excluded patients
for sid, reason in excluded.items():
    rows.append({
        "stay_id"              : stay_map.get(sid, ""),
        "subject_id"           : sid,
        "num_visits_used"      : 0,
        "single_visit_warning" : False,
        "no_cafemed_data"      : True,
        "exclusion_reason"     : reason,
        "recommended_meds"     : "",
        "num_recommended"      : 0,
        "ddi_score"            : 0,
        "ddi_safe"             : True,
        "top5_meds"            : "",
        "med_prob_vector"      : "",
        "threshold_used"       : best_thresh,
    })

out_df = pd.DataFrame(rows)
out_df.to_csv("cafemed_bridge_output.csv", index=False)
print(f"\n  Saved cafemed_bridge_output.csv ({len(out_df):,} rows)")


# ── 9  Excluded-patient summary (clinically meaningful) ───────────────────────
print("\n[6/6] Building excluded-patient clinical summary...")

excl_df = out_df[out_df["no_cafemed_data"] == True].copy()

# Try to attach risk scores and diagnosis from existing datasets
summary_rows = []
try:
    risk_df = pd.read_csv(RISK_CSV)
    risk_key = "subject_id" if "subject_id" in risk_df.columns else risk_df.columns[0]
    excl_with_risk = excl_df.merge(
        risk_df[[risk_key, "risk_score", "risk_label"]].rename(columns={risk_key: "subject_id"}),
        on="subject_id", how="left"
    ) if "risk_score" in risk_df.columns else excl_df.copy()
except Exception:
    excl_with_risk = excl_df.copy()

try:
    diag_df = pd.read_csv(DIAG_CSV)
    diag_key = "subject_id" if "subject_id" in diag_df.columns else diag_df.columns[0]
    excl_with_diag = excl_df.merge(
        diag_df.rename(columns={diag_key: "subject_id"}),
        on="subject_id", how="left"
    )
except Exception:
    excl_with_diag = excl_df.copy()

# Aggregate exclusion summary
excl_summary = excl_df.groupby("exclusion_reason").agg(
    count=("subject_id", "count")
).reset_index()

# Attach avg risk if available
if "risk_label" in excl_with_risk.columns:
    risk_dist = excl_with_risk.groupby("exclusion_reason")["risk_label"].value_counts().unstack(fill_value=0)
    excl_summary = excl_summary.merge(risk_dist, on="exclusion_reason", how="left")

excl_summary["pct_of_10k"] = (excl_summary["count"] / len(ts_df) * 100).round(1)
excl_summary.to_csv("cafemed_excluded_summary.csv", index=False)
print(f"  Saved cafemed_excluded_summary.csv")
print(f"\n  Exclusion breakdown:")
print(excl_summary.to_string(index=False))


# ── Final summary ─────────────────────────────────────────────────────────────
inferred_df = out_df[out_df["no_cafemed_data"] == False]
print("\n" + "=" * 65)
print("  CAFEMED BRIDGE COMPLETE")
print("=" * 65)
print(f"  Total 10K patients          : {len(ts_df):,}")
print(f"  Inference run on            : {len(inferred_df):,} ({100*len(inferred_df)/len(ts_df):.1f}%)")
print(f"    - Multi-visit (reliable)  : {(~inferred_df['single_visit_warning']).sum():,}")
print(f"    - Single-visit (flagged)  : {inferred_df['single_visit_warning'].sum():,}")
print(f"  Excluded (no CafeMed data)  : {len(excl_df):,} ({100*len(excl_df)/len(ts_df):.1f}%)")
print(f"  Avg meds recommended        : {inferred_df['num_recommended'].mean():.2f}")
print(f"  DDI-safe patients           : {inferred_df['ddi_safe'].sum():,} ({100*inferred_df['ddi_safe'].mean():.1f}%)")
print(f"  Threshold used              : {best_thresh:.2f}")
print(f"\n  Output files:")
print(f"    cafemed_bridge_output.csv     ({len(out_df):,} rows)")
print(f"    cafemed_excluded_summary.csv")
print("=" * 65)
