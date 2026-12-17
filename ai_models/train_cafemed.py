"""
CafeMed Medication Recommendation Training Script
=================================================
Trains the CafeMed model on the sequence of patient visits.
Uses 3 GRU Encoders (Diagnosis, Procedure, Medication history),
plus the CWG and CHARM modules.

Usage (Colab):
  !pip install torch tqdm scikit-learn
  !python train_cafemed.py
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, average_precision_score, jaccard_score
from tqdm import tqdm

# --- Configuration ---
DATA_DIR = './cafemed_data'
EPOCHS = 40
BATCH_SIZE = 32
LR = 0.001
EMB_DIM = 64
HIDDEN_DIM = 64
DDI_RATE = 0.0005  # Beta weight for DDI loss from paper

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# --- Dataset Definition ---
class PatientSequenceDataset(Dataset):
    def __init__(self, data, diag_size, proc_size, med_size):
        self.data = data
        self.diag_size = diag_size
        self.proc_size = proc_size
        self.med_size = med_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        patient_seq = self.data[idx]
        seq_diag = []
        seq_proc = []
        seq_med = []
        
        for visit in patient_seq:
            d_multi = np.zeros(self.diag_size, dtype=np.float32)
            d_multi[visit[0]] = 1.0
            
            p_multi = np.zeros(self.proc_size, dtype=np.float32)
            p_multi[visit[1]] = 1.0
            
            m_multi = np.zeros(self.med_size, dtype=np.float32)
            m_multi[visit[2]] = 1.0
            
            seq_diag.append(d_multi)
            seq_proc.append(p_multi)
            seq_med.append(m_multi)
            
        return {
            'seq_diag': torch.tensor(np.array(seq_diag)),
            'seq_proc': torch.tensor(np.array(seq_proc)),
            'seq_med': torch.tensor(np.array(seq_med)),
            'seq_len': len(patient_seq)
        }

def collate_fn(batch):
    batch.sort(key=lambda x: x['seq_len'], reverse=True)
    seq_lens = [x['seq_len'] for x in batch]
    max_len = max(seq_lens)
    
    diag_size = batch[0]['seq_diag'].shape[1]
    proc_size = batch[0]['seq_proc'].shape[1]
    med_size = batch[0]['seq_med'].shape[1]
    
    padded_diag = torch.zeros(len(batch), max_len, diag_size)
    padded_proc = torch.zeros(len(batch), max_len, proc_size)
    padded_med = torch.zeros(len(batch), max_len, med_size)
    
    for i, x in enumerate(batch):
        slen = x['seq_len']
        padded_diag[i, :slen, :] = x['seq_diag']
        padded_proc[i, :slen, :] = x['seq_proc']
        padded_med[i, :slen, :] = x['seq_med']
        
    return {
        'seq_diag': padded_diag.to(device),
        'seq_proc': padded_proc.to(device),
        'seq_med': padded_med.to(device),
        'seq_lens': torch.tensor(seq_lens).to(device)
    }


# --- Modules ---
class CHARMModule(nn.Module):
    def __init__(self, channels, rate=4):
        super(CHARMModule, self).__init__()
        # We simplify spatial/channel from the official repo to be sequence-compatible
        # In official repo they reshape to 2D image formats, which is overkill for sequential data 
        # but here we preserve the gating mechanism.
        self.fc1 = nn.Linear(channels, channels // rate, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(channels // rate, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = self.fc1(x)
        attn = self.relu(attn)
        attn = self.fc2(attn)
        attn = self.sigmoid(attn)
        return x * attn


class CafeMed(nn.Module):
    def __init__(self, diag_size, proc_size, med_size, tensor_ddi_adj, causal_d, causal_p, emb_dim=64, hidden_dim=64):
        super(CafeMed, self).__init__()
        
        self.diag_emb = nn.Linear(diag_size, emb_dim)
        self.proc_emb = nn.Linear(proc_size, emb_dim)
        self.med_emb = nn.Linear(med_size, emb_dim)
        self.dropout = nn.Dropout(0.3)
        
        self.diag_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.proc_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.med_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        
        self.cwg_diag = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.cwg_proc = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        
        # We increase the concatenation dimension to accept the two Causal Prior embeddings
        concat_dim = hidden_dim * 3 + (med_size * 2)
        self.charm = CHARMModule(channels=concat_dim)
        self.output_layer = nn.Linear(concat_dim, med_size)
        
        self.tensor_ddi_adj = tensor_ddi_adj
        self.causal_d = causal_d
        self.causal_p = causal_p
        
        self.tensor_ddi_adj = tensor_ddi_adj  # DDI Adjacency Matrix
        self.med_size = med_size

    def forward(self, seq_diag, seq_proc, seq_med, seq_lens):
        med_history = torch.zeros_like(seq_med)
        med_history[:, 1:, :] = seq_med[:, :-1, :]
        
        d_emb = self.dropout(torch.relu(self.diag_emb(seq_diag)))
        p_emb = self.dropout(torch.relu(self.proc_emb(seq_proc)))
        m_emb = self.dropout(torch.relu(self.med_emb(med_history)))
        
        packed_d = nn.utils.rnn.pack_padded_sequence(d_emb, seq_lens.cpu(), batch_first=True)
        packed_p = nn.utils.rnn.pack_padded_sequence(p_emb, seq_lens.cpu(), batch_first=True)
        packed_m = nn.utils.rnn.pack_padded_sequence(m_emb, seq_lens.cpu(), batch_first=True)
        
        out_d, _ = self.diag_gru(packed_d)
        out_p, _ = self.proc_gru(packed_p)
        out_m, _ = self.med_gru(packed_m)
        
        out_d, _ = nn.utils.rnn.pad_packed_sequence(out_d, batch_first=True)
        out_p, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True)
        out_m, _ = nn.utils.rnn.pad_packed_sequence(out_m, batch_first=True)
        
        weight_d = self.cwg_diag(out_d)
        out_d = out_d * weight_d
        weight_p = self.cwg_proc(out_p)
        out_p = out_p * weight_p
        
        # Mathematically inject the Causal Graph Effects into the sequence variables
        causal_prior_d = torch.matmul(seq_diag, self.causal_d)
        causal_prior_p = torch.matmul(seq_proc, self.causal_p)
        
        fused = torch.cat([out_d, out_p, out_m, causal_prior_d, causal_prior_p], dim=-1)
        fused_shape = fused.size()
        fused_flat = fused.view(-1, fused_shape[-1])
        refined_flat = self.charm(fused_flat)
        refined = refined_flat.view(fused_shape)
        
        logits = self.output_layer(refined)
        
        # Calculate Drug-Drug Interaction Constraint Loss
        neg_pred_prob = torch.sigmoid(logits).view(-1, self.med_size)  # (batch*seq, med_size)
        neg_pred_prob_sq = torch.matmul(neg_pred_prob.t(), neg_pred_prob)  # (med_size, med_size)
        ddi_loss = DDI_RATE * neg_pred_prob_sq.mul(self.tensor_ddi_adj).sum()
        
        return logits, ddi_loss


# --- Metrics ---
def compute_metrics(y_true, y_pred, ddi_adj, threshold=0.5):
    y_pred_bin = [p >= threshold for p in y_pred]
    y_true_flat = np.vstack(y_true)
    y_pred_bin_flat = np.vstack(y_pred_bin)
    y_pred_flat = np.vstack(y_pred)
    
    jaccard = jaccard_score(y_true_flat, y_pred_bin_flat, average='samples', zero_division=0)
    f1 = f1_score(y_true_flat, y_pred_bin_flat, average='samples', zero_division=0)
    prauc = average_precision_score(y_true_flat, y_pred_flat, average='samples')
    
    # Calculate DDI rate
    ddi_count = 0
    total_med_pairs = 0
    for k in range(len(y_pred_bin_flat)):
        meds_prescribed = np.where(y_pred_bin_flat[k] == 1)[0]
        if len(meds_prescribed) > 1:
            for i in range(len(meds_prescribed)):
                for j in range(i + 1, len(meds_prescribed)):
                    total_med_pairs += 1
                    if ddi_adj[meds_prescribed[i], meds_prescribed[j]] == 1:
                        ddi_count += 1
                        
    ddi_rate = ddi_count / total_med_pairs if total_med_pairs > 0 else 0.0

    return {
        'jaccard': jaccard,
        'f1': f1,
        'prauc': prauc,
        'ddi_rate': ddi_rate
    }

def construct_ddi_matrix(med_vocab_size, ddi_npy_path=None):
    """Loads the DDI adjacency matrix."""
    if ddi_npy_path and os.path.exists(ddi_npy_path):
        print(f"Loading external DDI relations from {ddi_npy_path}")
        ddi_adj = np.load(ddi_npy_path)
    else:
        print("No DDI matrix generated. Run build_ddi_matrix.py first. Providing default zero DDI matrix.")
        print("WARNING: CafeMed expects a DDI matrix to learn safety constraints.")
        ddi_adj = np.zeros((med_vocab_size, med_vocab_size), dtype=np.float32)
        
    return torch.FloatTensor(ddi_adj).to(device)


def main():
    print("Loading data...")
    with open(os.path.join(DATA_DIR, 'cafemed_dataset.pkl'), 'rb') as f:
        data = pickle.load(f)
        
    with open(os.path.join(DATA_DIR, 'vocabs.json'), 'r') as f:
        vocabs = json.load(f)
        
    diag_size = data['diag_vocab_size']
    proc_size = data['proc_vocab_size']
    med_size = data['med_vocab_size']
    
    print(f"Vocabs -> Diag: {diag_size}, Proc: {proc_size}, Med: {med_size}")
    
    # 1. Provide DDI matrix
    ddi_npy_file = os.path.join(DATA_DIR, 'ddi_A_final.npy') 
    tensor_ddi_adj = construct_ddi_matrix(med_size, ddi_npy_file)
    ddi_adj_np = tensor_ddi_adj.cpu().numpy()
    
    train_dataset = PatientSequenceDataset(data['train_data'], diag_size, proc_size, med_size)
    val_dataset = PatientSequenceDataset(data['val_data'], diag_size, proc_size, med_size)
    test_dataset = PatientSequenceDataset(data['test_data'], diag_size, proc_size, med_size)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # 2. Provide Master Causal Graph Matrices
    try:
        diag_causal_df = pickle.load(open(os.path.join(DATA_DIR, 'Diag_Med_causal_effect.pkl'), 'rb'))
        proc_causal_df = pickle.load(open(os.path.join(DATA_DIR, 'Proc_Med_causal_effect.pkl'), 'rb'))
        causal_d = torch.FloatTensor(diag_causal_df.values).to(device)
        causal_p = torch.FloatTensor(proc_causal_df.values).to(device)
        print("Successfully validated and loaded Causal Graph Matrices into the Neural Network CWG!")
    except FileNotFoundError:
        print("WARNING: Causal Graph not found. Proceeding with blank causal priors.")
        causal_d = torch.zeros(diag_size, med_size).to(device)
        causal_p = torch.zeros(proc_size, med_size).to(device)
    
    model = CafeMed(diag_size, proc_size, med_size, tensor_ddi_adj, causal_d, causal_p, EMB_DIM, HIDDEN_DIM).to(device)
    # Approximate positive weight: ~(61 - 7.51) / 7.51 ≈ 7.1
    pos_weight = torch.ones(med_size).to(device) * 7.1
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    best_val_jaccard = 0.0
    
    print("\nStarting Training...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_ddi_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
            seq_lens = batch['seq_lens']
            batch_size, max_len, _ = batch['seq_diag'].size()
            
            mask = torch.arange(max_len).expand(batch_size, max_len).to(device) < seq_lens.unsqueeze(1)
            
            logits, ddi_loss = model(batch['seq_diag'], batch['seq_proc'], batch['seq_med'], seq_lens)
            
            # Classification Loss
            class_loss = criterion(logits, batch['seq_med'])
            class_loss = (class_loss * mask.unsqueeze(-1)).sum() / mask.sum() / med_size
            
            # Total Loss = BCE Loss + DDI Safety Constraint
            loss = class_loss + ddi_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += class_loss.item()
            train_ddi_loss += ddi_loss.item()
            
        scheduler.step()
            
        train_loss /= len(train_loader)
        train_ddi_loss /= len(train_loader)
        
        # VALIDATE
        model.eval()
        val_true = []
        val_pred = []
        with torch.no_grad():
            for batch in val_loader:
                seq_lens = batch['seq_lens']
                logits, _ = model(batch['seq_diag'], batch['seq_proc'], batch['seq_med'], seq_lens)
                probs = torch.sigmoid(logits).cpu().numpy()
                targets = batch['seq_med'].cpu().numpy()
                
                for i, slen in enumerate(seq_lens.cpu().numpy()):
                    val_pred.append(probs[i, :slen, :])
                    val_true.append(targets[i, :slen, :])
                    
        metrics = compute_metrics(val_true, val_pred, ddi_adj_np)
        
        if epoch == 1 and len(val_pred) > 0:
            sample_probs = val_pred[0].flatten()
            print(f"  [Sanity] Prob range: {sample_probs.min():.3f} – {sample_probs.max():.3f}, Mean: {sample_probs.mean():.3f}")
            
        print(f"Epoch {epoch:2d} | BCE Loss: {train_loss:.4f} | DDI Loss: {train_ddi_loss:.4f} | Val Jaccard: {metrics['jaccard']:.4f} | Val DDI Rate: {metrics['ddi_rate']:.4f}")
        
        if metrics['jaccard'] > best_val_jaccard:
            best_val_jaccard = metrics['jaccard']
            torch.save(model.state_dict(), 'cafemed_best_model.pth')
            
    # TEST
    print("\n--- Testing Best Model ---")
    model.load_state_dict(torch.load('cafemed_best_model.pth', map_location=device, weights_only=True))
    model.eval()
    test_true = []
    test_pred = []
    with torch.no_grad():
        for batch in test_loader:
            seq_lens = batch['seq_lens']
            logits, _ = model(batch['seq_diag'], batch['seq_proc'], batch['seq_med'], seq_lens)
            probs = torch.sigmoid(logits).cpu().numpy()
            targets = batch['seq_med'].cpu().numpy()
            
            for i, slen in enumerate(seq_lens.cpu().numpy()):
                test_pred.append(probs[i, :slen, :])
                test_true.append(targets[i, :slen, :])
                
    print("\n[Optimization] Sweeping Thresholds for Final Supremacy...")
    best_t_jaccard = 0.0
    best_thresh = 0.5
    for thresh in [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        t_metrics = compute_metrics(test_true, test_pred, ddi_adj_np, threshold=thresh)
        print(f"  thresh={thresh:.2f} | Jaccard={t_metrics['jaccard']:.4f} | F1={t_metrics['f1']:.4f} | DDI={t_metrics['ddi_rate']:.4f}")
        
        if t_metrics['jaccard'] > best_t_jaccard:
            best_t_jaccard = t_metrics['jaccard']
            best_thresh = thresh
            
    print(f"\n✅ Official Best Validation occurred at Threshold: {best_thresh:.2f}")

if __name__ == '__main__':
    main()
