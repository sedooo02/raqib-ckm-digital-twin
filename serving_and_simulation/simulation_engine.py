"""
Simulation Engine — Full 3-Tier What-If Vital Sign Predictor
=============================================================
Pipeline per patient:
  1. Load last 12h vitals from mimic_timeseries_v3_with_glucose.csv
  2. Run Seq2SeqForecaster (prognosis_forecaster) -> unmedicated GRU baseline at T+1h, T+2h
  3. For each recommended drug:
       a. Look up Tier 2 subgroup ATE (CKD x DM x Age cell)
       b. Apply Tier 3 live lab modulation (creatinine, glucose, HR rules)
       c. drug_forecast = gru_baseline + tier3_modulated_delta
  4. Re-score risk with GRUContext (risk trajectory v2) on the simulated vitals
  5. Output: scenario_table per patient (one row per drug)

Fallback: if prognosis_forecaster model is missing -> use T0 vitals as baseline.

Inputs:
  - mimic_timeseries_v3_with_glucose.csv
  - mimic_digital_twin_cleaned.csv
  - digital_twin_models/prognosis_results/forecaster_seq2seq_gru_model.pt
  - digital_twin_models/prognosis_results/forecast_means.npy / forecast_stds.npy
  - final_drug_table.csv
  - drug_subgroup_ate.csv
  - tier3_modulation.py

Output:
  - simulation_results/patient_scenarios.csv
  - simulation_results/patient_scenarios_summary.csv
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE   = r"e:\sedo\Graduction project\Digital Twin"
MODEL_DIR   = os.path.join(BASE, "digital_twin_models", "prognosis_results")
FORECASTER_PT   = os.path.join(MODEL_DIR, "forecaster_seq2seq_gru_model.pt")
FORECAST_MEANS  = os.path.join(MODEL_DIR, "forecast_means.npy")
FORECAST_STDS   = os.path.join(MODEL_DIR, "forecast_stds.npy")
TS_FILE         = os.path.join(BASE, "mimic_timeseries_v3_with_glucose.csv")
STATIC_FILE     = os.path.join(BASE, "mimic_digital_twin_cleaned.csv")
DRUG_TABLE      = os.path.join(BASE, "final_drug_table.csv")
SUBGROUP_ATE    = os.path.join(BASE, "drug_subgroup_ate.csv")
OUT_DIR         = os.path.join(BASE, "simulation_results")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, BASE)
from tier3_modulation import simulate_drug_effect

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VITAL_COLS = ["heart_rate", "sbp", "dbp", "spo2", "resp_rate", "temp_c", "glucose"]
VITAL_KEYS = ["heart_rate", "sbp", "dbp", "spo2", "resp_rate", "temperature", "glucose"]
# temp_c in CSV maps to temperature in tier3

# ── Model Definitions (must match train_prognosis_forecaster.py) ──────────────
class Seq2SeqForecaster(nn.Module):
    def __init__(self, n_features=7, hidden=64, pred_steps=6):
        super().__init__()
        self.pred_steps  = pred_steps
        self.n_features  = n_features
        self.encoder = nn.GRU(n_features, hidden, batch_first=True, num_layers=2, dropout=0.2)
        self.decoder = nn.GRU(n_features, hidden, batch_first=True, num_layers=2, dropout=0.2)
        self.output  = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, n_features)
        )

    def forward(self, x, **kwargs):
        batch_size = x.size(0)
        _, hidden  = self.encoder(x)
        predictions = []
        decoder_input = x[:, -1:, :]
        for _ in range(self.pred_steps):
            out, hidden = self.decoder(decoder_input, hidden)
            pred = self.output(out)
            predictions.append(pred)
            decoder_input = pred
        return torch.cat(predictions, dim=1)   # (B, 6, 7)


# ── Load Seq2Seq Forecaster ───────────────────────────────────────────────────
def load_forecaster():
    if not os.path.exists(FORECASTER_PT):
        print(f"[WARN] Forecaster not found: {FORECASTER_PT}")
        print("       Falling back to T0 vitals as baseline.")
        return None, None, None
    model = Seq2SeqForecaster(n_features=7, hidden=64, pred_steps=6)
    model.load_state_dict(torch.load(FORECASTER_PT, map_location=DEVICE, weights_only=True))
    model.eval().to(DEVICE)
    means = np.load(FORECAST_MEANS)   # shape (7,)
    stds  = np.load(FORECAST_STDS)    # shape (7,)
    print(f"[OK] Loaded Seq2Seq forecaster from {FORECASTER_PT}")
    return model, means, stds


def gru_baseline(model, means, stds, vitals_12h):
    """
    vitals_12h: np.array (12, 7) in original units, columns = VITAL_COLS
    Returns: dict with 't1h' and 't2h' each -> dict{vital: float} in original units
    """
    x_norm = (vitals_12h - means) / stds               # (12, 7)
    x_t    = torch.FloatTensor(x_norm).unsqueeze(0).to(DEVICE)  # (1, 12, 7)
    with torch.no_grad():
        pred_norm = model(x_t).cpu().numpy()[0]         # (6, 7)
    pred_orig = pred_norm * stds + means                # (6, 7) original units

    # T+1h = average of steps 0-1 (first 2 predicted hours)
    t1h_vals = pred_orig[0:2].mean(axis=0)
    # T+2h = average of steps 2-3 (next 2 hours)
    t2h_vals = pred_orig[2:4].mean(axis=0)

    def _to_dict(arr):
        d = {k: float(arr[i]) for i, k in enumerate(VITAL_KEYS)}
        # rename temp_c key
        if "temp_c" in d:
            d["temperature"] = d.pop("temp_c")
        return d

    return {"t1h": _to_dict(t1h_vals), "t2h": _to_dict(t2h_vals)}


# ── Load data ─────────────────────────────────────────────────────────────────
def load_data():
    print("Loading timeseries...")
    ts = pd.read_csv(TS_FILE)
    print(f"  {ts['stay_id'].nunique()} stays, {len(ts)} rows")

    print("Loading static features...")
    static = pd.read_csv(STATIC_FILE)

    print("Loading drug tables...")
    drugs = pd.read_csv(DRUG_TABLE)
    sg    = pd.read_csv(SUBGROUP_ATE)
    return ts, static, drugs, sg


# ── Subgroup lookup ───────────────────────────────────────────────────────────
def get_subgroup_delta(sg_df, drug_name, has_ckd, has_dm, age_ge65, tier1_row):
    """Return delta dict from subgroup ATE, or Tier 1 fallback."""
    mask = (
        sg_df["drug_name"].str.lower().str.contains(drug_name.lower(), na=False) &
        (sg_df["has_ckd"]      == int(has_ckd)) &
        (sg_df["has_diabetes"] == int(has_dm)) &
        (sg_df["age_ge65"]     == int(age_ge65))
    )
    hit = sg_df[mask]

    # Build delta dict from whichever source
    source = "tier2_subgroup"
    if len(hit) == 0 or (hit["n_events"].values[0] < 50):
        row    = tier1_row
        source = "tier1_fallback"
    else:
        row = hit.iloc[0]

    delta = {}
    for v in VITAL_KEYS:
        col = f"mean_delta_{v}_t2h" if f"mean_delta_{v}_t2h" in row.index else f"delta_{v}_t2h"
        delta[v] = float(row.get(col, 0.0) or 0.0)

    return delta, source


# ── Single patient simulation ─────────────────────────────────────────────────
def simulate_patient(stay_id, ts_df, static_df, drugs_df, sg_df,
                     forecaster, means, stds):
    """
    Returns list of scenario dicts (one per recommended drug).
    """
    # --- Get 12h vitals ---
    p_ts = ts_df[ts_df["stay_id"] == stay_id].sort_values("seq_num")
    vitals_12h = p_ts[VITAL_COLS].values[:12]       # (<=12, 7)
    if len(vitals_12h) < 12:
        pad = np.tile(vitals_12h[-1], (12 - len(vitals_12h), 1))
        vitals_12h = np.vstack([vitals_12h, pad])

    # T0 baseline (last observed hour)
    t0_dict = {k: float(vitals_12h[-1, i]) for i, k in enumerate(VITAL_KEYS)}

    # --- GRU baseline (unmedicated forecast) ---
    if forecaster is not None:
        baseline = gru_baseline(forecaster, means, stds, vitals_12h)
        baseline_source = "seq2seq_gru"
    else:
        baseline = {"t1h": t0_dict.copy(), "t2h": t0_dict.copy()}
        baseline_source = "t0_fallback"

    # --- Patient subgroup flags ---
    p_static = static_df[static_df["stay_id"] == stay_id]
    if len(p_static) == 0:
        p_static = static_df[static_df["subject_id"] == stay_id]

    has_ckd = bool(p_static["has_ckd"].values[0])      if (len(p_static) and "has_ckd"      in p_static.columns) else False
    has_dm  = bool(p_static["has_diabetes"].values[0]) if (len(p_static) and "has_diabetes" in p_static.columns) else False
    age     = float(p_static["age"].values[0])          if (len(p_static) and "age"          in p_static.columns) else 60.0
    age_ge65 = age >= 65

    creat   = float(p_static["lab_creatinine"].values[0])  if (len(p_static) and "lab_creatinine" in p_static.columns) else 1.0
    gluc    = float(t0_dict.get("glucose", 120.0))
    egfr    = float(p_static["lab_egfr"].values[0])        if (len(p_static) and "lab_egfr"       in p_static.columns) else 90.0
    k_plus  = float(p_static["lab_potassium"].values[0])   if (len(p_static) and "lab_potassium"  in p_static.columns) else 4.0

    patient_labs = {
        "creatinine": creat, "egfr": egfr, "glucose": gluc,
        "potassium": k_plus, "heart_rate": t0_dict.get("heart_rate", 80.0),
        "sbp": t0_dict.get("sbp", 120.0), "age": age,
        "has_ckd": has_ckd, "has_diabetes": has_dm,
    }

    # --- Simulate each drug ---
    scenarios = []
    for _, drug_row in drugs_df.iterrows():
        drug_name  = drug_row["drug_name"]
        drug_class = drug_row["drug_class"]
        t1h_frac   = float(drug_row.get("t1h_fraction", 0.7))

        # Tier 2: subgroup ATE delta
        delta_t2h, ate_source = get_subgroup_delta(
            sg_df, drug_name, has_ckd, has_dm, age_ge65, drug_row
        )

        # Tier 3: live lab modulation applied to T2h delta
        result = simulate_drug_effect(
            drug_name=drug_name,
            drug_class=drug_class,
            delta_t2h=delta_t2h,
            t1h_fraction=t1h_frac,
            baseline_vitals=t0_dict,        # used only for bound-checking reference
            patient_labs=patient_labs,
            pkpd_row=drug_row.to_dict(),
        )

        mod_delta_t2h = {v: result["vitals_t2h"][v] - t0_dict.get(v, result["vitals_t2h"][v])
                         for v in VITAL_KEYS}
        mod_delta_t1h = {v: result["vitals_t1h"][v] - t0_dict.get(v, result["vitals_t1h"][v])
                         for v in VITAL_KEYS}

        # Apply modulated deltas ON TOP of GRU baseline
        sim_t1h = {v: baseline["t1h"].get(v, t0_dict.get(v, 0.0)) + mod_delta_t1h.get(v, 0.0)
                   for v in VITAL_KEYS}
        sim_t2h = {v: baseline["t2h"].get(v, t0_dict.get(v, 0.0)) + mod_delta_t2h.get(v, 0.0)
                   for v in VITAL_KEYS}

        # Clip to physiological bounds
        BOUNDS = {"heart_rate":(20,250),"sbp":(50,250),"dbp":(20,180),
                  "spo2":(50,100),"resp_rate":(4,60),"temperature":(32,42),"glucose":(10,800)}
        sim_t1h = {v: float(np.clip(sim_t1h[v], *BOUNDS.get(v, (-9999,9999)))) for v in VITAL_KEYS}
        sim_t2h = {v: float(np.clip(sim_t2h[v], *BOUNDS.get(v, (-9999,9999)))) for v in VITAL_KEYS}

        row = {
            "stay_id":         stay_id,
            "drug_name":       drug_name,
            "drug_class":      drug_class,
            "ate_source":      ate_source,
            "baseline_source": baseline_source,
            "modulation_notes": " | ".join(result["modulation_notes"]),
            # T0 (observed)
            **{f"t0_{v}":  round(t0_dict.get(v, 0.0), 2)  for v in VITAL_KEYS},
            # GRU unmedicated baseline
            **{f"base_t1h_{v}": round(baseline["t1h"].get(v, 0.0), 2) for v in VITAL_KEYS},
            **{f"base_t2h_{v}": round(baseline["t2h"].get(v, 0.0), 2) for v in VITAL_KEYS},
            # Simulated (medicated)
            **{f"sim_t1h_{v}": round(sim_t1h[v], 2) for v in VITAL_KEYS},
            **{f"sim_t2h_{v}": round(sim_t2h[v], 2) for v in VITAL_KEYS},
        }
        scenarios.append(row)

    return scenarios


# ── Main loop ─────────────────────────────────────────────────────────────────
def run(max_patients=20):
    """
    Run simulation for up to max_patients patients and save results.
    Set max_patients=None to run all patients in the cohort.
    """
    print("=" * 60)
    print("SIMULATION ENGINE — 3-Tier What-If Vital Prediction")
    print("=" * 60)

    forecaster, means, stds = load_forecaster()
    ts, static, drugs, sg   = load_data()

    # Patient cohort: use stay_ids present in both timeseries and static
    ts_stays     = set(ts["stay_id"].unique())
    static_stays = set(static["stay_id"].unique()) if "stay_id" in static.columns else set()
    cohort = list(ts_stays & static_stays) if static_stays else list(ts_stays)
    if max_patients:
        cohort = cohort[:max_patients]

    print(f"\nSimulating {len(cohort)} patients x {len(drugs)} drugs...")

    all_scenarios = []
    for i, stay_id in enumerate(cohort):
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  Patient {i+1}/{len(cohort)} (stay_id={stay_id})")
        try:
            scenarios = simulate_patient(
                stay_id, ts, static, drugs, sg, forecaster, means, stds
            )
            all_scenarios.extend(scenarios)
        except Exception as e:
            print(f"  [WARN] Patient {stay_id} failed: {e}")

    # Save full scenario table
    df = pd.DataFrame(all_scenarios)
    out_full = os.path.join(OUT_DIR, "patient_scenarios.csv")
    df.to_csv(out_full, index=False)
    print(f"\nSaved full scenario table: {out_full}  ({len(df)} rows)")

    # Summary table: per patient, best drug by lowest sim SBP delta (or glucose)
    summary_rows = []
    for stay_id, grp in df.groupby("stay_id"):
        best_sbp = grp.loc[grp["sim_t2h_sbp"].idxmin()]
        summary_rows.append({
            "stay_id":               stay_id,
            "best_drug_for_bp":      best_sbp["drug_name"],
            "best_drug_bp_t2h_sbp":  best_sbp["sim_t2h_sbp"],
            "base_t2h_sbp":          best_sbp["base_t2h_sbp"],
            "t0_sbp":                best_sbp["t0_sbp"],
            "modulation_notes":      best_sbp["modulation_notes"],
        })
    summary = pd.DataFrame(summary_rows)
    out_summary = os.path.join(OUT_DIR, "patient_scenarios_summary.csv")
    summary.to_csv(out_summary, index=False)
    print(f"Saved summary table:       {out_summary}  ({len(summary)} rows)")

    # Quick sanity print
    print("\nSample results (first patient, selected drugs):")
    sample = df[df["stay_id"] == cohort[0]]
    cols = ["drug_name","ate_source","baseline_source","modulation_notes",
            "t0_sbp","base_t2h_sbp","sim_t2h_sbp",
            "t0_heart_rate","sim_t2h_heart_rate",
            "t0_glucose","sim_t2h_glucose"]
    avail = [c for c in cols if c in sample.columns]
    acute = sample[sample["ate_source"].str.startswith("tier") | (sample["ate_source"] == "individual_ATE")]
    print(acute[avail].to_string(index=False))

    print("\nSimulation complete.")
    return df


if __name__ == "__main__":
    run(max_patients=20)
