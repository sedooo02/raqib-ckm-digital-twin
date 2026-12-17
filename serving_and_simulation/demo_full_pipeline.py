"""
demo_full_pipeline.py
=====================
Full Digital Twin pipeline demo — runs every model on a real MIMIC patient.

Patient: stay_id = 30005362
  - 48 hourly vital readings (real MIMIC data)
  - CafeMed: 5 drugs from 3 real prior hospital visits
  - Full pipeline: Risk → Diagnosis → Trajectory → Realtime → Prognosis → CafeMed → Simulation

Run:
    python demo_full_pipeline.py
"""

import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE       = r"e:\sedo\Graduction project\Digital Twin"
MODELS_DIR = os.path.join(BASE, "digital_twin_models")
DEMO_ID    = 30005362

VITAL_COLS = ['heart_rate', 'sbp', 'dbp', 'spo2', 'resp_rate', 'temp_c', 'glucose']

sys.path.insert(0, BASE)

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def section(title):
    print(f"\n{'━'*60}")
    print(f"  {title}")
    print(f"{'━'*60}")

def separator():
    print(f"{'─'*60}")

def encode_patient_dict(d):
    """
    Convert string/categorical columns to numeric so CatBoost can consume them.
    Any remaining non-convertible string columns are set to 0.
    """
    out = {}
    for k, v in d.items():
        if isinstance(v, str):
            if k == 'gender':
                out[k] = 1 if v.strip().upper() == 'M' else 0
            elif k == 'admission_type':
                mapping = {'EMERGENCY': 0, 'ELECTIVE': 1, 'URGENT': 2,
                           'OBSERVATION ADMIT': 3, 'EU OBSERVATION': 4,
                           'DIRECT EMER.': 5, 'DIRECT OBSERVATION': 6,
                           'AMBULATORY OBSERVATION': 7, 'SURGICAL SAME DAY ADMISSION': 8}
                out[k] = mapping.get(v.strip().upper(), 0)
            elif k == 'admission_location':
                mapping = {'EMERGENCY ROOM': 0, 'PHYSICIAN REFERRAL': 1,
                           'TRANSFER FROM HOSPITAL': 2, 'WALK-IN/SELF REFERRAL': 3,
                           'CLINIC REFERRAL': 4, 'PACU': 5, 'PROCEDURE SITE': 6,
                           'INTERNAL TRANSFER TO OR FROM PSYCH': 7}
                out[k] = mapping.get(v.strip().upper(), 0)
            elif k == 'discharge_location':
                mapping = {'HOME': 0, 'HOME HEALTH CARE': 1, 'SKILLED NURSING FACILITY': 2,
                           'CHRONIC/LONG TERM ACUTE CARE': 3, 'REHAB': 4, 'EXPIRED': 5,
                           'HOSPICE': 6, 'AGAINST ADVICE': 7, 'OTHER FACILITY': 8,
                           'ACUTE HOSPITAL': 9}
                out[k] = mapping.get(v.strip().upper(), 0)
            elif k in ('admittime', 'dischtime', 'intime', 'outtime', 'edregtime', 'edouttime'):
                continue  # timestamps — not a feature
            else:
                try:
                    out[k] = float(v)
                except (ValueError, TypeError):
                    out[k] = 0  # unknown string → 0
        elif v is None or (isinstance(v, float) and np.isnan(v)):
            out[k] = 0
        else:
            out[k] = v
    return out


def load_patient_data(stay_id):
    print(f"Loading data for stay_id = {stay_id}...")

    # Static features
    static_df = pd.read_csv(os.path.join(BASE, "mimic_digital_twin_final_matrix.csv"))
    row = static_df[static_df["stay_id"] == stay_id]
    if len(row) == 0:
        raise ValueError(f"stay_id {stay_id} not found in static matrix")
    static_row = row.iloc[0]

    # Time series
    ts_df = pd.read_csv(
        os.path.join(BASE, "mimic_timeseries_v3_featured.csv"),
        usecols=["stay_id", "seq_num"] + VITAL_COLS
    )
    ts_pt = ts_df[ts_df["stay_id"] == stay_id].sort_values("seq_num")
    if len(ts_pt) == 0:
        raise ValueError(f"stay_id {stay_id} not found in timeseries")

    vitals_array = ts_pt[VITAL_COLS].values.astype(np.float32)

    # Fill NaN with forward-fill then median
    df_v = pd.DataFrame(vitals_array, columns=VITAL_COLS)
    df_v = df_v.ffill().bfill()
    for col in VITAL_COLS:
        df_v[col] = df_v[col].fillna(df_v[col].median())
    vitals_array = df_v.values.astype(np.float32)

    print(f"  Static features  : {len(static_df.columns)} columns")
    print(f"  Timeseries       : {len(vitals_array)} hourly readings")
    return static_row, vitals_array


# ══════════════════════════════════════════════════════════════════════════════
# MAIN DEMO
# ══════════════════════════════════════════════════════════════════════════════

def run_demo():
    print("=" * 60)
    print("  DIGITAL TWIN — FULL PIPELINE DEMO")
    print(f"  Patient: stay_id = {DEMO_ID}")
    print("=" * 60)

    # ── Load patient data ─────────────────────────────────────────────────────
    static_row, vitals_all = load_patient_data(DEMO_ID)

    vitals_48h = vitals_all[:48]   # Full 48h for BiLSTM
    vitals_12h = vitals_all[-12:]  # Last 12h for GRU models
    t0 = vitals_12h[-1]            # Most recent reading

    # Encode patient dict (convert strings → numbers for CatBoost)
    patient_dict = encode_patient_dict(static_row.to_dict())

    # ── Load models ───────────────────────────────────────────────────────────
    print("\nLoading inference models...")
    from inference import DigitalTwinPredictor
    predictor = DigitalTwinPredictor(MODELS_DIR)

    from inference_simulation import SimulationPredictor
    sim = SimulationPredictor(
        models_dir      = MODELS_DIR,
        drug_tables_dir = BASE,
        cafemed_csv     = os.path.join(BASE, "cafemed_bridge_output.csv"),
        mimic_id_map    = {str(DEMO_ID): DEMO_ID},
    )

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1: RISK SNAPSHOT
    # ══════════════════════════════════════════════════════════════════════════
    section("STEP 1 — RISK SNAPSHOT  (CatBoost, 94.3% accuracy)")

    risk = predictor.predict_risk_snapshot(patient_dict)
    print(f"  Risk Level    : {risk['label']}")
    print(f"  Probabilities : ", end="")
    for cls, prob in risk['probability'].items():
        print(f"{cls}={prob:.1%}", end="  ")
    print()
    print(f"  Confidence    : {risk['confidence']:.1%}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2: SNAPSHOT DIAGNOSIS
    # ══════════════════════════════════════════════════════════════════════════
    section("STEP 2 — SNAPSHOT DIAGNOSIS  (CKM Triad + Complications, 97-99% AUROC)")

    diagnosis = predictor.predict_diagnosis(patient_dict)
    print(f"  {'Condition':<35} {'Detected':<12} {'Probability'}")
    separator()
    for target, result in sorted(diagnosis.items()):
        detected = "✓ YES" if result['detected'] else "✗ No"
        print(f"  {target:<35} {detected:<12} {result['probability']:.1%}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3: RISK TRAJECTORY (BiLSTM 48h)
    # ══════════════════════════════════════════════════════════════════════════
    section("STEP 3 — RISK TRAJECTORY  (BiLSTM, 92.1% accuracy, 48h window)")

    risk_features = predictor.risk_features
    static_array  = np.array([patient_dict.get(f, 0) for f in risk_features], dtype=np.float32)
    static_array  = np.nan_to_num(static_array, nan=0.0)

    trajectory = predictor.predict_risk_trajectory(vitals_48h, static_array)
    print(f"  Trajectory    : {trajectory['label']}")
    print(f"  Probabilities : ", end="")
    for cls, prob in trajectory['probability'].items():
        print(f"{cls}={prob:.1%}", end="  ")
    print()
    print(f"  Confidence    : {trajectory['confidence']:.1%}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4: REALTIME DIAGNOSIS (GRU anomaly detection)
    # ══════════════════════════════════════════════════════════════════════════
    section("STEP 4 — REALTIME DIAGNOSIS  (GRU, 82.7% F1, last 12h readings)")

    realtime = predictor.predict_realtime_diagnosis(vitals_12h)
    vital_units = ['bpm', 'mmHg', 'mmHg', '%', '/min', '°C', 'mg/dL']
    print(f"  {'Vital':<18} {'Status':<12} {'Confidence':<12} {'Current Value'}")
    separator()
    for i, (vital, result) in enumerate(realtime.items()):
        status = result['status']
        conf   = result['confidence']
        flag   = "⚠" if status == 'Abnormal' else " "
        val    = f"{t0[i]:.1f} {vital_units[i]}"
        print(f"  {flag} {vital:<16} {status:<12} {conf:.1%}       {val}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5: PROGNOSIS (Seq2Seq GRU — next 6h forecast)
    # ══════════════════════════════════════════════════════════════════════════
    section("STEP 5 — PROGNOSIS FORECAST  (Seq2Seq GRU, MAE: HR±0.83, SBP±10.82)")

    prognosis = predictor.predict_prognosis(vitals_12h)
    vitals_display = ['heart_rate', 'sbp', 'spo2', 'glucose']
    header = f"  {'Hour':<6}" + "".join(f"{v:<14}" for v in vitals_display)
    print(header)
    separator()
    print(f"  {'T0 now':<6}" + "".join(f"{t0[VITAL_COLS.index(v)]:<14.1f}" for v in vitals_display))
    for h in range(1, 7):
        row_str = f"  {f'T+{h}h':<6}"
        for v in vitals_display:
            val = prognosis[v][h-1] if v in prognosis else 0
            row_str += f"{val:<14.1f}"
        print(row_str)

    sbp_vals  = prognosis.get('sbp', [0]*6)
    hr_vals   = prognosis.get('heart_rate', [0]*6)
    sbp_trend = sbp_vals[-1] - sbp_vals[0]
    hr_trend  = hr_vals[-1]  - hr_vals[0]
    print()
    print(f"  Trend (6h):")
    print(f"    SBP: {'↓ Falling' if sbp_trend<-5 else '↑ Rising' if sbp_trend>5 else '→ Stable'} ({sbp_trend:+.1f} mmHg)")
    print(f"    HR:  {'↑ Rising'  if hr_trend >5 else '↓ Falling' if hr_trend<-5  else '→ Stable'} ({hr_trend:+.1f} bpm)")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 6+7: CAFEMED + SIMULATION
    # ══════════════════════════════════════════════════════════════════════════
    section("STEP 6+7 — CAFEMED RECOMMENDATION + DRUG SIMULATION")

    patient_static_sim = {
        "age":              float(patient_dict.get("age", 65)),
        "has_diabetes":     int(patient_dict.get("has_diabetes", 0)),
        "has_hypertension": int(patient_dict.get("has_hypertension", 0)),
        "has_ckd":          int(patient_dict.get("has_ckd", 0)),
        "on_dialysis":      int(patient_dict.get("on_dialysis", 0)),
        "creatinine":       float(patient_dict.get("lab_creatinine",
                            patient_dict.get("creatinine", 1.0)) or 1.0),
        "egfr":             float(patient_dict.get("calc_egfr",
                            patient_dict.get("egfr", 90.0)) or 90.0),
        "potassium":        float(patient_dict.get("lab_potassium",
                            patient_dict.get("potassium", 4.0)) or 4.0),
    }

    sim_result = sim.predict(
        vitals_12h     = vitals_12h,
        patient_static = patient_static_sim,
        patient_id     = str(DEMO_ID),
        cafemed_drugs  = None,
    )

    cf = sim_result["cafemed"]
    print(f"  CafeMed source   : {sim_result['cafemed_source']}")
    print(f"  Recommended drugs: {', '.join(cf['recommended_drugs'])}")
    print(f"  DDI safe         : {'✓ YES' if cf['ddi_safe'] else '⚠ NO'}")
    if cf.get('n_visits'):
        print(f"  Based on visits  : {cf['n_visits']} prior hospital visits")

    print()
    print(f"  {'Drug':<32} {'Conf':<8} {'Mode':<14} {'SBP T+2h':>10} {'ΔHR':>8}  Notes")
    separator()
    t0_sbp = float(t0[VITAL_COLS.index('sbp')])
    t0_hr  = float(t0[VITAL_COLS.index('heart_rate')])
    for s in sim_result["simulation"]:
        delta_hr  = s['sim_heart_rate_t2h'] - s['baseline_heart_rate_t2h']
        note = (s['safety_note'][:42] if s['display_mode'] == 'safety_card'
                else s['modulation_notes'][:42])
        icon = "📈" if s['display_mode'] == 'trajectory' else "📋"
        print(f"  {s['drug']:<32} {s['confidence']:<8} {icon} {s['display_mode']:<12}"
              f" {s['sim_sbp_t2h']:>8.1f}  {delta_hr:>+7.1f}  {note}")

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL CLINICAL SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    section("PATIENT CLINICAL SUMMARY")

    best_drug = sim_result["simulation"][0] if sim_result["simulation"] else None
    detected_dx = [t for t, r in diagnosis.items() if r['detected']]
    print(f"  Patient         : stay_id {DEMO_ID}")
    print(f"  Risk (snapshot) : {risk['label']}  "
          f"({risk['probability'].get('Critical', next(iter(risk['probability'].values()))):.0%})")
    print(f"  Trajectory      : {trajectory['label']}  ({trajectory['confidence']:.0%} confidence)")
    print(f"  Diagnoses       : {', '.join(detected_dx) if detected_dx else 'None detected'}")
    print(f"  Current SBP/HR  : {t0_sbp:.0f} mmHg / {t0_hr:.0f} bpm")
    if best_drug:
        delta = best_drug['sim_sbp_t2h'] - best_drug['baseline_sbp_t2h']
        print(f"  Best drug (sim) : {best_drug['drug']}  "
              f"(confidence={best_drug['confidence']}, SBP Δ={delta:+.1f} mmHg at T+2h)")
    if sbp_trend < -5:
        print(f"  ⚠ WARNING       : SBP falling {sbp_trend:.1f} mmHg over next 6h — monitor closely")
    print()
    print("  ✓ All 7 pipeline components ran on real MIMIC-IV data.")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
