"""
Compute Drivers -- SHAP-Based Subsystem Driver Analysis
=========================================================
Maps SHAP feature attributions to clinical subsystems
(Renal / Cardiac / Metabolic) to explain WHY a patient
is at risk, not just THAT they are at risk.

This is the core "diagnosis layer" that makes the Digital
Twin clinically meaningful.

Usage:
  python compute_drivers.py

Requires: trained risk model (risk_models_v2/risk_model_v2.pkl)
"""

import pandas as pd
import numpy as np
import os
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("SHAP not installed. Install with: pip install shap")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False

# --- Configuration ---
if os.path.exists('/content'):
    BASE_DIR = '/content'
    print("Running on Google Colab")
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Running locally: {BASE_DIR}")

DATA_FILE = os.path.join(BASE_DIR, 'mimic_digital_twin_cleaned.csv')
MODEL_FILE = os.path.join(BASE_DIR, 'risk_models_v2', 'risk_model_v2.pkl')
OUTPUT_DIR = os.path.join(BASE_DIR, 'driver_analysis')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# FEATURE -> SUBSYSTEM MAPPING
# =============================================================================

FEATURE_TO_SUBSYSTEM = {
    # --- RENAL ---
    'lab_creatinine':       'renal',
    'lab_bun':              'renal',
    'calc_egfr':            'renal',
    'lab_potassium':        'renal',
    'lab_sodium':           'renal',
    'has_ckd':              'renal',
    'on_dialysis':          'renal',
    'egfr_stage':           'renal',
    'renal_composite':      'renal',
    'age_ckd_interaction':  'renal',

    # --- CARDIAC ---
    'vital_heart_rate':     'cardiac',
    'vital_sbp':            'cardiac',
    'vital_dbp':            'cardiac',
    'vital_spo2':           'cardiac',
    'vital_respiratory_rate': 'cardiac',
    'heart_rate_mean':      'cardiac',
    'heart_rate_std':       'cardiac',
    'heart_rate_slope':     'cardiac',
    'sbp_mean':             'cardiac',
    'sbp_std':              'cardiac',
    'sbp_slope':            'cardiac',
    'dbp_mean':             'cardiac',
    'dbp_std':              'cardiac',
    'dbp_slope':            'cardiac',
    'spo2_mean':            'cardiac',
    'spo2_std':             'cardiac',
    'spo2_slope':           'cardiac',
    'resp_rate_mean':       'cardiac',
    'resp_rate_std':        'cardiac',
    'resp_rate_slope':      'cardiac',
    'on_beta_blocker':      'cardiac',
    'on_ace_arb':           'cardiac',
    'on_anticoagulant':     'cardiac',
    'map':                  'cardiac',
    'map_trend':            'cardiac',
    'pulse_pressure':       'cardiac',
    'shock_index':          'cardiac',
    'rate_pressure_product': 'cardiac',
    'vital_instability_score': 'cardiac',
    'deterioration_velocity': 'cardiac',

    # --- METABOLIC ---
    'lab_hba1c':            'metabolic',
    'vital_blood_glucose':  'metabolic',
    'lab_hdl':              'metabolic',
    'lab_albumin':          'metabolic',
    'lab_hemoglobin':       'metabolic',
    'has_diabetes':         'metabolic',
    'has_hypertension':     'metabolic',
    'on_insulin':           'metabolic',
    'on_oral_hypoglycemic': 'metabolic',
    'on_statin':            'metabolic',
    'on_diuretic':          'metabolic',
    'is_anemic':            'metabolic',
    'patient_weight_kg':    'metabolic',

    # --- GENERAL ---
    'age':                  'general',
    'gender':               'general',
    'total_disease_count':  'general',
    'polypharmacy_count':   'general',
    'vital_temperature_c':  'general',
    'temp_c_mean':          'general',
    'temp_c_std':           'general',
    'temp_c_slope':         'general',
    'weight_std':           'general',
    'weight_slope':         'general',
}


def compute_subsystem_scores(shap_values, feature_names):
    """
    Aggregate SHAP values by clinical subsystem.

    Returns dict: {subsystem: proportion_of_total_attribution}
    """
    scores = {'renal': 0.0, 'cardiac': 0.0, 'metabolic': 0.0, 'general': 0.0}

    for i, fname in enumerate(feature_names):
        subsystem = FEATURE_TO_SUBSYSTEM.get(fname, 'general')
        val = shap_values[i]
        scores[subsystem] += float(np.abs(val))

    total = sum(scores.values()) + 1e-8
    proportions = {k: round(v / total, 4) for k, v in scores.items()}

    return proportions


def get_top_features(shap_values, feature_names, top_k=10):
    """Get top-K features driving the prediction."""
    abs_shap = np.abs(shap_values)
    top_indices = np.argsort(abs_shap)[-top_k:][::-1]

    top_features = []
    for idx in top_indices:
        top_features.append({
            'feature': feature_names[idx],
            'shap_value': float(shap_values[idx]),
            'abs_shap': float(abs_shap[idx]),
            'subsystem': FEATURE_TO_SUBSYSTEM.get(feature_names[idx], 'general'),
            'direction': 'increases risk' if shap_values[idx] > 0 else 'decreases risk'
        })

    return top_features


def generate_patient_report(patient_idx, shap_values_patient, feature_names,
                             prediction, risk_class, patient_data):
    """Generate a human-readable diagnosis driver report for one patient."""
    subsystem_scores = compute_subsystem_scores(shap_values_patient, feature_names)
    top_features = get_top_features(shap_values_patient, feature_names, top_k=10)

    # Sort subsystems by contribution (exclude general)
    clinical_subsystems = {k: v for k, v in subsystem_scores.items() if k != 'general'}
    sorted_subsystems = sorted(clinical_subsystems.items(), key=lambda x: x[1], reverse=True)

    report = {
        'patient_idx': int(patient_idx),
        'risk_class': risk_class,
        'subsystem_drivers': subsystem_scores,
        'primary_driver': sorted_subsystems[0][0] if sorted_subsystems else 'unknown',
        'primary_driver_pct': sorted_subsystems[0][1] * 100 if sorted_subsystems else 0,
        'top_features': top_features,
        'summary': ''
    }

    # Generate text summary
    driver_text = ', '.join([f"{sub.upper()} ({pct * 100:.0f}%)" for sub, pct in sorted_subsystems])
    report['summary'] = f"Risk Level: {risk_class} | Driven by: {driver_text}"

    return report


def main():
    print("=" * 60)
    print("PHASE 5: COMPUTE DRIVERS (SHAP -> SUBSYSTEM)")
    print("=" * 60)

    if not HAS_SHAP:
        print("ERROR: SHAP is required. Install: pip install shap")
        return

    # Load model
    print(f"\nLoading model from {MODEL_FILE}...")
    if not os.path.exists(MODEL_FILE):
        print(f"ERROR: Model not found. Run train_risk_snapshot_v2.py first.")
        return

    with open(MODEL_FILE, 'rb') as f:
        artifacts = pickle.load(f)

    model = artifacts['model']
    feature_names = artifacts['feature_names']
    le = artifacts['label_encoder']
    imputer = artifacts['imputer']
    classes = artifacts['classes']

    print(f"  Model: {artifacts['model_name']}")
    print(f"  Features: {len(feature_names)}")

    # Load data
    print(f"\nLoading data from {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE)
    X = df[feature_names].copy()
    X_imp = imputer.transform(X)

    # Compute SHAP values
    print("\nComputing SHAP values (this may take a few minutes)...")
    try:
        explainer = shap.TreeExplainer(model)
        # Use subset for speed (first 3000 patients)
        n_sample = min(3000, len(X))
        shap_values = explainer.shap_values(X_imp[:n_sample])
    except Exception as e:
        print(f"  SHAP computation failed: {e}")
        return

    # Predict risk classes — force to plain Python strings
    raw_predictions = model.predict(X_imp[:n_sample])
    # CatBoost may return ndarray of objects; flatten and convert
    predictions = [str(p) if not isinstance(p, str) else p for p in np.array(raw_predictions).flatten()]
    risk_classes = list(predictions)

    # Build class-to-index mapping for SHAP
    class_to_idx = {str(c): i for i, c in enumerate(classes)}

    # Debug: show SHAP structure
    if isinstance(shap_values, list):
        print(f"  SHAP structure: list of {len(shap_values)} arrays, each shape {shap_values[0].shape}")
    else:
        print(f"  SHAP structure: array shape {shap_values.shape}")

    # Generate reports for all patients
    print("\nGenerating driver reports...")
    all_reports = []

    for i in range(n_sample):
        # Get class index for SHAP
        pred_label = predictions[i]
        pred_class_idx = class_to_idx.get(pred_label, 0)

        # Extract SHAP values for this patient's predicted class
        if isinstance(shap_values, list):
            patient_shap = np.array(shap_values[pred_class_idx][i], dtype=float).flatten()
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            patient_shap = np.array(shap_values[i, :, pred_class_idx], dtype=float).flatten()
        else:
            patient_shap = np.array(shap_values[i], dtype=float).flatten()

        report = generate_patient_report(
            i, patient_shap, feature_names,
            pred_label, pred_label, df.iloc[i]
        )
        all_reports.append(report)

    # Save all reports
    reports_path = os.path.join(OUTPUT_DIR, 'patient_driver_reports.json')
    with open(reports_path, 'w') as f:
        json.dump(all_reports, f, indent=2)
    print(f"  Saved {len(all_reports)} reports to {reports_path}")

    # Aggregate statistics
    print("\n--- Aggregate Driver Statistics ---")
    subsystem_totals = {'renal': 0, 'cardiac': 0, 'metabolic': 0, 'general': 0}
    primary_counts = {'renal': 0, 'cardiac': 0, 'metabolic': 0, 'general': 0}

    for report in all_reports:
        for sub, pct in report['subsystem_drivers'].items():
            subsystem_totals[sub] += pct
        primary_counts[report['primary_driver']] += 1

    n = len(all_reports)
    print(f"\n  Average Subsystem Contributions (n={n}):")
    for sub in ['cardiac', 'renal', 'metabolic', 'general']:
        avg_pct = subsystem_totals[sub] / n * 100
        primary_pct = primary_counts.get(sub, 0) / n * 100
        print(f"    {sub.upper():12s}: avg={avg_pct:.1f}%, primary driver in {primary_pct:.1f}% of patients")

    # By risk level
    print(f"\n  Primary Driver by Risk Level:")
    for risk_level in classes:
        level_reports = [r for r in all_reports if r['risk_class'] == risk_level]
        if not level_reports:
            continue
        level_primary = {}
        for r in level_reports:
            d = r['primary_driver']
            level_primary[d] = level_primary.get(d, 0) + 1
        total = len(level_reports)
        print(f"    {risk_level}: ", end="")
        for sub, count in sorted(level_primary.items(), key=lambda x: x[1], reverse=True):
            print(f"{sub}={count / total * 100:.0f}% ", end="")
        print()

    # Save aggregate stats
    stats = {
        'n_patients': n,
        'avg_contributions': {sub: round(subsystem_totals[sub] / n * 100, 1) for sub in subsystem_totals},
        'primary_driver_distribution': {sub: round(primary_counts.get(sub, 0) / n * 100, 1) for sub in primary_counts},
    }
    stats_path = os.path.join(OUTPUT_DIR, 'driver_statistics.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    # Example reports for high-risk patients
    print(f"\n--- Sample Critical Patient Reports ---")
    high_risk = [r for r in all_reports if r['risk_class'] in [2, 'High Risk', 'Critical']][:5]
    for report in high_risk:
        print(f"\n  Patient #{report['patient_idx']}:")
        print(f"    {report['summary']}")
        print(f"    Top 3 drivers:")
        for feat in report['top_features'][:3]:
            print(f"      - {feat['feature']} ({feat['subsystem']}): SHAP={feat['shap_value']:.3f} [{feat['direction']}]")

    # Generate summary plot
    if HAS_PLT:
        try:
            # Subsystem contribution bar chart
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # Plot 1: Average subsystem contributions
            subs = ['Cardiac', 'Renal', 'Metabolic', 'General']
            avgs = [subsystem_totals[s.lower()] / n * 100 for s in subs]
            colors = ['#e74c3c', '#3498db', '#f39c12', '#95a5a6']
            axes[0].barh(subs, avgs, color=colors)
            axes[0].set_xlabel('Average Contribution (%)')
            axes[0].set_title('Subsystem Driver Contributions')

            # Plot 2: Primary driver by risk level
            risk_data = {}
            for risk_level in classes:
                level_reports = [r for r in all_reports if r['risk_class'] == risk_level]
                risk_data[str(risk_level)] = {}
                for s in ['cardiac', 'renal', 'metabolic', 'general']:
                    risk_data[str(risk_level)][s] = sum(1 for r in level_reports if r['primary_driver'] == s) / max(len(level_reports), 1) * 100

            x = np.arange(len(classes))
            width = 0.2
            for i, sub in enumerate(['cardiac', 'renal', 'metabolic', 'general']):
                vals = [risk_data[str(c)].get(sub, 0) for c in classes]
                axes[1].bar(x + i * width, vals, width, label=sub.capitalize(), color=colors[i])
            axes[1].set_xticks(x + 1.5 * width)
            axes[1].set_xticklabels([str(c) for c in classes])
            axes[1].set_ylabel('Proportion as Primary Driver (%)')
            axes[1].set_title('Primary Driver by Risk Level')
            axes[1].legend()

            plt.tight_layout()
            plot_path = os.path.join(OUTPUT_DIR, 'driver_analysis_summary.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"\n  Summary plot saved to {plot_path}")
        except Exception as e:
            print(f"  Plot generation failed: {e}")

    print(f"\n{'=' * 60}")
    print("PHASE 5 COMPLETE - DRIVER ANALYSIS DONE")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
